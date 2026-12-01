"""
train.py

From-scratch training loop for MyGPT2.py (GPT-2 124M on FineWeb-Edu 10B,
or any pre-tokenized uint16 .npy shard dataset).

Key features:
  - bfloat16 autocast + TF32 matmuls + optional torch.compile (--compile)
  - Gradient accumulation to match GPT-2's 524,288-token global batch size
  - AdamW with weight decay on 2D weights only (never on biases or LayerNorms)
  - Linear warmup + cosine learning-rate decay
  - Atomic checkpoint save & exact resume (model + optimizer + dataloader position)

Local smoke test (RTX 4070 Super):
    python train.py --data_dir data/fineweb_tiny --out_dir ckpts_test \
        --micro_batch_size 4 --seq_len 256 --total_batch_size 4096 \
        --max_steps 40 --warmup_steps 10 --eval_every 10 --save_every 20 --resume

Full FineWeb-Edu 10B run (Colab G4 RTX PRO 6000 Blackwell, 96 GB):
    python train.py --data_dir /content/drive/MyDrive/fineweb10B \
        --out_dir /content/drive/MyDrive/gpt2_ckpts \
        --micro_batch_size 64 --seq_len 1024 --total_batch_size 524288 \
        --max_steps 19073 --warmup_steps 715 --compile --resume
"""

import argparse
from dataclasses import asdict
import glob
import inspect
import math
import os
import time

import numpy as np
import torch

from MyGPT2 import GPT2, GPT2Config


class ShardDataLoader:
    """Streams (B, T) input/target batches from pre-tokenized uint16 .npy shards."""

    def __init__(self, data_dir, split, B, T):
        self.B = B
        self.T = T
        self.shards = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.npy")))
        if not self.shards:
            raise FileNotFoundError(f"No '{split}_*.npy' shards found in {data_dir!r}")
        self.reset()

    def reset(self, shard_idx=0, pos=0):
        self.shard_idx = shard_idx % len(self.shards)
        self.tokens = np.load(self.shards[self.shard_idx])
        self.pos = pos

    def next_batch(self):
        B, T = self.B, self.T
        # Advance to the next shard if fewer than B*T + 1 tokens remain
        if self.pos + B * T + 1 > len(self.tokens):
            self.shard_idx = (self.shard_idx + 1) % len(self.shards)
            self.tokens = np.load(self.shards[self.shard_idx])
            self.pos = 0

        # Slice B*T + 1 tokens so target y is input x shifted right by 1
        buf = torch.from_numpy(self.tokens[self.pos : self.pos + B * T + 1].astype(np.int64))
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T
        return x, y

    def state_dict(self):
        return {"shard_idx": self.shard_idx, "pos": self.pos}

    def load_state_dict(self, state):
        self.reset(shard_idx=state["shard_idx"], pos=state["pos"])


def configure_optimizer(model, weight_decay, lr, device_type):
    """AdamW with weight decay on 2D matrices/embeddings only (not biases or LayerNorms)."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay_params = [p for p in params if p.dim() >= 2]
    nodecay_params = [p for p in params if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    fused_ok = (device_type == "cuda") and ("fused" in inspect.signature(torch.optim.AdamW).parameters)
    return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused_ok)


def get_lr(step, max_lr, min_lr, warmup_steps, max_steps):
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model, val_loader, eval_steps, device, device_type, use_bf16):
    """Compute average validation cross-entropy loss on held-out val shards."""
    model.eval()
    val_loader.reset()
    val_loss = 0.0
    for _ in range(eval_steps):
        x, y = val_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(x, targets=y)
        val_loss += loss.item()
    model.train()
    return val_loss / eval_steps


def save_checkpoint(path, config, raw_model, optimizer, step, train_loader, val_loss):
    """Atomically write checkpoint so a sudden disconnect never corrupts latest.pt."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(
        {
            "config": asdict(config),
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "train_loader": train_loader.state_dict(),
            "val_loss": val_loss,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def parse_args():
    p = argparse.ArgumentParser(description="Train GPT-2 from scratch on tokenized .npy shards")
    p.add_argument("--data_dir", type=str, default="data/fineweb", help="Directory with train_*.npy and val_*.npy")
    p.add_argument("--out_dir", type=str, default="checkpoints", help="Directory to save checkpoints and logs")
    p.add_argument("--vocab_size", type=int, default=50304, help="Padded to multiple of 64 for fast GPU Tensor Cores")
    p.add_argument("--seq_len", type=int, default=1024, help="Sequence length T (<= 1024)")
    p.add_argument("--micro_batch_size", type=int, default=16, help="Micro-batch size B per forward pass")
    p.add_argument("--total_batch_size", type=int, default=524288, help="Global batch size in tokens (2^19)")
    p.add_argument("--max_steps", type=int, default=19073, help="Total optimizer steps (~10B tokens at 2^19/step)")
    p.add_argument("--warmup_steps", type=int, default=715, help="Linear LR warmup steps")
    p.add_argument("--max_lr", type=float, default=6e-4)
    p.add_argument("--min_lr", type=float, default=6e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=250, help="Evaluate validation loss every N steps")
    p.add_argument("--eval_steps", type=int, default=20, help="Number of validation micro-batches per eval")
    p.add_argument("--save_every", type=int, default=500, help="Save resumable latest.pt every N steps")
    p.add_argument("--milestone_every", type=int, default=2500, help="Keep permanent step_XXXXX.pt every N steps")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (recommended on Linux / Colab G4)")
    p.add_argument("--resume", action="store_true", help="Resume from <out_dir>/latest.pt if it exists")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def main():
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    use_bf16 = (device_type == "cuda") and torch.cuda.is_bf16_supported()

    torch.manual_seed(args.seed)
    if device_type == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")  # enable TF32 Tensor Cores

    B, T = args.micro_batch_size, args.seq_len
    if args.total_batch_size % (B * T) != 0:
        raise ValueError(f"total_batch_size ({args.total_batch_size}) must be divisible by B*T ({B*T})")
    grad_accum_steps = args.total_batch_size // (B * T)

    print(f"Device: {device} | bfloat16: {use_bf16} | compile: {args.compile}")
    print(f"Batch: B={B}, T={T} -> grad_accum_steps={grad_accum_steps} ({args.total_batch_size:,} tokens/step)")

    train_loader = ShardDataLoader(args.data_dir, split="train", B=B, T=T)
    val_loader = ShardDataLoader(args.data_dir, split="val", B=B, T=T)
    print(f"Loaded {len(train_loader.shards)} train shard(s), {len(val_loader.shards)} val shard(s)")

    config = GPT2Config(block_size=max(1024, T), vocab_size=args.vocab_size)
    raw_model = GPT2(config).to(device)
    optimizer = configure_optimizer(raw_model, args.weight_decay, args.max_lr, device_type)
    print(f"Model parameters: {sum(p.numel() for p in raw_model.parameters()):,}")

    os.makedirs(args.out_dir, exist_ok=True)
    latest_path = os.path.join(args.out_dir, "latest.pt")
    log_path = os.path.join(args.out_dir, "log.txt")

    start_step = 0
    last_val_loss = None

    if args.resume and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        train_loader.load_state_dict(ckpt["train_loader"])
        start_step = ckpt["step"]
        last_val_loss = ckpt.get("val_loss")
        print(f"Resumed from {latest_path} at step {start_step} (last val_loss={last_val_loss})")
    elif args.resume:
        print(f"No checkpoint found at {latest_path}; starting fresh from step 0")

    # Compile AFTER loading weights into raw_model; always save raw_model.state_dict()
    model = torch.compile(raw_model) if args.compile else raw_model

    for step in range(start_step, args.max_steps):
        t0 = time.perf_counter()
        is_last = (step == args.max_steps - 1)

        # Periodic validation loss
        if step % args.eval_every == 0 or is_last:
            last_val_loss = evaluate(model, val_loader, args.eval_steps, device, device_type, use_bf16)
            val_ppl = math.exp(min(20.0, last_val_loss))
            msg = f"step {step:5d} | val_loss {last_val_loss:.4f} | val_ppl {val_ppl:.2f}"
            print(msg)
            with open(log_path, "a") as f:
                f.write(msg + "\n")

        # Training step with gradient accumulation
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for _ in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(x, targets=y)
            # Divide loss so summed gradients equal the mean over the full global batch
            loss = loss / grad_accum_steps
            loss_accum += loss.detach().item()
            loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()

        lr = get_lr(step, args.max_lr, args.min_lr, args.warmup_steps, args.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.step()
        if device_type == "cuda":
            torch.cuda.synchronize()

        dt = time.perf_counter() - t0
        tok_per_sec = args.total_batch_size / dt
        print(
            f"step {step:5d}/{args.max_steps} | loss {loss_accum:.4f} | lr {lr:.2e} | "
            f"norm {grad_norm:.2f} | {dt*1000:6.1f}ms | {tok_per_sec:,.0f} tok/s"
        )
        with open(log_path, "a") as f:
            f.write(f"step {step:5d} | train_loss {loss_accum:.4f} | lr {lr:.6e}\n")

        # Save resumable latest.pt (and periodic permanent milestones)
        if (step > 0 and step % args.save_every == 0) or is_last:
            save_checkpoint(latest_path, config, raw_model, optimizer, step + 1, train_loader, last_val_loss)
            print(f"Saved checkpoint -> {latest_path} (next step: {step + 1})")

        if step > 0 and step % args.milestone_every == 0:
            mile_path = os.path.join(args.out_dir, f"step_{step:05d}.pt")
            save_checkpoint(mile_path, config, raw_model, optimizer, step + 1, train_loader, last_val_loss)
            print(f"Saved milestone -> {mile_path}")

    print("Training complete!")


if __name__ == "__main__":
    main()
