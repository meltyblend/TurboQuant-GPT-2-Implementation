"""
prepare_data.py

Stream a Hugging Face text dataset (FineWeb-Edu or TinyStories), tokenize it
with GPT-2's BPE tokenizer (multi-threaded Rust via tiktoken), and save compact
uint16 .npy shards ready for train.py.

Shard 0 is always saved as val_000000.npy (held-out validation split);
shards 1+ are saved as train_000001.npy, train_000002.npy, ...

Quick local smoke-test slice (~4 MB, takes ~5-10 seconds):
    python prepare_data.py --dataset fineweb-edu --out_dir data/fineweb_tiny \
        --max_tokens 2000000 --shard_size 500000

Full FineWeb-Edu 10B tokens (~20 GB, run inside Colab / cloud):
    python prepare_data.py --dataset fineweb-edu --out_dir /content/drive/MyDrive/fineweb10B \
        --max_tokens 10000000000 --shard_size 100000000
"""

import argparse
import os

from datasets import load_dataset
import numpy as np
import tiktoken
from tqdm import tqdm


DATASETS = {
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", text_col="text"),
    "tinystories": dict(path="roneneldan/TinyStories", name=None, split="train", text_col="text"),
}


def save_shard(out_dir, shard_idx, tokens):
    split = "val" if shard_idx == 0 else "train"
    path = os.path.join(out_dir, f"{split}_{shard_idx:06d}.npy")
    np.save(path, tokens)
    print(f"Saved {path} ({len(tokens):,} tokens, {tokens.nbytes / 1024 / 1024:.1f} MB)")


def main():
    p = argparse.ArgumentParser(description="Stream and tokenize dataset into uint16 .npy shards")
    p.add_argument("--dataset", choices=list(DATASETS), default="fineweb-edu")
    p.add_argument("--out_dir", type=str, default="data/fineweb_tiny")
    p.add_argument("--max_tokens", type=int, default=2_000_000, help="Stop after writing this many tokens")
    p.add_argument("--shard_size", type=int, default=500_000, help="Tokens per .npy shard")
    p.add_argument("--doc_batch", type=int, default=1024, help="Documents tokenized per multi-threaded batch")
    p.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    args = p.parse_args()

    if args.max_tokens < 2 * args.shard_size:
        raise ValueError("max_tokens must be at least 2 * shard_size so you get >=1 val shard and >=1 train shard")

    os.makedirs(args.out_dir, exist_ok=True)
    spec = DATASETS[args.dataset]
    print(f"Streaming {spec['path']} ({spec['name'] or 'default'}) -> {args.out_dir}")

    ds = load_dataset(spec["path"], name=spec["name"], split=spec["split"], streaming=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]  # 50256

    shard_buf = np.empty((args.shard_size,), dtype=np.uint16)
    shard_pos = 0
    shard_idx = 0
    total_written = 0

    text_batch = []
    pbar = tqdm(total=args.max_tokens, unit="tok", unit_scale=True)

    def flush_batch(texts):
        nonlocal shard_buf, shard_pos, shard_idx, total_written
        encoded_docs = enc.encode_ordinary_batch(texts, num_threads=args.threads)
        for doc_tokens in encoded_docs:
            # Prefix every document with <|endoftext|> (50256)
            arr = np.empty(len(doc_tokens) + 1, dtype=np.uint16)
            arr[0] = eot
            arr[1:] = doc_tokens

            offset = 0
            while offset < len(arr) and total_written < args.max_tokens:
                space = args.shard_size - shard_pos
                remaining_budget = args.max_tokens - total_written
                take = min(len(arr) - offset, space, remaining_budget)

                shard_buf[shard_pos : shard_pos + take] = arr[offset : offset + take]
                shard_pos += take
                offset += take
                total_written += take
                pbar.update(take)

                if shard_pos == args.shard_size:
                    save_shard(args.out_dir, shard_idx, shard_buf)
                    shard_idx += 1
                    shard_pos = 0

            if total_written >= args.max_tokens:
                return True
        return False

    for row in ds:
        text_batch.append(row[spec["text_col"]])
        if len(text_batch) >= args.doc_batch:
            done = flush_batch(text_batch)
            text_batch.clear()
            if done:
                break

    if text_batch and total_written < args.max_tokens:
        flush_batch(text_batch)

    if shard_pos > 0:
        save_shard(args.out_dir, shard_idx, shard_buf[:shard_pos])

    pbar.close()
    print(f"Done! Wrote {total_written:,} tokens across {shard_idx + (1 if shard_pos > 0 else 0)} shard(s).")


if __name__ == "__main__":
    main()
