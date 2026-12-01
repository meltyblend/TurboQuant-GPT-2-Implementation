import argparse
import time
import tiktoken
import torch
import torch.nn.functional as F

from MyGPT2 import GPT2
from kv_cache import KVCache
from turboquant import TurboQuantKVCache

GPT2_REAL_VOCAB = 50257  # real tiktoken IDs are 0..50256 (ignore padded logits >= 50257)


def sample_next_token(logits, temperature=0.0, top_k=50):
    """Pick the next token: greedy argmax if temperature==0, else temperature + top-k sampling."""
    next_logits = logits[:, -1, :GPT2_REAL_VOCAB]
    if temperature <= 0.0:
        return next_logits.argmax(dim=-1, keepdim=True)
    next_logits = next_logits / temperature
    if top_k > 0:
        top_vals, top_idx = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)), dim=-1)
        probs = F.softmax(top_vals, dim=-1)
        return top_idx.gather(-1, torch.multinomial(probs, num_samples=1))
    probs = F.softmax(next_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_no_cache(model, idx, max_new_tokens, temperature=0.0, top_k=50):
    # slow way: feed the ENTIRE growing sequence back in every step.
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        next_token = sample_next_token(logits, temperature=temperature, top_k=top_k)
        idx = torch.cat([idx, next_token], dim=1)
    return idx


@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens, cache=None, temperature=0.0, top_k=50):
    if cache is None:
        cache = KVCache(model.config.n_layer)

    # 1. prefill: run the whole prompt at once to populate the cache
    logits, _ = model(idx, kv_cache=cache)
    next_token = sample_next_token(logits, temperature=temperature, top_k=top_k)
    generated = [idx, next_token]

    # 2. decode: feed only the single newest token each step
    for _ in range(max_new_tokens - 1):
        logits, _ = model(next_token, kv_cache=cache)
        next_token = sample_next_token(logits, temperature=temperature, top_k=top_k)
        generated.append(next_token)

    return torch.cat(generated, dim=1), cache


def parse_args():
    p = argparse.ArgumentParser(description="Generate text with GPT-2 + KVCache / TurboQuant")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to train.py checkpoint (.pt); omit for OpenAI gpt2")
    p.add_argument("--prompt", type=str, default="In a distant future where computers can compress memories,")
    p.add_argument("--max_new_tokens", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy argmax; e.g. 0.8 for sampling")
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--turboquant_bits", type=int, default=0, help="0 = FP32 KVCache; 2/3/4 = TurboQuantKVCache")
    p.add_argument("--use_qjl", action="store_true", help="Enable QJL on Keys when using --turboquant_bits")
    p.add_argument("--sink_tokens", type=int, default=4, help="FP16 attention-sink tokens for TurboQuant")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on:", device)

    if args.checkpoint:
        print(f"Loading custom checkpoint: {args.checkpoint}")
        model = GPT2.from_checkpoint(args.checkpoint, device=device).eval()
    else:
        print("Loading pretrained OpenAI gpt2 weights")
        model = GPT2.from_pretrained("gpt2").to(device).eval()

    enc = tiktoken.get_encoding("gpt2")
    idx = torch.tensor([enc.encode(args.prompt)], dtype=torch.long, device=device)

    def make_cache():
        if args.turboquant_bits > 0:
            head_dim = model.config.n_embd // model.config.n_head
            return TurboQuantKVCache(
                model.config.n_layer,
                head_dim=head_dim,
                bits=args.turboquant_bits,
                use_qjl=args.use_qjl,
                sink_tokens=args.sink_tokens,
                device=device,
            )
        return KVCache(model.config.n_layer)

    # Warm up the GPU once so CUDA setup time doesn't skew our benchmark
    if device == "cuda":
        _ = generate_with_cache(model, idx, max_new_tokens=5, cache=make_cache())
        torch.cuda.synchronize()

    if args.temperature == 0.0 and args.turboquant_bits == 0:
        t0 = time.perf_counter()
        out_no_cache = generate_no_cache(model, idx, args.max_new_tokens)
        if device == "cuda":
            torch.cuda.synchronize()
        t_no_cache = time.perf_counter() - t0
    else:
        out_no_cache = None
        t_no_cache = None

    t0 = time.perf_counter()
    out_cached, cache = generate_with_cache(
        model, idx, args.max_new_tokens,
        cache=make_cache(), temperature=args.temperature, top_k=args.top_k,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    t_cached = time.perf_counter() - t0

    if out_no_cache is not None:
        print("Exact token match:", torch.equal(out_no_cache, out_cached))
        print(f"No cache:   {t_no_cache:.3f}s")
        print(f"With cache: {t_cached:.3f}s  ({t_no_cache / t_cached:.2f}x faster)")
    else:
        cache_label = f"TurboQuant {args.turboquant_bits}-bit" if args.turboquant_bits > 0 else "FP32 KVCache"
        print(f"{cache_label}: {t_cached:.3f}s for {args.max_new_tokens} tokens")

    print(f"Cache size: {cache.memory_bytes() / 1024 / 1024:.2f} MB for {cache.seq_len} tokens")
    print("\n--- Generated text ---")
    print(enc.decode(out_cached[0].tolist()))
