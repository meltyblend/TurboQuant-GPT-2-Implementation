import time
import tiktoken
import torch

from MyGPT2 import GPT2
from kv_cache import KVCache


@torch.no_grad()
def generate_no_cache(model, idx, max_new_tokens):
    # slow way to feed the ENTIRE growing sequence back in every step.
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        # logits is (B, T, vocab_size) they take only the last tokens prediction
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # shape (B, 1)
        idx = torch.cat([idx, next_token], dim=1)
    return idx


@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens):
    cache = KVCache(model.config.n_layer)

    # 1. prefill: run the whole prompt at once to populate the cache
    logits, _ = model(idx, kv_cache=cache)
    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [idx, next_token]

    # 2. decode: feed only the single newest token each step
    for _ in range(max_new_tokens - 1):
        logits, _ = model(next_token, kv_cache=cache)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)

    return torch.cat(generated, dim=1), cache


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on:", device)

    model = GPT2.from_pretrained("gpt2").to(device).eval()

    enc = tiktoken.get_encoding("gpt2")
    prompt = "In a distant future where computers can compress memories,"
    idx = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)

    max_new_tokens = 150

    # warm up the GPU once so CUDA setup time doesn't skew our benchmark
    if device == "cuda":
        _ = generate_with_cache(model, idx, max_new_tokens=5)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    out_no_cache = generate_no_cache(model, idx, max_new_tokens)
    if device == "cuda":
        torch.cuda.synchronize()
    t_no_cache = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_cached, cache = generate_with_cache(model, idx, max_new_tokens)
    if device == "cuda":
        torch.cuda.synchronize()
    t_cached = time.perf_counter() - t0

    print("Exact token match:", torch.equal(out_no_cache, out_cached))
    print(f"No cache:   {t_no_cache:.3f}s")
    print(f"With cache: {t_cached:.3f}s  ({t_no_cache / t_cached:.2f}x faster)")
    print(f"Cache size: {cache.memory_bytes() / 1024 / 1024:.2f} MB for {cache.seq_len} tokens")
    print("\n--- Generated text ---")
    print(enc.decode(out_cached[0].tolist()))