import argparse
import math
import tiktoken
import torch
import torch.nn.functional as F

from MyGPT2 import GPT2
from kv_cache import KVCache
from turboquant import TurboQuantKVCache


@torch.no_grad()
def eval_next_tokens(model, tokens, prefill_len, cache):
    """
    prefill tokens[:, :prefill_len], then decode one token at a time through
    tokens[:, :-1], returning aligned logits that predict tokens[:, prefill_len:].
    """
    prefill_logits, _ = model(tokens[:, :prefill_len], kv_cache=cache)
    # the last prefill position predicts tokens[:, prefill_len]
    preds = [prefill_logits[:, -1:, :]]

    for t in range(prefill_len, tokens.size(1) - 1):
        logits, _ = model(tokens[:, t:t+1], kv_cache=cache)
        preds.append(logits)

    return torch.cat(preds, dim=1)  # shape (1, N - prefill_len, vocab_size)


def compute_metrics(logits, ref_logits, targets):
    """perplexity, KL divergence vs. FP32 baseline, and top-1 agreement."""
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    ppl = math.exp(loss.item())

    # KL(P_ref || P_quant): invariant to constant logit shifts!
    log_p_ref = F.log_softmax(ref_logits, dim=-1)
    log_p_tq = F.log_softmax(logits, dim=-1)
    kl = F.kl_div(log_p_tq, log_p_ref.exp(), reduction="batchmean").item() / logits.size(1)

    top1 = (logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    return ppl, kl, top1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark TurboQuant KV-cache compression on GPT-2")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to train.py checkpoint (.pt); omit for OpenAI gpt2")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.checkpoint:
        print(f"Loading custom checkpoint: {args.checkpoint}")
        model = GPT2.from_checkpoint(args.checkpoint, device=device).eval()
    else:
        print("Loading pretrained OpenAI gpt2 weights")
        model = GPT2.from_pretrained("gpt2").to(device).eval()

    enc = tiktoken.get_encoding("gpt2")
    # ~250-token passage so perplexity is meaningful and sink overhead is realistic
    text = (
        "Large language models generate text one token at a time, and storing "
        "every previous key and value vector in full precision quickly consumes "
        "gigabytes of GPU memory during long conversations. During prefill, the "
        "entire prompt is processed in parallel, keeping GPU tensor cores busy. "
        "During decoding, however, each new token requires reading the entire "
        "history of cached keys and values from high-bandwidth memory, making "
        "inference severely memory-bandwidth bound rather than compute bound.\n\n"
        "A major challenge in compressing the KV cache is that transformer "
        "activations often contain sharp outlier channels: a few coordinates "
        "carry values ten to fifty times larger than the rest. Naive uniform "
        "quantization stretches its limited bucket range to cover those outliers, "
        "crushing all the small informative channels to zero. TurboQuant solves "
        "this without needing any calibration data by first normalizing each "
        "vector onto the unit sphere and applying a random orthogonal rotation. "
        "The rotation spreads every outlier evenly across all dimensions so that "
        "every coordinate follows the same tight Beta distribution. An optimal "
        "Lloyd-Max scalar codebook then maps each coordinate into just a few "
        "bits, while an optional one-bit quantized Johnson-Lindenstrauss step "
        "removes inner-product bias on the residual error.\n\n"
        "In practice, transformers also rely heavily on attention sinks: the "
        "first few tokens in a sequence absorb a large share of baseline "
        "attention mass across many heads. Protecting just those initial sink "
        "tokens in half precision costs almost no memory on long contexts while "
        "preventing quantization noise from destabilizing the entire sequence."
    )
    tokens = torch.tensor([enc.encode(text)], dtype=torch.long, device=device)
    prefill_len = 64
    targets = tokens[:, prefill_len:]

    # 1. Uncompressed FP32 baseline
    full_cache = KVCache(model.config.n_layer)
    ref_logits = eval_next_tokens(model, tokens, prefill_len, full_cache)
    ref_ppl, _, _ = compute_metrics(ref_logits, ref_logits, targets)
    full_bytes = full_cache.memory_bytes()
    print(
        f"Baseline FP32 cache | PPL: {ref_ppl:6.2f} | "
        f"size: {full_bytes / 1024 / 1024:.2f} MB for {full_cache.seq_len} tokens "
        f"(evaluating {targets.size(1)} next-token predictions)"
    )

    # 2. Compare sink_tokens=0 vs sink_tokens=4 across bit-widths and MSE vs QJL
    for sink_tokens in [0, 4]:
        print(f"\n=== TurboQuant with sink_tokens = {sink_tokens} ===")
        for bits in [4, 3, 2]:
            for use_qjl in [False, True]:
                tq_cache = TurboQuantKVCache(
                    model.config.n_layer,
                    head_dim=64,
                    bits=bits,
                    use_qjl=use_qjl,
                    sink_tokens=sink_tokens,
                    device=device,
                )
                tq_logits = eval_next_tokens(model, tokens, prefill_len, tq_cache)
                ppl, kl, top1 = compute_metrics(tq_logits, ref_logits, targets)
                tq_bytes = tq_cache.memory_bytes()
                ratio = full_bytes / tq_bytes
                mode = "Prod (QJL)" if use_qjl else "MSE only  "

                print(
                    f"{bits}-bit {mode} | PPL: {ppl:6.2f} ({ppl - ref_ppl:+6.2f}) | "
                    f"KL: {kl:.4f} | top-1: {top1:5.1%} | "
                    f"{tq_bytes / 1024:6.1f} KB ({ratio:.1f}x smaller)"
                )
