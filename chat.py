"""
chat.py

Interactive terminal interface for talking to your trained GPT-2 model (or
pretrained OpenAI GPT-2) with live token streaming and real-time KV-cache /
TurboQuant memory stats.

Examples:
    # Interactive completion with your FineWeb-Edu 10B model + 4-bit TurboQuant
    python chat.py --checkpoint gpt2_fineweb10B.pt --turboquant_bits 4

    # Multi-turn Q&A mode (uses a few-shot Q:/A: primer + persistent KV cache)
    python chat.py --checkpoint gpt2_fineweb10B.pt --turboquant_bits 4 --mode qa

    # Compare against OpenAI pretrained GPT-2 in FP32
    python chat.py
"""

import argparse
import time
import tiktoken
import torch

from MyGPT2 import GPT2
from generate import sample_next_token
from kv_cache import KVCache
from turboquant import TurboQuantKVCache

EOT_TOKEN = 50256

QA_PRIMER = (
    "Q: What is gravity?\n"
    "A: Gravity is the fundamental force that attracts objects with mass toward each other.\n\n"
    "Q: What is photosynthesis?\n"
    "A: Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce food and oxygen.\n\n"
)


def make_cache(model, bits, use_qjl, sink_tokens, device):
    if bits > 0:
        head_dim = model.config.n_embd // model.config.n_head
        return TurboQuantKVCache(
            model.config.n_layer,
            head_dim=head_dim,
            bits=bits,
            use_qjl=use_qjl,
            sink_tokens=sink_tokens,
            device=device,
        )
    return KVCache(model.config.n_layer)


@torch.no_grad()
def stream_reply(model, enc, prompt_text, cache, max_new_tokens, temperature, top_k, device, stop_on_qa=False):
    """Feed prompt_text into `cache` and stream newly generated tokens live."""
    new_ids = enc.encode(prompt_text)
    max_ctx = model.config.block_size

    # Guard against overflowing GPT-2's 1024-token context window
    if cache.seq_len + len(new_ids) + 1 >= max_ctx:
        print("\n[Context limit reached — resetting KV cache]")
        return None, 0, 0.0

    allowed_new = min(max_new_tokens, max_ctx - cache.seq_len - len(new_ids))
    if allowed_new <= 0:
        return "", 0, 0.0

    idx = torch.tensor([new_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    logits, _ = model(idx, kv_cache=cache)
    next_token = sample_next_token(logits, temperature=temperature, top_k=top_k)

    gen_ids = []
    printed = ""

    for _ in range(allowed_new):
        tok_id = next_token.item()
        if tok_id == EOT_TOKEN:
            break

        gen_ids.append(tok_id)
        decoded = enc.decode(gen_ids)

        # In Q&A mode, stop cleanly before "Q" is ever fed back into the KV cache
        if stop_on_qa and ("\nQ" in decoded):
            cut = decoded.split("\nQ")[0]
            if len(cut) > len(printed):
                print(cut[len(printed):], end="", flush=True)
            printed = cut
            break

        # Avoid printing partial multi-byte UTF-8 sequences mid-character
        if not decoded.endswith("\ufffd"):
            delta = decoded[len(printed):]
            if delta:
                print(delta, end="", flush=True)
                printed = decoded

        # Stop before exceeding block_size on the next forward call
        if cache.seq_len + 1 >= max_ctx:
            break

        logits, _ = model(next_token, kv_cache=cache)
        next_token = sample_next_token(logits, temperature=temperature, top_k=top_k)

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print()  # newline after streamed response
    return printed, len(gen_ids), elapsed


def print_help():
    print(
        "\nCommands:\n"
        "  /mode complete|qa  Switch between raw text completion and multi-turn Q&A\n"
        "  /bits 0|2|3|4      Switch KV cache (0 = FP32, 2/3/4 = bit-packed TurboQuant)\n"
        "  /temp <float>      Set temperature (0 = greedy, 0.7-0.9 = natural sampling)\n"
        "  /tokens <int>      Set max new tokens per reply\n"
        "  /reset             Clear KV cache / conversation history\n"
        "  /help              Show these commands\n"
        "  /quit              Exit\n"
    )


def parse_args():
    p = argparse.ArgumentParser(description="Interactive terminal chat/completion for MyGPT2 + TurboQuant")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to train.py checkpoint (.pt); omit for OpenAI gpt2")
    p.add_argument("--mode", choices=["complete", "qa"], default="complete", help="complete = base continuation; qa = few-shot Q&A")
    p.add_argument("--turboquant_bits", type=int, default=4, help="0 = FP32 KVCache; 2/3/4 = TurboQuantKVCache")
    p.add_argument("--use_qjl", action="store_true", help="Enable 1-bit QJL on Keys when using TurboQuant")
    p.add_argument("--sink_tokens", type=int, default=4, help="Initial FP16 attention-sink tokens for TurboQuant")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_new_tokens", type=int, default=150)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint} on {device}...")
        model = GPT2.from_checkpoint(args.checkpoint, device=device).eval()
    else:
        print(f"Loading pretrained OpenAI gpt2 on {device}...")
        model = GPT2.from_pretrained("gpt2").to(device).eval()

    enc = tiktoken.get_encoding("gpt2")

    mode = args.mode
    bits = args.turboquant_bits
    use_qjl = args.use_qjl
    sink_tokens = args.sink_tokens
    temperature = args.temperature
    top_k = args.top_k
    max_new_tokens = args.max_new_tokens

    cache = make_cache(model, bits, use_qjl, sink_tokens, device)
    qa_primed = False

    cache_desc = f"TurboQuant {bits}-bit (sink={sink_tokens})" if bits > 0 else "FP32 KVCache"
    print(f"Ready! mode={mode} | cache={cache_desc} | temp={temperature} | max_tokens={max_new_tokens}")
    print("Type a prompt (or /help for commands, /quit to exit).\n")

    while True:
        try:
            prompt_label = "Q> " if mode == "qa" else "Prompt> "
            user_input = input(prompt_label).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        # Handle slash commands
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()
            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/reset":
                cache = make_cache(model, bits, use_qjl, sink_tokens, device)
                qa_primed = False
                print("[Cache cleared]")
            elif cmd == "/mode" and len(parts) == 2 and parts[1] in ("complete", "qa"):
                mode = parts[1]
                cache = make_cache(model, bits, use_qjl, sink_tokens, device)
                qa_primed = False
                print(f"[Switched to mode={mode} and cleared cache]")
            elif cmd == "/bits" and len(parts) == 2 and parts[1] in ("0", "2", "3", "4"):
                bits = int(parts[1])
                cache = make_cache(model, bits, use_qjl, sink_tokens, device)
                qa_primed = False
                label = f"TurboQuant {bits}-bit" if bits > 0 else "FP32 KVCache"
                print(f"[Switched cache to {label} and cleared cache]")
            elif cmd == "/temp" and len(parts) == 2:
                temperature = float(parts[1])
                print(f"[temperature={temperature}]")
            elif cmd == "/tokens" and len(parts) == 2:
                max_new_tokens = int(parts[1])
                print(f"[max_new_tokens={max_new_tokens}]")
            else:
                print("[Unknown command — type /help]")
            continue

        if mode == "complete":
            # Fresh cache per completion prompt so unrelated prompts don't bleed together
            cache = make_cache(model, bits, use_qjl, sink_tokens, device)
            print(user_input, end="", flush=True)
            _, n_tok, dt = stream_reply(
                model, enc, user_input, cache, max_new_tokens, temperature, top_k, device, stop_on_qa=False
            )
        else:
            # Persistent multi-turn Q&A cache
            prefix = QA_PRIMER if not qa_primed else "\n\n"
            formatted = f"{prefix}Q: {user_input}\nA:"
            print("A:", end="", flush=True)
            reply, n_tok, dt = stream_reply(
                model, enc, formatted, cache, max_new_tokens, temperature, top_k, device, stop_on_qa=True
            )
            if reply is None:
                # Cache filled up -> reset and retry this turn cleanly
                cache = make_cache(model, bits, use_qjl, sink_tokens, device)
                formatted = f"{QA_PRIMER}Q: {user_input}\nA:"
                print("A:", end="", flush=True)
                _, n_tok, dt = stream_reply(
                    model, enc, formatted, cache, max_new_tokens, temperature, top_k, device, stop_on_qa=True
                )
            qa_primed = True

        tok_s = (n_tok / dt) if dt > 0 else 0.0
        mem_mb = cache.memory_bytes() / 1024 / 1024
        print(f"[{n_tok} tok | {tok_s:.1f} tok/s | KV cache: {mem_mb:.2f} MB ({cache.seq_len}/{model.config.block_size} tok)]\n")


if __name__ == "__main__":
    main()
