import torch
from MyGPT2 import GPT2, GPT2Config
from kv_cache import KVCache

torch.manual_seed(0)

model = GPT2(GPT2Config()).eval()

#fake batch of 2 sequences, each 20 tokens long
tokens = torch.randint(0, 50257, (2,20))

with torch.no_grad():
    #referencing normal GPT2 with no cache including all 20 tokens at once

    ref_logits, _ =model(tokens)

    # test 1: prefill first 10 tokens an then decoding 1 token at a time
    cache = KVCache(model.config.n_layer)
    chunks = []

    # prefilling tokens 0-9
    logits, _ =model(tokens[:, :10], kv_cache=cache)
    chunks.append(logits)

    #decodeing tokens 10-19 one at a time
    for t in range(10, 20):
        # t:t+1 keeps the shape (2,1) plain tokens[:, t] would shrink to (2,)
        logits, _ =model(tokens[:, t:t+1], kv_cache=cache)
        chunks.append(logits)

    cached_logits = torch.cat(chunks, dim=1)
    diff_decode = (cached_logits - ref_logits).abs().max().item()
    print(f"Test 1 (prefill + 1-by-1 decode) max diff: {diff_decode:.6f}")

    # test 2 chunked prefill checking the else branch
    cache2 = KVCache(model.config.n_layer)
    c1, _ = model(tokens[:, 0:6], kv_cache=cache2)
    c2, _ = model(tokens[:, 6:13], kv_cache=cache2)
    c3, _ = model(tokens[:, 13:20], kv_cache=cache2)

    chunked_logits = torch.cat([c1, c2, c3], dim=1)
    diff_chunked = (chunked_logits - ref_logits).abs().max().item()
    print(f"test 2 chunked prefill      max diff: {diff_chunked:.6f}")