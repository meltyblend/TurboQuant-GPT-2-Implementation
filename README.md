# TurboQuant-GPT-2-Implementation

A from-scratch PyTorch implementation of **GPT-2 (124M)** paired with a pluggable **KV cache**, real **1/2/3/4-bit packing**, and **TurboQuant** KV-cache compression (Zandieh et al., [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)).

The transformer model, uncompressed KV cache, bit-packer, and TurboQuant compression pipeline (random orthogonal rotation, Lloyd-Max scalar codebooks, 1-bit QJL residual correction, and FP16 attention-sink protection) are built as clean, standalone modules so every component can be tested and benchmarked independently.

> **Status:** Complete! From-scratch GPT-2 124M architecture, pluggable KV cache, real 1/2/3/4-bit packing, full TurboQuant (`TurboQuant_mse` + `TurboQuant_prod` + attention sinks), and full 10B-token FineWeb-Edu pretraining on **Lambda Cloud `4x H100 (80 GB SXM5)`** (`val_loss = 3.0696`, `val_ppl = 21.53`, `~1.76M tok/s`) are all complete and benchmarked locally on both OpenAI GPT-2 and our custom-trained weights.

> **Hardware note:** Local development, KV-cache/TurboQuant inference benchmarks, and training smoke tests run on a single **NVIDIA RTX 4070 Super (12 GB)**. Full 10B-token pretraining runs on **Lambda Cloud `4x NVIDIA H100 (80 GB SXM5)`** (104 vCPUs, 900 GiB RAM, 11 TiB NVMe SSD, Lambda Stack 24.04) via PyTorch DDP (`torchrun`).

---

## Motivation

During autoregressive LLM decoding, the KV cache grows linearly with sequence length and batch size, making decoding **memory-bandwidth bound**. For GPT-2 124M in FP32, storing cached keys and values costs:

```text
2 (K & V) × 12 layers × 12 heads × 64 head_dim × 4 bytes = 73,728 bytes (~72 KB) per token
```

At full `1024`-token context across a batch of `32`, the FP32 KV cache alone consumes **2.3 GB** (nearly 5× the model's weight size). **TurboQuant** compresses KV vectors online—without any calibration dataset—using three ideas:

1. **Unit-sphere normalization + random orthogonal rotation ($\Pi$):** Normalizes each 64-dim head vector to unit length and multiplies by a fixed Haar-random orthogonal matrix $\Pi$. This spreads sharp outlier channels evenly across all 64 dimensions so every coordinate follows the same tight Beta distribution $f(t) \propto (1 - t^2)^{(d-3)/2}$ with $\sigma = 1/\sqrt{64} = 0.125$.
2. **Lloyd-Max scalar quantization (`TurboQuant_mse`):** Precomputes the mathematically optimal $2^b$ centroids for that Beta distribution once per bit-width ($b \in \{1, 2, 3, 4\}$), placing more precision near zero and fewer buckets in the tails.
3. **1-bit QJL residual correction (`TurboQuant_prod`):** Reserves 1 bit to store the sign of a random Gaussian projection of the leftover MSE residual $r = k - \hat{k}_{\text{mse}}$, eliminating the systematic inner-product bias of MSE-optimal quantization on Keys.

---

## Repository Contents

```text
MyGPT2.py                Clean GPT-2 model (124M–1.5B configs), HF weight loader, KV-cache support
kv_cache.py              Uncompressed FP32 KVCache baseline (seq_len, update, memory_bytes)
bitpack.py               Real 1-, 2-, 3-, and 4-bit packing/unpacking into compact uint8 tensors
turboquant.py            Random rotation, Lloyd-Max codebook, 1-bit QJL, and TurboQuantKVCache
prepare_data.py          Multi-threaded Rust (`tiktoken`) FineWeb-Edu / TinyStories shard tokenizer
train.py                 Single-GPU & multi-GPU DDP (`torchrun`) GPT-2 trainer with atomic save/resume
generate.py              Greedy / sampled cached generation speed & memory benchmark
chat.py                  Interactive live-streaming CLI (completion & multi-turn Q&A with TurboQuant)
test_kv_cache.py         Numerical equivalence tests (prefill + 1-by-1 decode + chunked prefill)
test_turboquant_gpt2.py  End-to-end GPT-2 perplexity, KL divergence, top-1, and VRAM benchmark
requirements.txt         Python dependencies
```

---

## Architecture

[MyGPT2.py](MyGPT2.py) implements the standard GPT-2 pre-norm decoder stack (`124,439,808` parameters for the 124M config) and supports loading OpenAI's released checkpoints (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`):

| Component | Specification |
| :--- | :--- |
| Layers | 12 |
| Heads | 12 |
| Embedding dim | 768 |
| Head dim | 64 *(power of 2, identical across all 4 GPT-2 sizes)* |
| Context length | 1024 |
| Vocab size | 50,257 (GPT-2 BPE via `tiktoken`) |
| Activation | GELU |
| Attention | `F.scaled_dot_product_attention` with prefill, 1-token decode, and chunked-prefill masking |
| Weight tying | Input token embeddings (`wte`) shared with output head (`lm_head`) |
| Cache interface | Pluggable `kv_cache` (`seq_len`, `update`, `memory_bytes`) — zero model edits to swap caches |

---

## Setup & Usage

```bash
git clone https://github.com/meltyblend/TurboQuant-GPT-2-Implementation.git
cd TurboQuant-GPT-2-Implementation
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the standalone tests and benchmarks in order:

```bash
python MyGPT2.py                # Verify pretrained weight loading vs. Hugging Face GPT-2
python kv_cache.py              # Standalone KV-cache shape test
python test_kv_cache.py         # Prove cached == uncached GPT-2 (prefill, decode, chunked)
python generate.py              # Cached vs. uncached 150-token generation & memory check
python bitpack.py               # Verify lossless 1/2/3/4-bit packing & real byte sizes
python turboquant.py            # Verify rotation, Lloyd-Max distortion, and QJL bias removal
python test_turboquant_gpt2.py  # End-to-end GPT-2 perplexity, KL, top-1 & real VRAM benchmark
```

---

## How to Use the Model

You can run the model with **either** OpenAI's pretrained GPT-2 weights (downloaded automatically when `--checkpoint` is omitted) **or** your own checkpoint trained with `train.py` (`--checkpoint gpt2_fineweb10B.pt`).

*Note: Both OpenAI GPT-2 and our FineWeb-Edu 10B checkpoint are **pretrained base language models** (not instruction/chat fine-tuned). They work best as text completers—start an explanation or sentence, or use `--mode qa` for few-shot `Q: / A:` prompting.*

### 1. Interactive Live Streaming (`chat.py`)

Loads the model once onto your GPU and streams tokens live with real-time speed and KV-cache memory stats:

```bash
# Quickest start — OpenAI pretrained GPT-2 + 4-bit TurboQuant (no local checkpoint needed)
python chat.py --turboquant_bits 4

# Your own trained checkpoint + 4-bit bit-packed TurboQuant
python chat.py --checkpoint gpt2_fineweb10B.pt --turboquant_bits 4

# Multi-turn Q&A mode (few-shot Q:/A: primer + persistent KV cache)
python chat.py --checkpoint gpt2_fineweb10B.pt --turboquant_bits 4 --mode qa
```

Commands available inside `chat.py`:

| Command | Effect |
| :--- | :--- |
| `/mode complete` or `/mode qa` | Switch between raw text completion and multi-turn `Q: / A:` mode |
| `/bits 0\|2\|3\|4` | Switch between uncompressed FP32 (`0`) and bit-packed TurboQuant (`2`, `3`, `4`) |
| `/temp <float>` | Set sampling temperature (`0` = greedy, `0.7–0.9` = natural) |
| `/tokens <int>` | Set max new tokens generated per turn |
| `/reset` | Clear the KV cache and conversation history |
| `/quit` | Exit |

### 2. One-Shot Generation & Benchmarks (`generate.py`, `test_turboquant_gpt2.py`)

```bash
# Generate with OpenAI pretrained GPT-2 + uncompressed FP32 KV cache
python generate.py --prompt "Black holes are regions of spacetime where" --temperature 0.8

# Generate with your own trained checkpoint + 4-bit bit-packed TurboQuant KV cache
python generate.py \
    --checkpoint gpt2_fineweb10B.pt \
    --turboquant_bits 4 \
    --sink_tokens 4 \
    --temperature 0.8 \
    --top_k 50 \
    --max_new_tokens 200 \
    --prompt "Photosynthesis is the process by which"

# Run the full TurboQuant PPL / KL / VRAM benchmark on a custom checkpoint
python test_turboquant_gpt2.py --checkpoint gpt2_fineweb10B.pt
```

| Flag (`generate.py`) | Default | Purpose |
| :--- | :---: | :--- |
| `--checkpoint` | `None` | Path to a `.pt` checkpoint from `train.py` (omit to use OpenAI `gpt2`) |
| `--prompt` | built-in | Starting text for the model to continue |
| `--max_new_tokens` | `150` | Number of new tokens to generate |
| `--temperature` | `0.0` | `0.0` = greedy `argmax` (deterministic); `0.7–0.9` = natural sampling |
| `--top_k` | `50` | Restricts sampling to the top-k most likely next tokens |
| `--turboquant_bits` | `0` | `0` = FP32 `KVCache`; `2`, `3`, or `4` = bit-packed `TurboQuantKVCache` |
| `--sink_tokens` | `4` | Number of initial attention-sink tokens kept in FP16 |
| `--use_qjl` | `False` | Enables 1-bit QJL residual correction on Keys (`TurboQuant_prod`) |

### 3. Using the Model Directly in Python

```python
import torch
from MyGPT2 import GPT2
from turboquant import TurboQuantKVCache

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GPT2.from_checkpoint("gpt2_fineweb10B.pt", device=device).eval()  # or GPT2.from_pretrained("gpt2")
cache = TurboQuantKVCache(model.config.n_layer, head_dim=64, bits=4, use_qjl=False, sink_tokens=4, device=device)

# Prefill prompt, then decode one token at a time with `kv_cache=cache`
logits, _ = model(prompt_ids, kv_cache=cache)
```

---

## Training Setup & Cloud Hardware

### Training Recipe (`train.py` + `prepare_data.py`)
- **Dataset:** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`), streamed and tokenized via `prepare_data.py` using multi-threaded Rust `tiktoken` into compact `uint16` `.npy` shards (`val_000000.npy` + `train_000001..99.npy`, 100M tokens / 200 MB per shard, `<|endoftext|>` = `50256` document delimiters).
- **Model & Precision:** GPT-2 124M (`vocab_size=50304` padded to a multiple of 64 for Tensor Core efficiency; `124,475,904` parameters), `bfloat16` autocast, TF32 matmuls, and `torch.compile`.
- **Optimization:** Fused `AdamW` (`betas=(0.9, 0.95)`, `weight_decay=0.1` on 2D weights/embeddings only, `0.0` on biases and LayerNorms), gradient norm clipping at `1.0`, linear warmup (`715` steps) + cosine decay (`6e-4 → 6e-5`) over `19,073` steps (`524,288` tokens/step ≈ `10B` tokens).
- **Multi-GPU DDP & Checkpointing:** Auto-detects `torchrun` DDP (NCCL/NVLink) with lockstep non-overlapping `ShardDataLoader` slicing, deferred `require_backward_grad_sync` on accumulation micro-steps, and atomic `latest.pt.tmp → latest.pt` save/resume (restoring model, optimizer, step, and exact shard position).

### Hardware Configuration

| Stage | Hardware | Batch Config | Notes |
| :--- | :--- | :--- | :--- |
| **Local dev & smoke test** | 1× NVIDIA RTX 4070 Super (12 GB) | `B=4, T=256`, `4,096` tok/step | 2M-token FineWeb-Edu slice tokenized in `2s` (`820K tok/s`); 40-step run dropped `val_loss` `10.95 → 7.73` (`val_ppl 57,215 → 2,274`) at `~33.5K tok/s` |
| **Full 10B pretraining** | **Lambda Cloud `4x H100 (80 GB SXM5)`** (104 vCPUs, 900 GiB RAM, 11 TiB NVMe SSD, Lambda Stack 24.04) | `B=64/gpu, T=1024`, `grad_accum=2` (`524,288` tok/step) | 10B tokenization at `~3.8–4.4M tok/s` (~40 min); 19,073 training steps at **`~1.75–1.83M tok/s`** (~33% MFU, ~1 hr 37 min) reaching **`val_loss = 3.0696` (`val_ppl = 21.53`)** |

### Running Training

```bash
# 1) Tokenize FineWeb-Edu 10B into uint16 shards (100M tokens/shard)
python3 prepare_data.py \
    --dataset fineweb-edu \
    --out_dir data/fineweb10B \
    --max_tokens 10000000000 \
    --shard_size 100000000 \
    --threads 64

# 2) Train on 4x H100 via PyTorch DDP
torchrun --standalone --nproc_per_node=4 train.py \
    --data_dir data/fineweb10B \
    --out_dir checkpoints \
    --micro_batch_size 64 \
    --seq_len 1024 \
    --total_batch_size 524288 \
    --max_steps 19073 \
    --warmup_steps 715 \
    --eval_every 250 \
    --save_every 500 \
    --milestone_every 5000 \
    --compile \
    --resume
```

---

## Measurements & Ablation Results

All measurements below were collected on a single **NVIDIA RTX 4070 Super (12 GB)** with PyTorch 2.11 and pretrained OpenAI `gpt2` (124M) weights.

### 1. KV Cache Equivalence & Baseline (`test_kv_cache.py`, `generate.py`)

| Check | Measured Result |
| :--- | :--- |
| Prefill + 1-by-1 decode vs. uncached (`max \|logit diff\|`) | `0.000003` (FP32 exact match) |
| Chunked prefill vs. uncached (`max \|logit diff\|`) | `0.000002` (FP32 exact match) |
| 150-token greedy generation exact token match | `True` (150 / 150 identical) |
| 150-token wall-clock (`B=1`, CUDA eager mode) | `1.106s` (no cache) vs. `1.081s` (cached, `1.02×`)* |
| Uncompressed FP32 KV cache size (`159` tokens) | `11.18 MB` (exact match to `159 × 73,728 B`) |

*\*At `B=1` and `159` tokens on an RTX 4070 Super, eager Python kernel-launch overhead dominates compute; KV-cache speedups scale dramatically at longer sequences and larger batch sizes.*

### 2. TurboQuant Component Verification (`turboquant.py`, `head_dim = 64`)

**Random Orthogonal Rotation ($\Pi$)** on a synthetic `(1, 12, 4, 64)` outlier tensor (`channel 0 = 50.0`, other 63 channels `~0.1`):
- Orthogonality error $\|\Pi^T \Pi - I\|_\infty$: `0.0000005`
- Unit-vector `max |coord|`: `0.9999` (before rotation) → `0.3065` (after rotation)
- Rotated coordinate std: `0.1248` (theoretical $1/\sqrt{64} = 0.125$)
- Round-trip reconstruction error: `0.000023`

**Lloyd-Max Distortion (`TurboQuant_mse`)** on the same outlier tensor:

| Bit-width | Levels | Relative MSE | Norm Ratio ($\|\hat{x}\| / \|x\|$) |
| :---: | :---: | :---: | :---: |
| 1-bit | 2 | `0.3619` | `0.8010` |
| 2-bit | 4 | `0.1021` | `0.9361` |
| 3-bit | 8 | `0.0262` | `0.9981` |
| 4-bit | 16 | `0.0084` | `1.0283` |

**Inner-Product Bias (`TurboQuant_mse` vs. `TurboQuant_prod`)** over 2,000 correlated $(q, k)$ pairs (true mean $\langle q, k \rangle = 64.1$):

| Total Bits | `TurboQuant_mse` Bias | `TurboQuant_prod` (QJL) Bias |
| :---: | :---: | :---: |
| 2-bit | `-7.339` | **`-0.106`** (~70× lower bias) |
| 3-bit | `-2.171` | **`-0.019`** (>100× lower bias) |
| 4-bit | `-0.546` | **`-0.038`** (~14× lower bias) |

### 3. Real Bit-Packing Verification (`bitpack.py`)

Tested on shape `(1, 12, 100, 64)` (uncompressed FP32 = `300.0 KB`):

| Bit-width | Lossless Round-Trip | Packed Shape | Real Tensor Size | vs. FP32 |
| :---: | :---: | :---: | :---: | :---: |
| 1-bit | `True` | `(1, 12, 100, 8)` | `9.4 KB` | `32.0×` smaller |
| 2-bit | `True` | `(1, 12, 100, 16)` | `18.8 KB` | `16.0×` smaller |
| 3-bit | `True` | `(1, 12, 100, 24)` | `28.1 KB` | `10.7×` smaller |
| 4-bit | `True` | `(1, 12, 100, 32)` | `37.5 KB` | `8.0×` smaller |

### 4. End-to-End GPT-2 124M TurboQuant Benchmark (`test_turboquant_gpt2.py`)

Evaluated on a 308-token passage (64-token prefill, 244 next-token predictions, 307 cached tokens). Memory numbers reflect **real allocated PyTorch tensor bytes** (`memory_bytes()`), including bit-packed indices, QJL sign bits, FP16 norms, and FP16 attention-sink buffers.

- **Uncompressed FP32 Baseline:** `PPL = 112.95`*, `Size = 21.59 MB`

| Config | `sink_tokens` | PPL | $\Delta$PPL | KL vs. FP32 | Top-1 Match | Real Cache Size | vs. FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-bit MSE only** | `0` | **`114.69`** | **`+1.74`** | **`0.0313`** | `86.9%` | `2,935.7 KB` | **`7.5×`** |
| **4-bit MSE only** | `4` | `117.45` | `+4.50` | `0.0331` | **`88.9%`** | `3,041.4 KB` | `7.3×` |
| 4-bit Prod (QJL) | `0` | `136.16` | `+23.21` | `0.2008` | `69.7%` | `3,022.0 KB` | `7.3×` |
| 4-bit Prod (QJL) | `4` | `138.39` | `+25.44` | `0.1942` | `75.0%` | `3,126.7 KB` | `7.1×` |
| **3-bit MSE only** | `0` | `133.23` | `+20.28` | `0.1646` | `73.0%` | `2,244.9 KB` | `9.8×` |
| **3-bit MSE only** | `4` | **`129.43`** | **`+16.48`** | **`0.1348`** | `72.5%` | `2,359.7 KB` | **`9.4×`** |
| 3-bit Prod (QJL) | `0` | `274.70` | `+161.75` | `0.8617` | `45.9%` | `2,331.3 KB` | `9.5×` |
| 3-bit Prod (QJL) | `4` | `273.28` | `+160.33` | `0.9226` | `44.7%` | `2,444.9 KB` | `9.0×` |
| 2-bit MSE only | `0` | `218.75` | `+105.80` | `0.6343` | `55.7%` | `1,554.2 KB` | `14.2×` |
| 2-bit MSE only | `4` | `220.60` | `+107.66` | `0.5911` | `54.1%` | `1,677.9 KB` | `13.2×` |
| 2-bit Prod (QJL) | `0` | `882.01` | `+769.06` | `1.9935` | `24.2%` | `1,640.5 KB` | `13.5×` |
| 2-bit Prod (QJL) | `4` | `775.78` | `+662.83` | `1.9016` | `20.9%` | `1,763.2 KB` | `12.5×` |

*\*Absolute baseline PPL is elevated because the test passage discusses post-2019 ML terminology (`TurboQuant`, `prefill`, `attention sinks`) outside GPT-2's 2019 training corpus; $\Delta$PPL and KL isolate quantization drift directly.*

#### Key Takeaways From These Measurements
1. **4-bit `TurboQuant_mse` is nearly lossless at 7.5× real compression:** `+1.74` PPL (+1.5%), `0.0313` KL divergence, and `86.9%–88.9%` top-1 token agreement while cutting real cache memory from `21.59 MB` down to `2.94 MB`.
2. **Bias vs. Variance trade-off on GPT-2 (`head_dim = 64`):** Although `TurboQuant_prod` (QJL) removes >98% of inner-product bias on synthetic dot products, spending 1 bit on QJL instead of an extra MSE bit leaves a $4\times$ larger MSE residual and injects $O(\frac{\pi/2}{d}\|r\|^2)$ random variance—roughly $6\times$ higher attention-score variance (matching the measured `0.2008 / 0.0313 = 6.4×` KL ratio at 4-bit!). Because GPT-2's `head_dim = 64` is half that of modern 128-dim models and `softmax` amplifies variance exponentially, **pure `TurboQuant_mse` consistently outperforms `TurboQuant_prod` on GPT-2**.
3. **Attention-sink protection (`sink_tokens = 4`)** noticeably stabilizes 3-bit MSE (`PPL 133.23 → 129.43`, `KL 0.1646 → 0.1348`) and boosts 4-bit top-1 match (`86.9% → 88.9%`) at minimal memory overhead.

### 5. Custom FineWeb-Edu 10B Training & TurboQuant Benchmark (`train.py`, `gpt2_fineweb10B.pt`)

**4× H100 (80 GB SXM5) Validation Trajectory (`train_log.txt`, 19,073 steps = ~10B tokens):**

| Step | Validation Loss | Validation Perplexity |
| :---: | :---: | :---: |
| `0` | `10.9522` | `57,081.17` |
| `1,000` | `4.1406` | `62.84` |
| `5,000` | `3.3518` | `28.55` |
| `9,000` | `3.2116` | `24.82` |
| `15,000` | `3.1052` | `22.31` |
| `19,000` | `3.0723` | `21.59` |
| **`19,072` (Final)** | **`3.0696`** | **`21.53`** |

![GPT-2 124M FineWeb-Edu 10B Training and Validation Loss Curve](assets/training_loss_curve.png)

**Local Generation Check (`python generate.py --checkpoint gpt2_fineweb10B.pt --turboquant_bits 4 --temperature 0.8`):**
- Generated 150 coherent, on-topic tokens on an RTX 4070 Super with a **1.59 MB** real bit-packed 4-bit KV cache (`159` tokens, vs. `11.18 MB` in FP32 — **7.0× smaller**).

**TurboQuant Ablation on Custom FineWeb-Edu 10B Weights (`test_turboquant_gpt2.py --checkpoint gpt2_fineweb10B.pt`):**
- **Uncompressed FP32 Baseline:** `PPL = 134.91`, `Size = 21.59 MB` (`307` cached tokens)

| Config | `sink_tokens` | PPL | $\Delta$PPL | KL vs. FP32 | Top-1 Match | Real Cache Size | vs. FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-bit MSE only** | `0` | `156.33` | `+21.43` | `0.1354` | `74.6%` | `2,935.7 KB` | **`7.5×`** |
| **4-bit MSE only** | `4` | **`153.81`** | **`+18.90`** | **`0.1239`** | **`76.2%`** | `3,041.4 KB` | **`7.3×`** |
| 4-bit Prod (QJL) | `0` | `300.36` | `+165.46` | `0.7675` | `53.3%` | `3,022.0 KB` | `7.3×` |
| 4-bit Prod (QJL) | `4` | `324.66` | `+189.76` | `0.7751` | `50.4%` | `3,126.7 KB` | `7.1×` |
| **3-bit MSE only** | `0` | **`219.26`** | **`+84.35`** | **`0.4300`** | `65.2%` | `2,244.9 KB` | **`9.8×`** |
| **3-bit MSE only** | `4` | `221.48` | `+86.57` | `0.4612` | **`65.6%`** | `2,359.7 KB` | `9.4×` |
| 3-bit Prod (QJL) | `0` | `708.12` | `+573.21` | `1.5649` | `36.1%` | `2,331.3 KB` | `9.5×` |
| 3-bit Prod (QJL) | `4` | `615.35` | `+480.44` | `1.4800` | `38.1%` | `2,444.9 KB` | `9.0×` |
| 2-bit MSE only | `0` | `472.87` | `+337.96` | `1.1928` | `43.4%` | `1,554.2 KB` | `14.2×` |
| 2-bit MSE only | `4` | `566.77` | `+431.86` | `1.3627` | `36.1%` | `1,677.9 KB` | `13.2×` |
| 2-bit Prod (QJL) | `0` | `879.60` | `+744.69` | `1.9204` | `25.0%` | `1,640.5 KB` | `13.5×` |
| 2-bit Prod (QJL) | `4` | `893.07` | `+758.17` | `1.8957` | `27.9%` | `1,763.2 KB` | `12.5×` |

![TurboQuant KV-Cache Ablation Comparing OpenAI GPT-2 and Custom FineWeb-Edu 10B GPT-2](assets/turboquant_ablation.png)

- **Cross-model comparison:** Our custom FineWeb-Edu model reproduced the exact same QJL variance gap (`0.7675 / 0.1354 = 5.7×` higher KL at 4-bit vs. OpenAI's `6.4×`), confirming it is a structural property of `head_dim = 64`. Its slightly higher overall 4-bit KL (`0.1239` vs. OpenAI's `0.0331`) is consistent with single-epoch `0.0`-dropout pretraining producing sharper, less noise-regularized KV activations than OpenAI's multi-epoch `0.1`-dropout training.

---

## Roadmap

| Phase | Component | Status |
| :---: | :--- | :--- |
| 0 | GPT-2 124M from-scratch implementation (`MyGPT2.py`) | Complete |
| 1 | Pluggable KV cache & incremental decoding (`kv_cache.py`, `generate.py`) | Complete |
| 2 | Random orthogonal rotation ($\Pi$) & unit-sphere normalization | Complete |
| 3 | Lloyd-Max scalar codebook quantization (`TurboQuant_mse`) | Complete |
| 4 | 1-bit QJL residual correction (`TurboQuant_prod`) & attention sinks | Complete |
| 5 | Real 1/2/3/4-bit packing & VRAM verification (`bitpack.py`) | Complete |
| 6 | FineWeb-Edu 10B streaming tokenizer & DDP training pipeline (`prepare_data.py`, `train.py`) | Complete |
| 7 | Full 10B-token GPT-2 124M pretraining on Lambda Cloud `4x H100 (80 GB SXM5)` | Complete (`val_loss = 3.0696`) |
| 8 | TurboQuant ablation on custom-trained weights (`--checkpoint`) | Complete |
| 9 | HellaSwag zero-shot evaluation & Looped Transformer exploration | Planned |

---

## References

**Transformer Foundations & GPT-2**
- Vaswani et al., *Attention Is All You Need*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Rush et al., *The Annotated Transformer*. [Harvard NLP](https://nlp.seas.harvard.edu/annotated-transformer/)
- Hugging Face, *LLM Course, Chapter 1.4: How do Transformers work?* [huggingface.co](https://huggingface.co/learn/llm-course/chapter1/4)
- Karpathy, *Let's reproduce GPT-2 (124M)*. [YouTube](https://www.youtube.com/watch?v=l8pRSuU81PU&t=13272s)
- Holtzman et al., *The Curious Case of Neural Text Degeneration*. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)

**KV Caching & Inference Systems**
- Raschka, *Understanding and Coding the KV Cache in LLMs from Scratch*. [Ahead of AI](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) · [Code (`LLMs-from-scratch`)](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache)
- PyTorch Team, *Accelerating Generative AI with PyTorch II: GPT, Fast*. [PyTorch Blog](https://pytorch.org/blog/accelerating-generative-ai-2/) · [Code (`gpt-fast`)](https://github.com/pytorch-labs/gpt-fast)
- kipply, *Transformer Inference Arithmetic*. [kipp.ly](https://kipp.ly/transformer-inference-arithmetic/)
- Hugging Face, *KV Cache Strategies* ([Docs](https://huggingface.co/docs/transformers/en/kv_cache)), *KV Caching Explained* ([Blog](https://huggingface.co/blog/not-lain/kv-caching)), *KV Cache from scratch in nanoVLM* ([Blog](https://huggingface.co/blog/nanovlm-kv-cache)), and *Key-Value Cache Quantization* ([Blog](https://huggingface.co/blog/kv-cache-quantization))
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)*. [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)

**TurboQuant & KV-Cache Quantization Lineage**
- Google Research, *TurboQuant: Redefining AI Efficiency with Extreme Compression*. [Google Research Blog](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
- Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
- Han et al., *PolarQuant: Quantizing KV Caches with Polar Transformation*. [arXiv:2502.02617](https://arxiv.org/abs/2502.02617)
- Zandieh, Daliri, Han, *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*. [arXiv:2406.03482](https://arxiv.org/abs/2406.03482)

**Datasets & Infrastructure**
- *FineWeb-Edu*. [Hugging Face Datasets](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- *Lambda Cloud (`4x H100 80 GB SXM5` / Lambda Stack 24.04)*. [lambda.ai](https://lambda.ai/)
