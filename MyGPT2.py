"""
MyGPT2.py

A GPT-2 decoder-only transformer in PyTorch.

This file holds only the model: the config, attention, feed-forward layer,
transformer block and the full language model. Training, data loading and
evaluation live elsewhere, so this module can be imported (for example by the
KV-cache and TurboQuant code) without side effects.

Usage:
    from MyGPT2 import GPT2, GPT2Config

    model = GPT2(GPT2Config())             # randomly initialized 124M model
    model = GPT2.from_pretrained("gpt2")   # OpenAI's released weights

Run `python MyGPT2.py` to check that the pretrained weights load and that the
outputs match the Hugging Face reference model.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    block_size: int = 1024   # context length: the most tokens the model sees at once
    vocab_size: int = 50257  # GPT-2 BPE vocabulary
    n_layer: int = 12        # number of transformer blocks
    n_head: int = 12         # attention heads per block
    n_embd: int = 768        # width of the residual stream


# Hyperparameters of the four checkpoints OpenAI released.
GPT2_SIZES = {
    "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),   # 124M
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M
    "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),  # 774M
    "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M
}


class CausalSelfAttention(nn.Module):
    """
    Multi-head masked self-attention.

    Every token produces a query, a key and a value vector per head.
        Attention(Q, K, V) = softmax(Q K^T / sqrt(head_dim) + M) V
    where M is -inf above the diagonal, so a token can only look at itself
    and the tokens before it.
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must split evenly across heads"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # a single fused projection produces Q, K and V for every head at once
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # mixes the concatenated head outputs back into the residual stream
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.is_residual_proj = True

    def forward(self, x, kv_cache=None, layer_idx=None):
        B, T, C = x.shape

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # (B, T, C) -> (B, n_head, T, head_dim) so each head attends on its own
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        #1. save the new k,v and get back all k, v seen so far
        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)

        #2. how many tokens were in the cache before this step
        # total keys = k.size(2), new tokens = T, past_len = k.size(2) - T
        past_len = k.size(2) - T

        #3. picking the right causal mask for the shape of q (T) vs k (past_len + T)
        if past_len == 0:
            # prefill or no cache: square (TxT) attention use built in causal mask
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            #single token decode: this 1 token is at the end, so it can see all keys
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            #multi token chunked prefil (adding 4 new tokens to 10 cached ones)
            q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(k.size(2), device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos # true = allowed to attend
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        # (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class FeedForward(nn.Module):
    """Position-wise MLP: widen to 4 * n_embd, apply GELU, project back."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()  # exact GELU; OpenAI's GPT-2 used the tanh approximation
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.is_residual_proj = True

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class TransformerBlock(nn.Module):
    """
    One pre-norm decoder layer:
        x = x + Attention(LayerNorm(x))     tokens exchange information
        x = x + FeedForward(LayerNorm(x))   each token is processed on its own
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x, kv_cache=None, layer_idx=None):
        # forwards kv_cache and layer_idx into self.attn 
        x = x + self.attn(self.ln_1(x), kv_cache=kv_cache, layer_idx=layer_idx)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2(nn.Module):
    """
    Token + position embeddings -> n_layer transformer blocks -> final
    LayerNorm -> linear projection onto the vocabulary.

    Submodule names (transformer.wte, h.N.attn.c_attn, ...) follow OpenAI's
    GPT-2 checkpoint so the released weights load by name.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embeddings
            wpe=nn.Embedding(config.block_size, config.n_embd),  # learned position embeddings
            h=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),                    # final layer norm
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight tying: the input embedding and the output projection share one matrix
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # GPT-2 initialization: weights ~ N(0, 0.02), biases = 0.
        # Projections that write into the residual stream are scaled by
        # 1/sqrt(2 * n_layer): every block adds two of them (attention + MLP),
        # and without the scaling the residual stream's variance grows with depth.
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "is_residual_proj", False):
                std /= (2 * self.config.n_layer) ** 0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, kv_cache=None):
        """
        idx:     (B, T) token ids
        targets: optional (B, T) next-token ids; when given, the loss is computed too
        returns: logits of shape (B, T, vocab_size), and the loss (or None)
        """
        B, T = idx.shape

        # how many tokens already cached
        past_len = kv_cache.seq_len if kv_cache is not None else 0

        #checking the total length
        if past_len + T > self.config.block_size:
            raise ValueError(f"sequence length {past_len + T} exceeds block_size {self.config.block_size}")

        #offset positions
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)  # (B, T, n_embd)

        #passing layer_idx and cache
        for layer_idx, block in enumerate(self.transformer.h):
            x = block(x, kv_cache=kv_cache, layer_idx=layer_idx)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type="gpt2"):
        """
        Build a GPT2 of the given size and copy in OpenAI's released weights,
        downloaded through Hugging Face `transformers`.
        """
        if model_type not in GPT2_SIZES:
            raise ValueError(f"unknown model_type {model_type!r}; expected one of {list(GPT2_SIZES)}")
        from transformers import GPT2LMHeadModel

        model = cls(GPT2Config(**GPT2_SIZES[model_type]))  # vocab 50257, context 1024
        own_state = model.state_dict()
        hf_state = GPT2LMHeadModel.from_pretrained(model_type).state_dict()

        # OpenAI stored these as Conv1D weights, shaped (in_features, out_features).
        # nn.Linear wants (out_features, in_features), so they get transposed.
        conv1d_weights = ("attn.c_attn.weight", "attn.c_proj.weight",
                          "mlp.c_fc.weight", "mlp.c_proj.weight")

        with torch.no_grad():
            for name, param in own_state.items():
                if name not in hf_state:
                    # lm_head shares its tensor with wte, so it is already filled
                    if name == "lm_head.weight":
                        continue
                    raise KeyError(f"{name} not found in the {model_type} checkpoint")
                src = hf_state[name]
                if name.endswith(conv1d_weights):
                    src = src.t()
                if src.shape != param.shape:
                    raise ValueError(f"shape mismatch for {name}: "
                                     f"checkpoint {tuple(src.shape)} vs model {tuple(param.shape)}")
                param.copy_(src)

        return model

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """Load a GPT2 checkpoint saved by train.py."""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        config = GPT2Config(**cfg) if isinstance(cfg, dict) else cfg
        model = cls(config)
        state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        model.load_state_dict(state)
        return model.to(device)


if __name__ == "__main__":
    # Self-test: load the pretrained weights and compare against Hugging Face.
    from transformers import GPT2LMHeadModel

    torch.manual_seed(0)
    idx = torch.randint(0, 50257, (2, 64))

    ours = GPT2.from_pretrained("gpt2").eval()
    ref = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    print(f"parameters: {sum(p.numel() for p in ours.parameters()):,}")

    with torch.no_grad():
        our_logits, _ = ours(idx)
        ref_logits = ref(idx).logits

    # Small differences are expected: this model uses exact GELU and
    # Hugging Face uses the tanh approximation.
    max_diff = (our_logits - ref_logits).abs().max().item()
    top1_match = (our_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    print(f"max |logit difference|: {max_diff:.4f}")
    print(f"top-1 prediction agreement: {top1_match:.2%}")
