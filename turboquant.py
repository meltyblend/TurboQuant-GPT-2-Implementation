import torch
import math

from bitpack import pack_bits, unpack_bits

def make_random_rotation(dim, seed=0):
    """Building a fixed random orthogonal (dim x dim) rotation matrix Pi"""
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(dim, dim, generator=gen)

    #QR decomposition turns a random matrix into an orthogonal matrix: Q(Q^T Q = I)
    q, r = torch.linalg.qr(g)

    # fixing the column sins so that the roation is uniformly random in all directions
    diag_sign = torch.sign(torch.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    pi = q * diag_sign

    return pi


def normalize_and_rotate(x, pi, eps=1e-8):
    """
    x: (..., dim) tensor of key or value vectors (B, 12, T, 64)
    pi: (dim, dim) orthogonal rotation matrix

    returns:
    y: (..., dim) rotated unit length vectors ready to quantize
    norm: (..., 1) original lenght of each vector save to undo later
    """
    #1. we measure each 64-dim vectors lenght and scale it to lenght 1
    norm = x.norm(dim=-1, keepdim=True)
    u = x / (norm + eps)

    #2. we rotate every vector using Pi spreading outliers evenly across all 64 dims
    y = u @ pi.T
    return y, norm


def unrotate_and_denormalize(y, norm, pi):
    """undoing normalize and rotate function by rotating back and 
        restoring the original vector length
    """

    u_back = y @ pi
    return u_back * norm


def build_lloyd_max_codebook(dim, bits, n_iters=100):
    """
    finding the optimal 2^bits centroids and 2^bits -1 boundaries for a 
    rotated unit vector in 'dim' dimensions using the lloyd-max algorithm
    """
    n_levels = 2 ** bits

    #1. exact PDF of one coordinate of a random unit vector in R^dim:
    # f(t) proportional to (1-t^2)^((dim-3)/2) on [-1,1]
    t = torch.linspace(-1.0, 1.0, 20001)
    weights = (1.0 - t ** 2).clamp(min=0.0) ** ((dim -3)/ 2.0)
    weights = weights /weights.sum()

    #2. starting the centroids spread across +- 3 std dev std = 1/sqrt(dim)
    std = dim ** -0.5
    centroids = torch.linspace(-3.0 * std, 3.0 * std, n_levels)

    #3. lloyd-max loop: alternate midpoint boundaries and weighted averages for centroids
    for _ in range(n_iters):
        boundaries = 0.5 * (centroids[:-1] + centroids[1:])
        bucket_ids = torch.bucketize(t, boundaries)
        for k in range(n_levels):
            mask = bucket_ids == k
            w_k = weights[mask].sum()
            if w_k > 0:
                centroids[k] = (t[mask] * weights[mask]).sum() / w_k

    #the last boundaries matching the converged centroids
    boundaries = 0.5 * (centroids[:-1] + centroids[1:])
    return centroids, boundaries


def quantize_mse(x, pi, boundaries):
    """
    compress x(..., dim) into integer bucket IDs + per-vector norms
    """
    y, norm = normalize_and_rotate(x, pi)

    #torch.bucketize will map each float from y to its nearest centroid index (0 .. 2^bits - 1)
    indices = torch.bucketize(y, boundaries).to(torch.uint8)
    return indices, norm


def dequantize_mse(indices, norm, pi, centroids):
    """
    reconstructing an approcimate x_hat from the stored bucket IDs and norms
    """

    #looking up each buckt ID in th codebook table then undoing the rotation and scaling
    y_hat = centroids[indices.long()]
    return unrotate_and_denormalize(y_hat, norm, pi)


def make_qjl_matrix(dim, seed=1):
    """building a fixed random Gaussian (dim x dim) projection matrix S for 1-bit QJL."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(dim, dim, generator=gen)


def quantize_prod(x, pi, boundaries, centroids, s_mat):
    """
    turboQuant_prod (for Keys):
      1: compress x with (b - 1)-bit TurboQuant_mse
      2: compress the leftover residual r = x - x_mse using 1-bit QJL signs
    """
    #1: (b - 1)-bit MSE quantizer
    indices, norm = quantize_mse(x, pi, boundaries)
    x_mse = dequantize_mse(indices, norm, pi, centroids)

    #2: 1-bit QJL on the leftover residual error
    residual = x - x_mse
    r_norm = residual.norm(dim=-1, keepdim=True)
    proj = residual @ s_mat.T
    signs = torch.where(proj >= 0, 1, -1).to(torch.int8)  # strictly +1 or -1
    return indices, norm, signs, r_norm


def dequantize_prod(indices, norm, signs, r_norm, pi, centroids, s_mat):
    """
    reconstructing an unbiased estimate of x for inner products <q, k>.
    """
    dim = s_mat.size(0)
    x_mse = dequantize_mse(indices, norm, pi, centroids)
    scale = math.sqrt(math.pi / 2.0) / dim
    qjl_correction = scale * r_norm * (signs.float() @ s_mat)
    return x_mse + qjl_correction


def _append_tuple(old, new):
    """helper: concatenate matching cached tensors along dim=2 (sequence length)."""
    if old is None:
        return new
    return tuple(torch.cat([a, b], dim=2) for a, b in zip(old, new))


class TurboQuantKVCache:
    """
    drop-in replacement for KVCache that compresses K and V with TurboQuant.
      - First `sink_tokens` tokens (attention sinks): kept uncompressed in FP16
      - Remaining tokens:
          - Keys:   TurboQuant_prod (if use_qjl=True) or TurboQuant_mse
          - Values: TurboQuant_mse
    """

    def __init__(self, n_layer, head_dim=64, bits=3, use_qjl=True, sink_tokens=0, device="cpu"):
        if use_qjl and bits < 2:
            raise ValueError("use_qjl=True needs bits >= 2 (at least 1 MSE bit + 1 QJL bit)")

        self.n_layer = n_layer
        self.head_dim = head_dim
        self.bits = bits
        self.use_qjl = use_qjl
        self.sink_tokens = sink_tokens
        self.v_bits = bits
        self.k_bits = (bits - 1) if use_qjl else bits

        # precompute fixed random rotation Pi, QJL matrix S, and Lloyd-Max codebooks once
        self.pi = make_random_rotation(head_dim, seed=42).to(device)
        self.s_mat = make_qjl_matrix(head_dim, seed=99).to(device)

        v_c, v_b = build_lloyd_max_codebook(head_dim, self.v_bits)
        self.v_centroids = v_c.to(device)
        self.v_boundaries = v_b.to(device)

        k_c, k_b = build_lloyd_max_codebook(head_dim, self.k_bits)
        self.k_centroids = k_c.to(device)
        self.k_boundaries = k_b.to(device)

        # uncompressed FP16 slots for the first `sink_tokens` attention-sink tokens
        self.k_sink = [None] * n_layer
        self.v_sink = [None] * n_layer

        # each layer stores a tuple of bit-packed tensors + FP16 norms
        self.k_cache = [None] * n_layer
        self.v_cache = [None] * n_layer

    @property
    def seq_len(self):
        sink_len = 0 if self.k_sink[0] is None else self.k_sink[0].size(2)
        quant_len = 0 if self.v_cache[0] is None else self.v_cache[0][0].size(2)
        return sink_len + quant_len

    def update(self, layer_idx, k_new, v_new):
        orig_dtype = k_new.dtype
        T = k_new.size(2)

        # 1. route the very first `sink_tokens` tokens into uncompressed FP16 storage
        cur_sink = 0 if self.k_sink[layer_idx] is None else self.k_sink[layer_idx].size(2)
        n_to_sink = min(T, max(0, self.sink_tokens - cur_sink))

        if n_to_sink > 0:
            k_s = k_new[:, :, :n_to_sink, :].half()
            v_s = v_new[:, :, :n_to_sink, :].half()
            if self.k_sink[layer_idx] is None:
                self.k_sink[layer_idx] = k_s
                self.v_sink[layer_idx] = v_s
            else:
                self.k_sink[layer_idx] = torch.cat([self.k_sink[layer_idx], k_s], dim=2)
                self.v_sink[layer_idx] = torch.cat([self.v_sink[layer_idx], v_s], dim=2)

        # 2. compress and BIT-PACK all remaining incoming tokens with TurboQuant
        k_q = k_new[:, :, n_to_sink:, :]
        v_q = v_new[:, :, n_to_sink:, :]

        if k_q.size(2) > 0:
            v_idx, v_norm = quantize_mse(v_q.float(), self.pi, self.v_boundaries)
            v_packed = pack_bits(v_idx, self.v_bits)
            self.v_cache[layer_idx] = _append_tuple(
                self.v_cache[layer_idx], (v_packed, v_norm.half())
            )

            if self.use_qjl:
                k_idx, k_norm, k_signs, k_rnorm = quantize_prod(
                    k_q.float(), self.pi, self.k_boundaries, self.k_centroids, self.s_mat
                )
                k_packed = pack_bits(k_idx, self.k_bits)
                signs_packed = pack_bits((k_signs > 0).to(torch.uint8), 1)
                self.k_cache[layer_idx] = _append_tuple(
                    self.k_cache[layer_idx], (k_packed, k_norm.half(), signs_packed, k_rnorm.half())
                )
            else:
                k_idx, k_norm = quantize_mse(k_q.float(), self.pi, self.k_boundaries)
                k_packed = pack_bits(k_idx, self.k_bits)
                self.k_cache[layer_idx] = _append_tuple(
                    self.k_cache[layer_idx], (k_packed, k_norm.half())
                )

        # 3. unpack + dequantize and reassemble [FP16 sink tokens] + [TurboQuant tokens]
        k_parts, v_parts = [], []

        if self.k_sink[layer_idx] is not None:
            k_parts.append(self.k_sink[layer_idx].to(orig_dtype))
            v_parts.append(self.v_sink[layer_idx].to(orig_dtype))

        if self.v_cache[layer_idx] is not None:
            v_packed_all, v_norm_all = self.v_cache[layer_idx]
            v_idx_all = unpack_bits(v_packed_all, self.v_bits)
            v_hat = dequantize_mse(v_idx_all, v_norm_all.float(), self.pi, self.v_centroids)
            v_parts.append(v_hat.to(orig_dtype))

            if self.use_qjl:
                k_packed_all, k_norm_all, signs_packed_all, k_rnorm_all = self.k_cache[layer_idx]
                k_idx_all = unpack_bits(k_packed_all, self.k_bits)
                k_signs_all = unpack_bits(signs_packed_all, 1).to(torch.int8) * 2 - 1
                k_hat = dequantize_prod(
                    k_idx_all, k_norm_all.float(), k_signs_all, k_rnorm_all.float(),
                    self.pi, self.k_centroids, self.s_mat,
                )
            else:
                k_packed_all, k_norm_all = self.k_cache[layer_idx]
                k_idx_all = unpack_bits(k_packed_all, self.k_bits)
                k_hat = dequantize_mse(k_idx_all, k_norm_all.float(), self.pi, self.k_centroids)
            k_parts.append(k_hat.to(orig_dtype))

        k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        return k_all, v_all

    def memory_bytes(self):
        """
        ACTUAL PyTorch bytes allocated in this cache (sinks + bit-packed K/V + FP16 norms).
        Same exact measurement as KVCache.memory_bytes() — no estimates!
        """
        total = 0
        for layer_idx in range(self.n_layer):
            if self.k_sink[layer_idx] is not None:
                total += self.k_sink[layer_idx].numel() * self.k_sink[layer_idx].element_size()
                total += self.v_sink[layer_idx].numel() * self.v_sink[layer_idx].element_size()
            if self.v_cache[layer_idx] is not None:
                for t in self.v_cache[layer_idx]:
                    total += t.numel() * t.element_size()
            if self.k_cache[layer_idx] is not None:
                for t in self.k_cache[layer_idx]:
                    total += t.numel() * t.element_size()
        return total


if __name__ == "__main__":
    dim = 64 # gpt2 head_dim
    pi = make_random_rotation(dim, seed=42)

    # checking if Pi is actually orthogonal (Pi^T @ Pi = I)
    ortho_err = (pi.T @ pi - torch.eye(dim)).abs().max().item()
    print(f"orthogonality error should be 0: {ortho_err:.7f}")

    # here we create a bad outlier tensor matching gpt2 kvcache (1, 12, 4, 64)
    # channel 0 is big (50.0) while the other 63 channels are tiny at 0.1
    torch.manual_seed(0)
    x = 0.1 * torch.randn(1, 12, 4, dim)
    x[..., 0] = 50.0

    y, norm = normalize_and_rotate(x, pi)
    print(f"Before rotation - max |coord| of unit vector: {(x / norm).abs().max().item():.4f}")
    print(f"After  rotation - max |coord| of unit vector: {y.abs().max().item():.4f}")
    print(f"After  rotation - std of coords (theory 0.125): {y.std().item():.4f}")

    #checking if we can undo the rotation and recover x with zero loss
    x_back = unrotate_and_denormalize(y, norm, pi)
    recon_err = (x_back - x).abs().max().item()
    print(f"Round-trip error (should be ~0): {recon_err:.6f}")

    print("\n---TurboQuant_mse across bit widths---")
    for bits in [1,2,3,4]:
        centroids, boundaries = build_lloyd_max_codebook(dim, bits)
        indices, norm = quantize_mse(x, pi, boundaries)
        x_hat = dequantize_mse(indices, norm, pi, centroids)

        #relative mse the squared error divided by the original squared length
        rel_mse = ((x_hat - x) ** 2).sum(dim=-1).mean() / (x ** 2).sum(dim=-1).mean()
        norm_ratio = (x_hat.norm(dim=-1) / x.norm(dim=-1)).mean()
        print(f"{bits}-bit ({2**bits:2d} levels) | rel MSE: {rel_mse:.4f} | norm ratio: {norm_ratio:.4f}")      
    
    print("\n--- inner-product bias test: TurboQuant_mse vs TurboQuant_prod ---")
    torch.manual_seed(0)
    s_mat = make_qjl_matrix(dim, seed=99)

    # 2000 correlated (q, k) pairs so the true dot product <q, k> is large (~64.0)
    k = torch.randn(2000, dim)
    q = k + 0.5 * torch.randn(2000, dim)
    true_dots = (q * k).sum(dim=-1)

    for total_bits in [2, 3, 4]:
        #1: spend all `total_bits` on pure TurboQuant_mse
        c_mse, b_mse = build_lloyd_max_codebook(dim, total_bits)
        idx_a, n_a = quantize_mse(k, pi, b_mse)
        k_mse = dequantize_mse(idx_a, n_a, pi, c_mse)
        mse_bias = ((q * k_mse).sum(dim=-1) - true_dots).mean().item()

        #2: TurboQuant_prod = (total_bits - 1) MSE bits + 1 QJL sign bit
        c_prod, b_prod = build_lloyd_max_codebook(dim, total_bits - 1)
        idx_b, n_b, signs, r_norm = quantize_prod(k, pi, b_prod, c_prod, s_mat)
        k_prod = dequantize_prod(idx_b, n_b, signs, r_norm, pi, c_prod, s_mat)
        prod_bias = ((q * k_prod).sum(dim=-1) - true_dots).mean().item()

        print(
            f"{total_bits}-bit | true <q,k>={true_dots.mean():.1f} | "
            f"MSE bias: {mse_bias:+7.3f} | Prod (QJL) bias: {prod_bias:+7.3f}"
        )