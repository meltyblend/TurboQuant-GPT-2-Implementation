import torch


def pack_bits(x, bits):
    """
    pack unsigned integer values in [0, 2^bits - 1] along the last dimension
    into compact uint8 bytes.
      x:    (..., dim) uint8 tensor where dim is divisible by 8 (e.g. 64)
      bits: 1, 2, 3, or 4
    """
    assert x.shape[-1] % 8 == 0, "last dimension must be divisible by 8"
    x = x.to(torch.uint8)

    if bits in (1, 2, 4):
        per_byte = 8 // bits
        mask = (1 << bits) - 1  # 1->0b1, 2->0b11, 4->0b1111

        # grouping every `per_byte` values together along the last dim
        groups = x.reshape(*x.shape[:-1], -1, per_byte)
        packed = torch.zeros(groups.shape[:-1], dtype=torch.uint8, device=x.device)
        for i in range(per_byte):
            packed |= (groups[..., i] & mask) << (i * bits)
        return packed

    elif bits == 3:
        # 8 three-bit numbers = 24 bits = 3 exact bytes!
        groups = x.reshape(*x.shape[:-1], -1, 8).to(torch.int32)
        buf = torch.zeros(groups.shape[:-1], dtype=torch.int32, device=x.device)
        for i in range(8):
            buf |= (groups[..., i] & 0x7) << (3 * i)  # fills bits 0..23

        # split the 24-bit integer into 3 uint8 bytes
        b0 = (buf & 0xFF).to(torch.uint8)          # bits 0..7
        b1 = ((buf >> 8) & 0xFF).to(torch.uint8)   # bits 8..15
        b2 = ((buf >> 16) & 0xFF).to(torch.uint8)  # bits 16..23
        return torch.stack([b0, b1, b2], dim=-1).reshape(*x.shape[:-1], -1)

    else:
        raise ValueError(f"bits must be 1, 2, 3, or 4 (got {bits})")


def unpack_bits(packed, bits):
    """reverse pack_bits: restore (..., dim) uint8 tensor of bucket IDs."""
    if bits in (1, 2, 4):
        per_byte = 8 // bits
        mask = (1 << bits) - 1
        parts = [(packed >> (i * bits)) & mask for i in range(per_byte)]
        return torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], -1)

    elif bits == 3:
        # reassemble every 3 bytes back into a 24-bit int32, then extract 8 values
        b = packed.reshape(*packed.shape[:-1], -1, 3).to(torch.int32)
        buf = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        parts = [((buf >> (3 * i)) & 0x7).to(torch.uint8) for i in range(8)]
        return torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], -1)

    else:
        raise ValueError(f"bits must be 1, 2, 3, or 4 (got {bits})")


if __name__ == "__main__":
    # fake GPT-2 KV tensor shape: (B=1, n_head=12, T=100, head_dim=64)
    shape = (1, 12, 100, 64)
    fp32_bytes = torch.empty(shape, dtype=torch.float32).numel() * 4
    print(f"Original FP32 tensor: {fp32_bytes / 1024:.1f} KB\n")

    for bits in [1, 2, 3, 4]:
        # random valid bucket indices in [0, 2^bits - 1]
        x = torch.randint(0, 2 ** bits, shape, dtype=torch.uint8)
        packed = pack_bits(x, bits)
        unpacked = unpack_bits(packed, bits)

        exact_match = torch.equal(x, unpacked)
        real_bytes = packed.numel() * packed.element_size()
        print(
            f"{bits}-bit | exact round-trip: {exact_match} | "
            f"packed shape: {tuple(packed.shape)} | "
            f"real size: {real_bytes / 1024:5.1f} KB ({fp32_bytes / real_bytes:.1f}x smaller than FP32)"
        )
