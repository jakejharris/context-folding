"""Randomized Hadamard Transform (RHT) + 4-bit Gaussian Lloyd-Max Quantizer.

Supports zero-overhead query-side orthogonal rotation:
  - Keys/Values are rotated once on write: x_rht = (x * r_l) @ H_d
  - Packed into uint8 nibbles [..., d // 2] + FP16 RMS scale [...,] (d/2 + 2 bytes/vector)
  - On attention readout, rotate ONLY the incoming query q_rht = (q * r_{l,K}) @ H_d,
    compute exact dot products q_rht @ K_rht^T and value sum o_rht = P @ V_rht in RHT space,
    and apply ONE inverse RHT o = (o_rht @ H_d) * r_{l,V} on the output!
"""

from __future__ import annotations

import torch

from .math_core import get_hadamard_matrix, get_rademacher_signs

# Exact 16-level Lloyd-Max optimal centroids for N(0, 1) (Max 1960 / Lloyd 1982)
_LLOYD4_LEVELS_LIST = [
    -2.7325780,
    -2.0690150,
    -1.6180490,
    -1.2561560,
    -0.9423370,
    -0.6567560,
    -0.3880440,
    -0.1283970,
    0.1283970,
    0.3880440,
    0.6567560,
    0.9423370,
    1.2561560,
    1.6180490,
    2.0690150,
    2.7325780,
]

_BOUNDS_CACHE: dict[str, torch.Tensor] = {}
_BYTE_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _get_lloyd4_bounds(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _BOUNDS_CACHE.get(key)
    if cached is not None:
        return cached
    lv = torch.tensor(_LLOYD4_LEVELS_LIST, dtype=torch.float32, device=device)
    bounds = 0.5 * (lv[:-1] + lv[1:])
    _BOUNDS_CACHE[key] = bounds
    return bounds


def _get_byte_lut(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    cached = _BYTE_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    lv = torch.tensor(_LLOYD4_LEVELS_LIST, dtype=torch.float32, device=device)
    b = torch.arange(256, dtype=torch.long, device=device)
    lo = lv[b & 0x0F]
    hi = lv[(b >> 4) & 0x0F]
    lut = torch.stack([lo, hi], dim=-1).to(dtype=dtype).contiguous()  # [256, 2]
    _BYTE_LUT_CACHE[key] = lut
    return lut


def rht4_kv_bytes_per_slot(num_kv_heads: int, head_dim: int) -> int:
    """Exact storage bytes per token slot across num_kv_heads for K4 + V4 + FP16 RMS scales."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for 4-bit nibble packing, got {head_dim}")
    # Per head: k_q4 (d/2 B) + k_scale (2 B) + v_q4 (d/2 B) + v_scale (2 B) = d + 4 B
    return int(num_kv_heads) * (int(head_dim) + 4)


def rht_forward(x: torch.Tensor, layer_id: int, stream: int = 0) -> torch.Tensor:
    """Apply orthonormal RHT T(x) = (x * r) @ H_d along the last dimension (returns FP32)."""
    d = x.shape[-1]
    seed_id = int(layer_id) * 2 + int(stream)
    rad = get_rademacher_signs(seed_id, d, x.device, torch.float32)
    H = get_hadamard_matrix(d, x.device, torch.float32)
    return (x.to(torch.float32) * rad) @ H


def rht_inverse(y: torch.Tensor, layer_id: int, stream: int = 0) -> torch.Tensor:
    """Exact inverse orthonormal RHT T^{-1}(y) = (y @ H_d) * r along the last dimension (returns FP32)."""
    d = y.shape[-1]
    seed_id = int(layer_id) * 2 + int(stream)
    rad = get_rademacher_signs(seed_id, d, y.device, torch.float32)
    H = get_hadamard_matrix(d, y.device, torch.float32)
    return (y.to(torch.float32) @ H) * rad


def pack_lloyd4(x_rht: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack RHT-rotated tensor [..., d] into (uint8[..., d // 2], fp16_scale[...,])."""
    d = x_rht.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"Last dimension must be even for uint8 nibble packing, got {d}")
    xf = x_rht.to(torch.float32)
    rms = torch.sqrt((xf * xf).mean(dim=-1).clamp(min=1e-12))
    scale_fp16 = rms.to(torch.float16).contiguous()
    rms_q = scale_fp16.to(torch.float32).clamp(min=1e-8).unsqueeze(-1)
    xn = xf / rms_q
    bounds = _get_lloyd4_bounds(xf.device)
    idx = torch.bucketize(xn, bounds).to(torch.uint8)
    packed = (idx[..., 0::2] | (idx[..., 1::2] << 4)).contiguous()
    return packed, scale_fp16


def unpack_lloyd4(
    packed: torch.Tensor,
    scale_fp16: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack (uint8[..., d // 2], fp16_scale[...,]) -> RHT-domain tensor [..., d] (zero Hadamard!)."""
    lut = _get_byte_lut(packed.device, dtype=dtype)
    # Index 256-entry [256, 2] LUT via int32 (half the index bytes of int64) and reshape (d//2, 2) -> d
    unpacked = lut[packed.to(torch.int32)].reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return unpacked.mul_(scale_fp16.to(dtype=dtype).unsqueeze(-1))


def quantize_rht4(
    x: torch.Tensor,
    layer_id: int,
    stream: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate x into RHT domain and pack to 4-bit Lloyd-Max (packed_uint8, scale_fp16)."""
    return pack_lloyd4(rht_forward(x, layer_id=layer_id, stream=stream))


def dequantize_rht4_unrotated(
    packed: torch.Tensor,
    scale_fp16: torch.Tensor,
    layer_id: int,
    stream: int = 0,
) -> torch.Tensor:
    """Unpack 4-bit Lloyd-Max and apply inverse RHT back to unrotated coordinates (FP32)."""
    return rht_inverse(unpack_lloyd4(packed, scale_fp16, dtype=torch.float32), layer_id=layer_id, stream=stream)


def rht_val_res_bytes_per_slot_head(head_dim: int) -> int:
    """Exact storage bytes per (head, slot) for 1-bit RHT sign-packed value residual + FP16 L1 scale.

    For d=128: 16 B packed sign bits + 2 B FP16 scale = 18 B.
    For d=64:   8 B packed sign bits + 2 B FP16 scale = 10 B.
    """
    if head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a multiple of 8 for 1-bit sign packing, got {head_dim}")
    return int(head_dim) // 8 + 2


def pack_sign1_rht(y_rht: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack RHT-domain residual `y = T x` [..., d] into (uint8[..., d // 8], fp16_scale[...,]).

    Uses exact least-squares optimal L1 scale `a = ||y||_1 / d`, guaranteeing
    `||x - T^T (a * sign(y))||^2 = ||x||^2 - ||T x||_1^2 / d <= ||x||^2` in real arithmetic.
    Zero vectors encode with exact `scale_fp16 == 0.0`.
    """
    d = int(y_rht.shape[-1])
    if d % 8 != 0:
        raise ValueError(f"Last dimension must be a multiple of 8 for sign packing, got {d}")
    yf = y_rht.to(torch.float32)
    a = yf.abs().mean(dim=-1)  # ||y||_1 / d
    scale_fp16 = a.to(torch.float16).contiguous()
    pos = (yf >= 0.0).reshape(*yf.shape[:-1], d // 8, 8).to(torch.uint8)
    shifts = torch.arange(8, device=yf.device, dtype=torch.uint8)
    packed = (pos << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()
    return packed, scale_fp16


def unpack_sign1_rht(
    packed: torch.Tensor,
    scale_fp16: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack 1-bit RHT sign residual (uint8[..., d // 8], fp16_scale[...,]) -> RHT-domain [..., d]."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(*packed.shape[:-1], packed.shape[-1] * 8)
    signs = bits.to(dtype=dtype).mul_(2.0).sub_(1.0)
    return signs.mul_(scale_fp16.to(dtype=dtype).unsqueeze(-1))


def quantize_sign1_rht(
    x: torch.Tensor,
    layer_id: int,
    stream: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate unrotated value residual `x` via value-side RHT (`stream=1`) and pack 1-bit signs + FP16 scale."""
    return pack_sign1_rht(rht_forward(x, layer_id=layer_id, stream=stream))


def dequantize_sign1_rht(
    packed: torch.Tensor,
    scale_fp16: torch.Tensor,
    layer_id: int,
    stream: int = 1,
) -> torch.Tensor:
    """Decode 1-bit RHT sign residual back to unrotated value space via inverse value-side RHT (FP32)."""
    return rht_inverse(unpack_sign1_rht(packed, scale_fp16, dtype=torch.float32), layer_id=layer_id, stream=stream)

