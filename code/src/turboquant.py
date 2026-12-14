"""Strict-byte TurboQuant KV quantizer (Algorithms 1-2, arXiv:2504.19874v1).

Implements:
  - Seeded Haar-orthogonal rotation R (sign-corrected Gaussian QR) and independent
    iid Gaussian QJL projection S, shared once per runner.
  - Exact finite-D sphere-coordinate Lloyd-Max centroids for density
    p(x) proportional to (1 - x^2)^((D - 3) / 2) on [-1, 1], with midpoint
    thresholds derived as scratch.
  - Exact whole-byte bit packing/unpacking for 1-, 2-, and 3-bit codes including
    cross-byte codes and zero-padded tails for arbitrary (including odd) head_dim D.
  - Key codec: b-bit MSE code in R-coordinates + 1-bit QJL sign on original-coordinate
    residual r = k - k_0 with FP32 norms ||k||_2 and gamma = ||r||_2 (total b+1 bits/coord
    before norms and byte-tail padding).
  - Value codec: b-bit MSE code in R-coordinates with FP32 norm ||v||_2.
  - Explicit zero-vector handling (zero norm -> zero decoded vector, zero residual).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

DEFAULT_TURBOQUANT_SEED = 20261210


class TurboQuantCapacityError(RuntimeError):
    """Raised before state mutation when pure TurboQuant would exceed its strict byte capacity."""


@dataclass(frozen=True)
class TurboQuantTables:
    """Runner-owned shared FP32 TurboQuant tables: F = 4 * (2 * D^2 + 2^b) bytes."""

    R: torch.Tensor          # [D, D] FP32 Haar orthogonal matrix
    S: torch.Tensor          # [D, D] FP32 iid N(0, 1) QJL matrix
    centroids: torch.Tensor  # [2^b] FP32 Lloyd-Max centroids
    head_dim: int
    mse_bits: int
    seed: int

    def storage_objects(self) -> list[torch.Tensor]:
        return [self.R, self.S, self.centroids]

    def nbytes(self) -> int:
        return (
            int(self.R.numel()) * int(self.R.element_size())
            + int(self.S.numel()) * int(self.S.element_size())
            + int(self.centroids.numel()) * int(self.centroids.element_size())
        )

    def thresholds(self) -> torch.Tensor:
        """Scratch midpoint thresholds [2^b - 1] derived on the fly from centroids."""
        return 0.5 * (self.centroids[:-1] + self.centroids[1:])

    def to(self, device: torch.device | str) -> "TurboQuantTables":
        dev = torch.device(device)
        if self.R.device == dev and self.S.device == dev and self.centroids.device == dev:
            return self
        return TurboQuantTables(
            R=self.R.to(device=dev, dtype=torch.float32).contiguous().clone(),
            S=self.S.to(device=dev, dtype=torch.float32).contiguous().clone(),
            centroids=self.centroids.to(device=dev, dtype=torch.float32).contiguous().clone(),
            head_dim=self.head_dim,
            mse_bits=self.mse_bits,
            seed=self.seed,
        )


def turboquant_table_bytes(head_dim: int, mse_bits: int) -> int:
    """Exact shared table bytes F = 4 * (2 * D^2 + 2^b)."""
    if mse_bits not in (2, 3):
        raise ValueError(f"turboquant mse_bits must be 2 or 3, got {mse_bits}")
    if head_dim < 2:
        raise ValueError(f"head_dim must be >= 2, got {head_dim}")
    return 4 * (2 * int(head_dim) * int(head_dim) + (1 << int(mse_bits)))


def turboquant_slot_bytes(num_kv_heads: int, head_dim: int, mse_bits: int) -> int:
    """Exact per-token per-layer bytes P = H * (2 * ceil(D*b/8) + ceil(D/8) + 12)."""
    if mse_bits not in (2, 3):
        raise ValueError(f"turboquant mse_bits must be 2 or 3, got {mse_bits}")
    k_mse_bytes = (int(head_dim) * int(mse_bits) + 7) // 8
    v_mse_bytes = k_mse_bytes
    qjl_bytes = (int(head_dim) + 7) // 8
    # Three FP32 per-head norms: ||k||, gamma, ||v|| = 12 bytes
    return int(num_kv_heads) * (k_mse_bytes + v_mse_bytes + qjl_bytes + 12)


def compute_sphere_lloyd_max_centroids(
    head_dim: int,
    mse_bits: int,
    *,
    max_iter: int = 500,
    tol: float = 1e-13,
) -> np.ndarray:
    """Compute exact 2^b Lloyd-Max centroids in FP64 for p(x) ~ (1 - x^2)^((D - 3) / 2) on [-1, 1].

    Uses the exact Beta((D-1)/2, (D-1)/2) CDF and closed-form first moment
    int_a^b x f(x) dx = [-(1 - x^2)^alpha / ((D - 1) * Z)]_a^b.
    """
    if head_dim < 2:
        raise ValueError(f"head_dim must be >= 2, got {head_dim}")
    if mse_bits not in (2, 3):
        raise ValueError(f"mse_bits must be 2 or 3, got {mse_bits}")

    from scipy import special as scipy_special

    K = 1 << int(mse_bits)
    alpha = 0.5 * float(head_dim - 1)
    log_z = float(head_dim - 2) * math.log(2.0) + float(scipy_special.betaln(alpha, alpha))
    log_denom = math.log(float(head_dim - 1)) + log_z

    def _cdf(x: np.ndarray) -> np.ndarray:
        u = np.clip(0.5 * (1.0 + x), 0.0, 1.0)
        return scipy_special.betainc(alpha, alpha, u)

    def _moment_antideriv(x: np.ndarray) -> np.ndarray:
        # g(x) = (1 - x^2)^alpha / ((D - 1) * Z), with g(+-1) = 0
        out = np.zeros_like(x, dtype=np.float64)
        interior = np.abs(x) < 1.0
        xi = x[interior]
        log_term = alpha * np.log1p(-(xi * xi)) - log_denom
        out[interior] = np.exp(log_term)
        return out

    # Quantile initialization ensures symmetric well-populated bins
    probs = (2.0 * np.arange(K, dtype=np.float64) + 1.0) / (2.0 * float(K))
    u_init = scipy_special.betaincinv(alpha, alpha, probs)
    c = 2.0 * u_init - 1.0
    c = 0.5 * (c - c[::-1])

    for _ in range(max_iter):
        edges = np.empty(K + 1, dtype=np.float64)
        edges[0] = -1.0
        edges[1:K] = 0.5 * (c[:-1] + c[1:])
        edges[K] = 1.0

        F_edges = _cdf(edges)
        G_edges = _moment_antideriv(edges)
        mass = F_edges[1:] - F_edges[:-1]
        moment = G_edges[:-1] - G_edges[1:]

        c_new = np.where(mass > 1e-300, moment / np.maximum(mass, 1e-300), 0.5 * (edges[:-1] + edges[1:]))
        c_new = 0.5 * (c_new - c_new[::-1])
        if float(np.max(np.abs(c_new - c))) < tol:
            c = c_new
            break
        c = c_new

    return c


def make_turboquant_tables(
    head_dim: int,
    mse_bits: int = 2,
    seed: int = DEFAULT_TURBOQUANT_SEED,
    device: Optional[torch.device | str] = None,
) -> TurboQuantTables:
    """Create deterministic Haar-orthogonal R, iid Gaussian S, and Lloyd-Max centroids."""
    if head_dim < 2:
        raise ValueError(f"head_dim must be >= 2, got {head_dim}")
    if mse_bits not in (2, 3):
        raise ValueError(f"turboquant mse_bits must be 2 or 3, got {mse_bits}")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # Haar-distributed orthogonal matrix R via Mezzadri sign-corrected QR in FP64
    G = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float64)
    Q, R_tri = torch.linalg.qr(G, mode="reduced")
    diag = torch.diag(R_tri)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    R = (Q * signs.unsqueeze(0)).to(torch.float32).contiguous().clone()

    # Independent iid N(0, 1) QJL projection matrix S
    S = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float64).to(torch.float32).contiguous().clone()

    centroids_np = compute_sphere_lloyd_max_centroids(head_dim, mse_bits)
    centroids = torch.from_numpy(centroids_np.astype(np.float32)).contiguous().clone()

    tables = TurboQuantTables(
        R=R,
        S=S,
        centroids=centroids,
        head_dim=int(head_dim),
        mse_bits=int(mse_bits),
        seed=int(seed),
    )
    if device is not None:
        tables = tables.to(device)
    return tables


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes [..., D] in [0, 2^bits - 1] LSB-first into whole uint8 bytes [..., ceil(D*bits/8)]."""
    if bits not in (1, 2, 3):
        raise ValueError(f"pack_codes supports bits in (1, 2, 3), got {bits}")
    if codes.ndim < 1:
        raise ValueError(f"codes must have at least 1 dimension, got shape {tuple(codes.shape)}")

    D = int(codes.shape[-1])
    lead = codes.shape[:-1]
    total_bits = D * bits
    n_bytes = (total_bits + 7) // 8
    padded_bits = n_bytes * 8

    codes_i = codes.to(torch.int32)
    bit_shifts = torch.arange(bits, device=codes.device, dtype=torch.int32)
    # [..., D, bits] -> [..., total_bits]
    bits_flat = ((codes_i.unsqueeze(-1) >> bit_shifts) & 1).reshape(*lead, total_bits)
    if padded_bits > total_bits:
        pad = torch.zeros((*lead, padded_bits - total_bits), device=codes.device, dtype=torch.int32)
        bits_flat = torch.cat([bits_flat, pad], dim=-1)

    bits_bytes = bits_flat.reshape(*lead, n_bytes, 8)
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=codes.device, dtype=torch.int32)
    packed = (bits_bytes * weights).sum(dim=-1).to(torch.uint8).contiguous()
    return packed


def unpack_codes(packed: torch.Tensor, bits: int, length: int) -> torch.Tensor:
    """Unpack uint8 bytes [..., ceil(length*bits/8)] into int64 codes [..., length] in [0, 2^bits - 1]."""
    if bits not in (1, 2, 3):
        raise ValueError(f"unpack_codes supports bits in (1, 2, 3), got {bits}")
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed must be uint8, got {packed.dtype}")

    total_bits = int(length) * bits
    expected_bytes = (total_bits + 7) // 8
    if int(packed.shape[-1]) != expected_bytes:
        raise ValueError(
            f"packed last dim {packed.shape[-1]} != expected {expected_bytes} for length={length}, bits={bits}"
        )

    lead = packed.shape[:-1]
    byte_shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    bits_full = ((packed.to(torch.int32).unsqueeze(-1) >> byte_shifts) & 1).reshape(*lead, expected_bytes * 8)
    bits_used = bits_full[..., :total_bits].reshape(*lead, int(length), bits)
    code_weights = (1 << torch.arange(bits, device=packed.device, dtype=torch.int32))
    codes = (bits_used * code_weights).sum(dim=-1).to(torch.int64)
    return codes


def encode_keys(
    k: torch.Tensor,
    tables: TurboQuantTables,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode keys [..., D] into (k_codes, k_qjl_signs, k_norm, k_gamma).

    Algorithm 1-2:
      1) Normalize k -> k_unit (explicit zero-vector path when ||k|| == 0).
      2) Rotate into R coordinates: k_rot = k_unit @ R^T, quantize to b-bit Lloyd-Max codes.
      3) Reconstruct base key in original coordinates: k_0 = (centroids[idx] @ R) * ||k||.
      4) Compute residual r = k - k_0, store gamma = ||r||_2, and pack z = sign(S r) at 1 bit/coord.
    """
    if int(k.shape[-1]) != tables.head_dim:
        raise ValueError(f"Expected last dim {tables.head_dim}, got {k.shape[-1]}")

    tbl = tables.to(k.device)
    k_f = k.to(torch.float32)
    k_norm = torch.linalg.vector_norm(k_f, dim=-1)  # [...] FP32
    nonzero = k_norm > 0.0
    k_unit = torch.where(
        nonzero.unsqueeze(-1),
        k_f / k_norm.clamp(min=1e-38).unsqueeze(-1),
        torch.zeros_like(k_f),
    )

    k_rot = torch.matmul(k_unit, tbl.R.transpose(0, 1))
    thresh = tbl.thresholds()
    k_idx = torch.bucketize(k_rot, thresh)
    k_codes = pack_codes(k_idx, tbl.mse_bits)

    # Decode base key k_0 in original coordinates using stored norm (zero when ||k|| == 0)
    k0_unit = torch.matmul(tbl.centroids[k_idx], tbl.R)
    k0 = k0_unit * k_norm.unsqueeze(-1)

    r = k_f - k0
    k_gamma = torch.linalg.vector_norm(r, dim=-1)  # [...] FP32 (0.0 for zero vector)
    sr = torch.matmul(r, tbl.S.transpose(0, 1))
    z_bits = (sr >= 0.0).to(torch.uint8)
    k_qjl_signs = pack_codes(z_bits, 1)

    return (
        k_codes.contiguous(),
        k_qjl_signs.contiguous(),
        k_norm.to(torch.float32).contiguous(),
        k_gamma.to(torch.float32).contiguous(),
    )


def decode_keys(
    k_codes: torch.Tensor,
    k_qjl_signs: torch.Tensor,
    k_norm: torch.Tensor,
    k_gamma: torch.Tensor,
    tables: TurboQuantTables,
) -> torch.Tensor:
    """Reconstruct keys k_hat = k_0 + sqrt(pi/2) * gamma * (S^T z) / D in FP32."""
    tbl = tables.to(k_codes.device)
    D = tbl.head_dim
    k_idx = unpack_codes(k_codes, tbl.mse_bits, D)
    k0 = torch.matmul(tbl.centroids[k_idx], tbl.R) * k_norm.to(torch.float32).unsqueeze(-1)

    z_bits = unpack_codes(k_qjl_signs, 1, D)
    z = z_bits.to(torch.float32) * 2.0 - 1.0  # {-1.0, +1.0}
    qjl_coeff = (math.sqrt(math.pi / 2.0) / float(D)) * k_gamma.to(torch.float32)
    # Row-vector form of S^T z is z @ S
    k_hat = k0 + qjl_coeff.unsqueeze(-1) * torch.matmul(z, tbl.S)
    return k_hat


def encode_values(
    v: torch.Tensor,
    tables: TurboQuantTables,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode values [..., D] via b-bit MSE quantizer in R coordinates + FP32 norm."""
    if int(v.shape[-1]) != tables.head_dim:
        raise ValueError(f"Expected last dim {tables.head_dim}, got {v.shape[-1]}")

    tbl = tables.to(v.device)
    v_f = v.to(torch.float32)
    v_norm = torch.linalg.vector_norm(v_f, dim=-1)
    nonzero = v_norm > 0.0
    v_unit = torch.where(
        nonzero.unsqueeze(-1),
        v_f / v_norm.clamp(min=1e-38).unsqueeze(-1),
        torch.zeros_like(v_f),
    )

    v_rot = torch.matmul(v_unit, tbl.R.transpose(0, 1))
    v_idx = torch.bucketize(v_rot, tbl.thresholds())
    v_codes = pack_codes(v_idx, tbl.mse_bits)
    return v_codes.contiguous(), v_norm.to(torch.float32).contiguous()


def decode_values(
    v_codes: torch.Tensor,
    v_norm: torch.Tensor,
    tables: TurboQuantTables,
) -> torch.Tensor:
    """Reconstruct values v_hat = (centroids[idx] @ R) * ||v|| in FP32."""
    tbl = tables.to(v_codes.device)
    v_idx = unpack_codes(v_codes, tbl.mse_bits, tbl.head_dim)
    return torch.matmul(tbl.centroids[v_idx], tbl.R) * v_norm.to(torch.float32).unsqueeze(-1)


def turboquant_key_logits(
    q: torch.Tensor,          # [H_kv, G, Q, D] FP32
    k_codes: torch.Tensor,    # [H_kv, C, ceil(D*b/8)] uint8
    k_qjl_signs: torch.Tensor,# [H_kv, C, ceil(D/8)] uint8
    k_norm: torch.Tensor,     # [H_kv, C] FP32
    k_gamma: torch.Tensor,    # [H_kv, C] FP32
    tables: TurboQuantTables,
) -> torch.Tensor:
    """Compute exact unscaled inner products <q, k_hat> [H_kv, G, Q, C] using rotated queries.

    Mathematically identical to <q, decode_keys(...)>:
      <q, k_0> + sqrt(pi/2)/D * gamma * <q, S^T z>
      = ||k|| * <q R^T, c_k> + (sqrt(pi/2)/D * gamma) * <q S^T, z>.
    """
    tbl = tables.to(q.device)
    H_kv, G, Q, D = q.shape
    C = int(k_codes.shape[1])

    q_f = q.to(torch.float32)
    q_rot = torch.matmul(q_f, tbl.R.transpose(0, 1)).reshape(H_kv, G * Q, D)
    q_qjl = torch.matmul(q_f, tbl.S.transpose(0, 1)).reshape(H_kv, G * Q, D)

    k_idx = unpack_codes(k_codes, tbl.mse_bits, D)
    c_k = tbl.centroids[k_idx]  # [H_kv, C, D]
    z_bits = unpack_codes(k_qjl_signs, 1, D)
    z = z_bits.to(torch.float32) * 2.0 - 1.0  # [H_kv, C, D]

    base_dots = torch.bmm(q_rot, c_k.transpose(1, 2)).view(H_kv, G, Q, C)
    qjl_dots = torch.bmm(q_qjl, z.transpose(1, 2)).view(H_kv, G, Q, C)

    qjl_scale = (math.sqrt(math.pi / 2.0) / float(D)) * k_gamma.to(torch.float32)
    return base_dots * k_norm.to(torch.float32)[:, None, None, :] + qjl_dots * qjl_scale[:, None, None, :]
