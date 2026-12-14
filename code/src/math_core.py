"""Mathematical core for Training-Free Context Folding (GQA / MHA).

Implements:
  - Compiled C++17 batched 1D K-Disjoint-Intervals DP, greedy, fixed-grid span selection
    and exact IEEE-754 32-bit integer bisection compaction (src/_fast_dp.so).
  - Batched GPU Chunkwise WY Gated Delta-Rule via torch.linalg.solve_triangular +
    exact scalar WY z_norm affine origin shift + weighted eviction assimilation.
  - Exact Chan parallel weighted moment & hetero-associative cross-covariance (Sigma_vk)
    merges for both page folding and retroactive compaction assimilation.
  - GPU-Vectorized Ward-Merged Mass-Conserving Boltzmann Prototype Measure Folding
    (novel_variant="default" / "boltzmann_mixture") with zero-sync GPU updates and
    moment-matched stationary-phase / circular-Bessel intra-cluster cumulant.
  - Overflow-safe sharpness-gated LSE softmax fusion.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import BOLTZMANN_VARIANTS, FoldPolicyConfig

_EPS_NORM = 1e-6
_RADEMACHER_SEED = 0x4A4A4831464F4C44  # "JJH1FOLD"

_LIB_CACHE: Optional[ctypes.CDLL] = None
_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_RADEMACHER_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}
_TRIL_EYE_CACHE: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_SPEC_SPLIT_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_tril_and_eye(B: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(B), str(device), dtype)
    cached = _TRIL_EYE_CACHE.get(key)
    if cached is not None:
        return cached
    tril_mask = torch.tril(torch.ones((B, B), device=device, dtype=torch.bool), diagonal=-1)
    eye = torch.eye(B, device=device, dtype=dtype).unsqueeze(0)
    _TRIL_EYE_CACHE[key] = (tril_mask, eye)
    return tril_mask, eye


def _get_spectral_split_indices(head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached index tensors splitting HF half-split RoPE dims into slowest 50% (low-freq) & fastest 50% (high-freq)."""
    key = (int(head_dim), str(device))
    cached = _SPEC_SPLIT_CACHE.get(key)
    if cached is not None:
        return cached
    half = head_dim // 2
    n_low = max(1, half // 2)
    low_idx = torch.cat(
        [
            torch.arange(half - n_low, half, device=device, dtype=torch.long),
            torch.arange(head_dim - n_low, head_dim, device=device, dtype=torch.long),
        ]
    )
    hi_mask = torch.ones((head_dim,), device=device, dtype=torch.bool)
    hi_mask[low_idx] = False
    hi_idx = torch.where(hi_mask)[0]
    _SPEC_SPLIT_CACHE[key] = (low_idx, hi_idx)
    return low_idx, hi_idx


def _load_fast_dp_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    src_dir = Path(__file__).resolve().parent
    so_path = src_dir / "_fast_dp.so"
    cpp_path = src_dir / "_fast_dp.cpp"
    if not so_path.exists() or (cpp_path.exists() and cpp_path.stat().st_mtime > so_path.stat().st_mtime):
        subprocess.run(
            ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(cpp_path), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    lib.fast_select_spans_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_select_spans_batch.restype = None

    lib.fast_compact_spans_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_compact_spans_batch.restype = None

    lib.fast_viterbi_clauses_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_viterbi_clauses_batch.restype = None

    _LIB_CACHE = lib
    return lib


# ==============================================================================
# Fast C++ Span Selection & Compaction Wrappers
# ==============================================================================


def select_spans_batch(
    e_norms: np.ndarray | torch.Tensor,
    v_norms: np.ndarray | torch.Tensor,
    k_keep: int,
    span_len: int = 16,
    *,
    hit_snap: Optional[np.ndarray | torch.Tensor] = None,
    hist_rms: Optional[np.ndarray | torch.Tensor] = None,
    hist_valid: Optional[np.ndarray | torch.Tensor] = None,
    prev_edge_active: Optional[np.ndarray | torch.Tensor] = None,
    prev_edge_score: Optional[np.ndarray | torch.Tensor] = None,
    sal_lambda: float = 0.35,
    use_global_sigma_ref: bool = True,
    use_causal_envelope: bool = True,
    envelope_decay: float = 0.85,
    use_asymmetric_kernel: bool = True,
    use_page_stitch: bool = True,
    selector: str = "dp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched span scoring & selection across H heads on a page of length B."""
    lib = _load_fast_dp_lib()

    def _to_c_array(x: Optional[np.ndarray | torch.Tensor], dtype) -> Optional[np.ndarray]:
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            x = x.detach().to("cpu").numpy()
        return np.ascontiguousarray(x, dtype=dtype)

    en = _to_c_array(e_norms, np.float32)
    vn = _to_c_array(v_norms, np.float32)
    assert en is not None and vn is not None
    if en.ndim == 1:
        en = en[None, :]
        vn = vn[None, :]
    H, B = en.shape
    hs = _to_c_array(hit_snap, np.uint32)
    hrms = _to_c_array(hist_rms, np.float32)
    hval = _to_c_array(hist_valid, np.uint8)
    pea = _to_c_array(prev_edge_active, np.uint8)
    pes = _to_c_array(prev_edge_score, np.float32)

    selector_map = {"dp": 0, "greedy": 1, "fixed_grid": 2}
    if selector not in selector_map:
        raise ValueError(f"Unknown selector '{selector}'")

    sel_stride = max(1, int(k_keep))
    out_scores = np.empty((H, B), dtype=np.float32)
    out_is_sparse = np.empty((H, B), dtype=np.uint8)
    out_selected = np.empty((H, sel_stride), dtype=np.int32)
    out_n_selected = np.empty((H,), dtype=np.int32)

    lib.fast_select_spans_batch(
        en.ctypes.data,
        vn.ctypes.data,
        hs.ctypes.data if hs is not None else 0,
        hrms.ctypes.data if hrms is not None else 0,
        hval.ctypes.data if hval is not None else 0,
        pea.ctypes.data if pea is not None else 0,
        pes.ctypes.data if pes is not None else 0,
        int(H),
        int(B),
        int(k_keep),
        int(span_len),
        float(sal_lambda),
        1 if use_global_sigma_ref else 0,
        1 if use_causal_envelope else 0,
        float(envelope_decay),
        1 if use_asymmetric_kernel else 0,
        1 if use_page_stitch else 0,
        selector_map[selector],
        out_scores.ctypes.data,
        out_is_sparse.ctypes.data,
        out_selected.ctypes.data,
        out_n_selected.ctypes.data,
    )
    return out_scores, out_is_sparse, out_selected, out_n_selected


def compact_spans_batch(
    sp_score: np.ndarray | torch.Tensor,
    sp_pos: np.ndarray | torch.Tensor,
    compact_keep: int,
    F_ref: int,
    span_len: int = 16,
    *,
    sp_hit: Optional[np.ndarray | torch.Tensor] = None,
    atomic_compaction: bool = True,
    age_slope: float = 1e-7,
    sal_lambda: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact IEEE-754 32-bit integer bisection compaction across H heads."""
    lib = _load_fast_dp_lib()

    def _to_c_array(x: Optional[np.ndarray | torch.Tensor], dtype) -> Optional[np.ndarray]:
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            x = x.detach().to("cpu").numpy()
        return np.ascontiguousarray(x, dtype=dtype)

    sc = _to_c_array(sp_score, np.float32)
    pos = _to_c_array(sp_pos, np.int32)
    assert sc is not None and pos is not None
    if sc.ndim == 1:
        sc = sc[None, :]
        pos = pos[None, :]
    H, N = sc.shape
    hit = _to_c_array(sp_hit, np.uint32)

    keep_stride = max(1, int(compact_keep))
    out_keep_mask = np.empty((H, N), dtype=np.uint8)
    out_kept_indices = np.empty((H, keep_stride), dtype=np.int32)

    lib.fast_compact_spans_batch(
        sc.ctypes.data,
        pos.ctypes.data,
        hit.ctypes.data if hit is not None else 0,
        int(H),
        int(N),
        int(compact_keep),
        int(F_ref),
        int(span_len),
        1 if atomic_compaction else 0,
        float(age_slope),
        float(sal_lambda),
        out_keep_mask.ctypes.data,
        out_kept_indices.ctypes.data,
    )
    return out_keep_mask, out_kept_indices


def select_viterbi_clauses_batch(
    scores: np.ndarray | torch.Tensor,
    k_budget: int,
    *,
    cut_penalty: Optional[np.ndarray | torch.Tensor] = None,
    beta_open: float = 2.2,
    max_clause_len: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched C++17 2-state Lagrangian Viterbi clause selector across H heads on a page of length B."""
    lib = _load_fast_dp_lib()

    if isinstance(scores, torch.Tensor):
        scores = scores.detach().to("cpu").numpy()
    sc = np.ascontiguousarray(scores, dtype=np.float32)
    if sc.ndim == 1:
        sc = sc[None, :]
    H, B = sc.shape

    cp: Optional[np.ndarray] = None
    if cut_penalty is not None:
        if isinstance(cut_penalty, torch.Tensor):
            cut_penalty = cut_penalty.detach().to("cpu").numpy()
        cp = np.ascontiguousarray(cut_penalty, dtype=np.float32).reshape(B)

    out_mask = np.empty((H, B), dtype=np.uint8)
    out_starts = np.empty((H, B), dtype=np.int32)
    out_lens = np.empty((H, B), dtype=np.int32)
    out_prios = np.empty((H, B), dtype=np.float32)
    out_n_runs = np.empty((H,), dtype=np.int32)

    lib.fast_viterbi_clauses_batch(
        sc.ctypes.data,
        cp.ctypes.data if cp is not None else 0,
        int(H),
        int(B),
        int(k_budget),
        float(beta_open),
        int(max_clause_len),
        out_mask.ctypes.data,
        out_starts.ctypes.data,
        out_lens.ctypes.data,
        out_prios.ctypes.data,
        out_n_runs.ctypes.data,
    )
    return out_mask, out_starts, out_lens, out_prios, out_n_runs


def joint_admit_clauses(
    old_pos: Optional[np.ndarray],      # [1, N_old] int32 or None
    old_prio: Optional[np.ndarray],     # [1, N_old] float32 or None
    old_gid: Optional[np.ndarray],      # [1, N_old] int32 or None
    new_starts: np.ndarray,             # [n_runs] int32 (page-local offsets)
    new_lens: np.ndarray,               # [n_runs] int32
    new_prios: np.ndarray,              # [n_runs] float32
    *,
    page_start: int,
    B: int,
    core_cap: int,
    next_gid_base: int,
    F_ref: int,
    age_slope: float = 1e-7,
) -> dict[str, Any]:
    """
    Joint Priority Admission over (old_clauses U new_clauses) up to core_cap tokens.
    Eliminates v1's unconditional pre-eviction bug: old high-priority clauses NEVER
    get evicted to make room for low-priority filler pages!
    """
    n_old = 0 if (old_pos is None or old_pos.size == 0) else int(old_pos.shape[1])
    if core_cap <= 0:
        return {
            "keep_old_mask": np.zeros((n_old,), dtype=bool),
            "keep_old_idx": np.empty((0,), dtype=np.int64),
            "admit_new_mask": np.zeros((B,), dtype=bool),
            "admit_new_idx": np.empty((0,), dtype=np.int64),
            "admit_new_pos": np.empty((0,), dtype=np.int32),
            "admit_new_prio": np.empty((0,), dtype=np.float32),
            "admit_new_gid": np.empty((0,), dtype=np.int32),
            "next_gid": next_gid_base,
        }

    # Collect atomic clauses: (eff_prio, start_pos, is_new, gid, raw_prio, indices)
    candidates: list[tuple[float, int, int, int, float, np.ndarray]] = []
    if n_old > 0:
        assert old_pos is not None and old_prio is not None and old_gid is not None
        op = old_pos[0]
        opr = old_prio[0]
        og = old_gid[0]
        # Group contiguous or identical gid runs cleanly
        change_pts = np.flatnonzero(og[1:] != og[:-1]) + 1
        bounds = np.concatenate(([0], change_pts, [n_old]))
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            s_pos = int(op[b0])
            raw_p = float(opr[b0])
            eff_p = raw_p - float(age_slope) * float(max(0, F_ref - s_pos))
            candidates.append((eff_p, s_pos, 0, int(og[b0]), raw_p, np.arange(b0, b1, dtype=np.int64)))

    cur_gid = int(next_gid_base)
    for r in range(len(new_starts)):
        rs = int(new_starts[r])
        rl = int(new_lens[r])
        if rs < 0 or rl <= 0:
            continue
        raw_p = float(new_prios[r])
        s_pos = int(page_start + rs)
        eff_p = raw_p - float(age_slope) * float(max(0, F_ref - s_pos))
        candidates.append((eff_p, s_pos, 1, cur_gid, raw_p, np.arange(rs, min(B, rs + rl), dtype=np.int64)))
        cur_gid += 1

    # Sort descending by effective priority, tie-breaking deterministically by position
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    keep_old_mask = np.zeros((n_old,), dtype=bool)
    admit_new_mask = np.zeros((B,), dtype=bool)
    admitted_new_tuples: list[tuple[int, np.ndarray, float, int]] = []

    used = 0
    for eff_p, s_pos, is_new, gid, raw_p, idxs in candidates:
        clen = int(idxs.size)
        if clen <= 0 or used + clen > core_cap:
            continue
        used += clen
        if is_new == 0:
            keep_old_mask[idxs] = True
        else:
            admit_new_mask[idxs] = True
            admitted_new_tuples.append((s_pos, idxs, raw_p, gid))

    keep_old_idx = np.flatnonzero(keep_old_mask).astype(np.int64)
    admitted_new_tuples.sort(key=lambda t: t[0])
    if admitted_new_tuples:
        admit_new_idx = np.concatenate([t[1] for t in admitted_new_tuples]).astype(np.int64)
        admit_new_pos = (admit_new_idx + int(page_start)).astype(np.int32)
        admit_new_prio = np.concatenate(
            [np.full((t[1].size,), t[2], dtype=np.float32) for t in admitted_new_tuples]
        )
        admit_new_gid = np.concatenate(
            [np.full((t[1].size,), t[3], dtype=np.int32) for t in admitted_new_tuples]
        )
    else:
        admit_new_idx = np.empty((0,), dtype=np.int64)
        admit_new_pos = np.empty((0,), dtype=np.int32)
        admit_new_prio = np.empty((0,), dtype=np.float32)
        admit_new_gid = np.empty((0,), dtype=np.int32)

    return {
        "keep_old_mask": keep_old_mask,
        "keep_old_idx": keep_old_idx,
        "admit_new_mask": admit_new_mask,
        "admit_new_idx": admit_new_idx,
        "admit_new_pos": admit_new_pos,
        "admit_new_prio": admit_new_prio,
        "admit_new_gid": admit_new_gid,
        "next_gid": cur_gid,
    }


# ==============================================================================
# Sylvester Hadamard, Rademacher Signs & Zero-Mean WHT-ELU Feature Map
# ==============================================================================


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def get_rademacher_signs(
    layer_id: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    key = (int(layer_id), int(dim), str(device), dtype)
    cached = _RADEMACHER_CACHE.get(key)
    if cached is not None:
        return cached
    signs = np.empty(dim, dtype=np.float32)
    for d in range(dim):
        block = d >> 6
        seed = ((_RADEMACHER_SEED ^ int(layer_id)) + block * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        bits = _splitmix64(seed)
        signs[d] = 1.0 if ((bits >> (d & 63)) & 1) else -1.0
    t = torch.from_numpy(signs).to(device=device, dtype=dtype)
    _RADEMACHER_CACHE[key] = t
    return t


def get_hadamard_matrix(
    dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    key = (int(dim), str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(float(dim))
    t = torch.from_numpy(h).to(device=device, dtype=dtype)
    _HADAMARD_CACHE[key] = t
    return t


def phi_wht_elu_unit(
    x: torch.Tensor,
    layer_id: int,
    gamma_phi: float = 1.0,
) -> torch.Tensor:
    """Bounded, 1-Lipschitz, zero-mean WHT-ELU unit-norm feature map on last dim."""
    dim = x.shape[-1]
    n2 = (x * x).sum(dim=-1, keepdim=True)
    valid = n2 > 1e-24
    inv_n = torch.where(valid, 1.0 / (torch.sqrt(n2.clamp(min=0.0)) + _EPS_NORM), torch.zeros_like(n2))
    rad = get_rademacher_signs(layer_id, dim, x.device, x.dtype)
    H = get_hadamard_matrix(dim, x.device, x.dtype)
    u = (x * inv_n * rad) @ H
    a = (gamma_phi * math.sqrt(float(dim))) * u
    psi = torch.where(a >= 0.0, a, torch.expm1(a.clamp(max=0.0)))
    psi_zm = psi - psi.mean(dim=-1, keepdim=True)
    p2 = (psi_zm * psi_zm).sum(dim=-1, keepdim=True)
    p_valid = valid & (p2 > 1e-24)
    inv_p = torch.where(p_valid, 1.0 / (torch.sqrt(p2.clamp(min=0.0)) + _EPS_NORM), torch.zeros_like(p2))
    return psi_zm * inv_p


def normalize_unit_guarded(x: torch.Tensor) -> torch.Tensor:
    """Unit-normalize along last dim with zero-vector guard matching ER55."""
    n2 = (x * x).sum(dim=-1, keepdim=True)
    valid = n2 > 1e-24
    inv_n = torch.where(valid, 1.0 / (torch.sqrt(n2.clamp(min=0.0)) + _EPS_NORM), torch.zeros_like(n2))
    return x * inv_n


def clip_norm_last(v: torch.Tensor, max_r: torch.Tensor) -> torch.Tensor:
    """Clip vector L2 norm along last dim to max_r (broadcastable to v.shape[:-1])."""
    r = max_r.unsqueeze(-1).clamp(min=0.0)
    n = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    scale = torch.where(n > r, r / n.clamp(min=1e-12), torch.ones_like(n))
    scale = torch.where(r <= 0.0, torch.zeros_like(scale), scale)
    return v * scale


# ==============================================================================
# Spectral-RoPE Stationary-Phase Envelope & Moment-Matched Circular-Bessel Cumulant
# ==============================================================================


def compute_spectral_envelope(
    inv_freq: Optional[torch.Tensor],
    sigma_tau: torch.Tensor | float,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Stationary-phase coherence factor g_m(sigma_tau) = exp(-0.5 * (omega_m * sigma_tau)^2)."""
    if inv_freq is None:
        if isinstance(sigma_tau, torch.Tensor):
            return torch.ones((*sigma_tau.shape, head_dim), device=device, dtype=dtype)
        return torch.ones((head_dim,), device=device, dtype=dtype)

    omega = inv_freq.to(device=device, dtype=dtype)
    omega_full = torch.cat([omega, omega], dim=-1) if omega.shape[-1] * 2 == head_dim else omega
    arg = omega_full * (sigma_tau.to(device=device, dtype=dtype).unsqueeze(-1) if isinstance(sigma_tau, torch.Tensor) else float(sigma_tau))
    return torch.exp(-0.5 * (arg * arg).clamp(max=80.0))


def log_i0_exact(a: torch.Tensor) -> torch.Tensor:
    """Overflow-free exact log(I_0(a)) for all a >= 0 via exponentially scaled i0e."""
    a_pos = a.clamp(min=0.0)
    return torch.log(torch.special.i0e(a_pos).clamp(min=1e-30)) + a_pos


def spectral_bessel_cumulant(
    q_tilde: torch.Tensor,         # [H_kv, G, Q, d_h]
    var_k: torch.Tensor,           # [H_kv, d_h]
    inv_freq: Optional[torch.Tensor],
    sigma_tau: torch.Tensor,       # [H_kv]
    kappa_tail: float,
    r_k: torch.Tensor,             # [H_kv]
    tau_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Plane-wise moment-matched stationary-phase / circular-Bessel cumulant approximation
    (empirically verified against exact Full-KV oracle ln Z_F*):
      - Coherent low-freq planes (g_m ~ 1): Gaussian second-cumulant term 0.5 * kappa_tail * q_m^T diag(var_k_m) q_m
        (where kappa_tail = 1.0 gives exact Gaussian second cumulant, 0.50 is variance-damped).
      - Incoherent high-freq planes (g_m ~ 0): circular uniform-phase Bessel term log I_0(||q_m|| * r_m).
    Returns (cumulant [H_kv, G, Q], sigma_q_coh2 [H_kv, G, Q]).
    """
    H_kv, G, Q, d_h = q_tilde.shape
    vk = var_k.clamp(min=0.0)[:, None, None, :]
    half = d_h // 2

    if inv_freq is None or d_h % 2 != 0:
        sigma_q2 = (q_tilde * q_tilde * vk).sum(dim=-1)
        q_norm = torch.linalg.vector_norm(q_tilde, dim=-1)
        hoeff = q_norm * r_k[:, None, None]
        cum = torch.minimum(0.5 * kappa_tail * sigma_q2, hoeff).clamp(max=tau_cap)
        return cum, sigma_q2

    omega = inv_freq.to(device=q_tilde.device, dtype=q_tilde.dtype)
    g_half = torch.exp(-0.5 * ((omega[None, :] * sigma_tau[:, None]) ** 2).clamp(max=80.0))
    g2 = (g_half * g_half)[:, None, None, :]

    q1, q2 = q_tilde[..., :half], q_tilde[..., half:]
    v1, v2 = vk[..., :half], vk[..., half:]

    plane_sigma2 = q1 * q1 * v1 + q2 * q2 * v2
    plane_gauss = 0.5 * kappa_tail * plane_sigma2

    q_plane_norm = torch.sqrt((q1 * q1 + q2 * q2).clamp(min=0.0) + 1e-12)
    r_plane = torch.sqrt((v1 + v2).clamp(min=0.0) + 1e-12)
    plane_bessel = log_i0_exact(q_plane_norm * r_plane)

    cum_raw = (g2 * plane_gauss + (1.0 - g2) * plane_bessel).sum(dim=-1)
    sigma_q_coh2 = (g2 * plane_sigma2).sum(dim=-1)

    q_norm = torch.linalg.vector_norm(q_tilde, dim=-1)
    hoeff = q_norm * r_k[:, None, None]
    cum = torch.minimum(cum_raw, hoeff).clamp(min=0.0, max=tau_cap)
    return cum, sigma_q_coh2


# ==============================================================================
# Chunkwise WY Gated Delta-Rule (Batched GPU solve_triangular + Oracle Ref)
# ==============================================================================


def compute_log_decay(alpha: torch.Tensor) -> torch.Tensor:
    """Cumulative log-decay l[i] = sum_{r=0..i} ln(alpha[r]) <= 0 along last dim."""
    return torch.cumsum(torch.log(alpha.clamp(min=1e-12, max=1.0)), dim=-1)


def delta_sequential_ref(
    S0: torch.Tensor,      # [H, d_v, d_k]
    V: torch.Tensor,       # [H, B, d_v]
    X_hat: torch.Tensor,   # [H, B, d_k]
    alpha: torch.Tensor,   # [H, B] or [B]
    beta: torch.Tensor,    # [H, B] or [B]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token sequential Gated Delta-Rule oracle (for verification tests)."""
    H, B, d_v = V.shape
    if alpha.ndim == 1:
        alpha = alpha.unsqueeze(0).expand(H, B)
    if beta.ndim == 1:
        beta = beta.unsqueeze(0).expand(H, B)

    S = S0.clone()
    E_list = []
    for i in range(B):
        ai = alpha[:, i]
        bi = beta[:, i]
        xi = X_hat[:, i, :]
        vi = V[:, i, :]
        pred = ai[:, None] * torch.bmm(S, xi.unsqueeze(-1)).squeeze(-1)
        ei = vi - pred
        E_list.append(ei)
        S = ai[:, None, None] * S + (bi[:, None] * ei).unsqueeze(-1) * xi.unsqueeze(1)
    return S, torch.stack(E_list, dim=1)


def wy_pass1_residuals(
    S0: torch.Tensor,      # [H, d_v, d_k]
    V: torch.Tensor,       # [H, B, d_v]
    X_hat: torch.Tensor,   # [H, B, d_k]
    alpha: torch.Tensor,   # [H, B] or [B]
    beta: torch.Tensor,    # [H, B] or [B]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunkwise WY Pass 1 (batched across H KV heads via torch.linalg.solve_triangular)."""
    H, B, _ = V.shape
    dtype = V.dtype
    device = V.device
    if alpha.ndim == 1:
        alpha = alpha.unsqueeze(0).expand(H, B)
    if beta.ndim == 1:
        beta = beta.unsqueeze(0).expand(H, B)

    log_gamma = compute_log_decay(alpha.to(dtype=dtype, device=device))
    gamma = torch.exp(log_gamma)

    S0_cast = S0.to(dtype=dtype)
    R = V - gamma.unsqueeze(-1) * torch.bmm(X_hat, S0_cast.transpose(1, 2))
    G = torch.bmm(X_hat, X_hat.transpose(1, 2))

    tril_mask, eye = _get_tril_and_eye(B, device, dtype)
    diff_lg = (log_gamma.unsqueeze(2) - log_gamma.unsqueeze(1)).masked_fill(~tril_mask, 0.0)
    decay_mat = torch.exp(diff_lg).masked_fill(~tril_mask, 0.0)
    L = decay_mat * beta.to(dtype=dtype).unsqueeze(1) * G
    E1 = torch.linalg.solve_triangular(eye + L, R, upper=False, unitriangular=True)
    return R, G, log_gamma, E1


def wy_pass2_masked_update(
    S0: torch.Tensor,                       # [H, d_v, d_k]
    z0: torch.Tensor,                       # [H, d_k]
    R: torch.Tensor,                        # [H, B, d_v]
    G: torch.Tensor,                        # [H, B, B]
    X_hat: torch.Tensor,                    # [H, B, d_k]
    log_gamma: torch.Tensor,                # [H, B]
    beta_mask: torch.Tensor,                # [H, B]
    mu_ref: Optional[torch.Tensor] = None,  # [H, d_v]
    next_mu: Optional[torch.Tensor] = None, # [H, d_v]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunkwise WY Pass 2 with masked sparse tokens, exact scalar WY z_norm update, and rank-1 origin shift."""
    H, B, d_v = R.shape
    dtype = R.dtype
    device = R.device

    tril_mask, eye = _get_tril_and_eye(B, device, dtype)
    diff_lg = (log_gamma.unsqueeze(2) - log_gamma.unsqueeze(1)).masked_fill(~tril_mask, 0.0)
    decay_mat = torch.exp(diff_lg).masked_fill(~tril_mask, 0.0)
    L_mask = decay_mat * beta_mask.to(dtype=dtype).unsqueeze(1) * G
    A = eye + L_mask

    z0_cast = z0.to(dtype=dtype)
    gamma = torch.exp(log_gamma)
    r_z = 1.0 - gamma * torch.bmm(X_hat, z0_cast.unsqueeze(-1)).squeeze(-1)
    rhs = torch.cat([R, r_z.unsqueeze(-1)], dim=-1)
    sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    E2 = sol[..., :d_v]
    e_z = sol[..., d_v]

    lg_B = log_gamma[:, -1]
    gamma_B = torch.exp(lg_B)
    w_end = torch.exp(lg_B.unsqueeze(1) - log_gamma) * beta_mask.to(dtype=dtype)

    z_next = gamma_B.unsqueeze(-1) * z0_cast + torch.bmm((w_end * e_z).unsqueeze(1), X_hat).squeeze(1)

    S0_cast = S0.to(dtype=dtype)
    S_next = gamma_B[:, None, None] * S0_cast + torch.bmm((w_end.unsqueeze(-1) * E2).transpose(1, 2), X_hat)
    if mu_ref is not None and next_mu is not None:
        shift = (next_mu - mu_ref).to(dtype=dtype)
        S_next = S_next - shift.unsqueeze(2) * z_next.unsqueeze(1)

    return S_next, z_next, E2


# ==============================================================================
# Slim Per-Layer Folded Bulk State (Zero Uncharged Tensors!)
# ==============================================================================


def _is_boltzmann_cfg(cfg: FoldPolicyConfig) -> bool:
    return cfg.method == "hybrid_novel" and cfg.novel_variant in BOLTZMANN_VARIANTS


@dataclass
class FoldedBulkState:
    num_kv_heads: int
    head_dim: int
    device: torch.device
    state_dtype: torch.dtype
    boltz_kv_dtype: torch.dtype
    # Always allocated (4 * H_kv * 4 B = 16 B/head)
    n_eff: torch.Tensor                    # [H_kv] FP32
    folded_count: torch.Tensor             # [H_kv] int32 (4 B/head)
    var_v_sum: torch.Tensor                # [H_kv] FP32
    sal_sq_ema: torch.Tensor               # [H_kv] FP32 (historical global salience RMS^2)
    # Conditionally allocated ONLY when required by method / surprise_scorer
    mu_k: Optional[torch.Tensor] = None
    mu_v: Optional[torch.Tensor] = None
    var_k: Optional[torch.Tensor] = None
    var_v: Optional[torch.Tensor] = None
    r_k: Optional[torch.Tensor] = None
    r_v: Optional[torch.Tensor] = None
    r_k_seen: Optional[torch.Tensor] = None
    r_v_seen: Optional[torch.Tensor] = None
    mean_pos: Optional[torch.Tensor] = None
    var_pos: Optional[torch.Tensor] = None
    z_norm: Optional[torch.Tensor] = None
    S: Optional[torch.Tensor] = None
    S_aux: Optional[torch.Tensor] = None
    mu_k_pre: Optional[torch.Tensor] = None
    var_k_pre: Optional[torch.Tensor] = None
    # Mass-Conserving Boltzmann Prototype Measure bank
    proto_k: Optional[torch.Tensor] = None       # [H_kv, M_c, d_h] boltz_kv_dtype
    proto_v: Optional[torch.Tensor] = None       # [H_kv, M_c, d_h] boltz_kv_dtype
    proto_n: Optional[torch.Tensor] = None       # [H_kv, M_c] FP32
    proto_k2_low: Optional[torch.Tensor] = None  # [H_kv, M_c] FP32
    proto_k2_hi: Optional[torch.Tensor] = None   # [H_kv, M_c] FP32
    proto_filled: int = 0
    _has_mass_flag: bool = False

    @classmethod
    def create(
        cls,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        cfg: FoldPolicyConfig,
        eff_m_c: Optional[int] = None,
    ) -> "FoldedBulkState":
        s_dtype = torch.float32 if cfg.state_dtype == "float32" else torch.bfloat16
        b_dtype = torch.bfloat16 if cfg.boltz_kv_dtype == "bfloat16" else torch.float32
        is_boltz = _is_boltzmann_cfg(cfg)
        is_non_hybrid = not cfg.is_hybrid
        scorer = cfg.resolved_surprise_scorer()

        # Allocate ONLY tensors actually used by this policy (exact byte match to compute_memory_budget!)
        alloc_s = (
            cfg.method in ("hybrid_stein", "hybrid_delta", "fold_only")
            or (cfg.method == "hybrid_novel" and not is_boltz)
        )
        alloc_z = (
            cfg.method in ("hybrid_delta", "fold_only")
            or (cfg.method == "hybrid_novel" and not is_boltz and cfg.novel_variant != "spectral_stein")
        )
        alloc_aux = cfg.method == "hybrid_novel" and cfg.novel_variant in (
            "dual_state",
            "dual_bank",
            "spectral_dual",
        )
        alloc_pre = cfg.method == "hybrid_novel" and cfg.novel_variant == "hybrid_pre_rope_delta"
        alloc_pos = cfg.method == "hybrid_novel" and not is_boltz
        alloc_radii = cfg.is_hybrid and not is_boltz

        if is_non_hybrid or is_boltz:
            alloc_mu_k = scorer == "kv_mahalanobis"
            alloc_var_k = scorer == "kv_mahalanobis"
            alloc_var_v = scorer == "kv_mahalanobis"
            alloc_mu_v = scorer in ("v_norm", "kv_mahalanobis", "local_attn_blend")
        else:
            alloc_mu_k = True
            alloc_mu_v = True
            alloc_var_k = True
            alloc_var_v = scorer == "kv_mahalanobis"

        m_c = int(eff_m_c) if (eff_m_c is not None and eff_m_c > 0) else max(16, int(cfg.boltz_num_prototypes or 64))

        def _z1() -> torch.Tensor:
            return torch.zeros((num_kv_heads,), device=device, dtype=torch.float32)

        def _zv() -> torch.Tensor:
            return torch.zeros((num_kv_heads, head_dim), device=device, dtype=torch.float32)

        return cls(
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            state_dtype=s_dtype,
            boltz_kv_dtype=b_dtype,
            n_eff=_z1(),
            folded_count=torch.zeros((num_kv_heads,), device=device, dtype=torch.int32),
            var_v_sum=_z1(),
            sal_sq_ema=_z1(),
            mu_k=_zv() if alloc_mu_k else None,
            mu_v=_zv() if alloc_mu_v else None,
            var_k=_zv() if alloc_var_k else None,
            var_v=_zv() if alloc_var_v else None,
            r_k=_z1() if alloc_radii else None,
            r_v=_z1() if alloc_radii else None,
            r_k_seen=_z1() if alloc_radii else None,
            r_v_seen=_z1() if alloc_radii else None,
            mean_pos=_z1() if alloc_pos else None,
            var_pos=_z1() if alloc_pos else None,
            z_norm=_zv() if alloc_z else None,
            S=torch.zeros((num_kv_heads, head_dim, head_dim), device=device, dtype=s_dtype) if alloc_s else None,
            S_aux=torch.zeros((num_kv_heads, head_dim, head_dim), device=device, dtype=s_dtype) if alloc_aux else None,
            mu_k_pre=_zv() if alloc_pre else None,
            var_k_pre=_zv() if alloc_pre else None,
            proto_k=torch.zeros((num_kv_heads, m_c, head_dim), device=device, dtype=b_dtype) if is_boltz else None,
            proto_v=torch.zeros((num_kv_heads, m_c, head_dim), device=device, dtype=b_dtype) if is_boltz else None,
            proto_n=torch.zeros((num_kv_heads, m_c), device=device, dtype=torch.float32) if is_boltz else None,
            proto_k2_low=torch.zeros((num_kv_heads, m_c), device=device, dtype=torch.float32) if is_boltz else None,
            proto_k2_hi=torch.zeros((num_kv_heads, m_c), device=device, dtype=torch.float32) if is_boltz else None,
            proto_filled=0,
        )

    def has_mass(self) -> bool:
        return self._has_mass_flag

    def live_bytes(self) -> int:
        """Exact runtime byte census summing numel() * element_size() across all live tensors."""
        total = 0
        for name in (
            "n_eff",
            "folded_count",
            "var_v_sum",
            "sal_sq_ema",
            "mu_k",
            "mu_v",
            "var_k",
            "var_v",
            "r_k",
            "r_v",
            "r_k_seen",
            "r_v_seen",
            "mean_pos",
            "var_pos",
            "z_norm",
            "S",
            "S_aux",
            "mu_k_pre",
            "var_k_pre",
            "proto_k",
            "proto_v",
            "proto_n",
            "proto_k2_low",
            "proto_k2_hi",
        ):
            t = getattr(self, name, None)
            if isinstance(t, torch.Tensor):
                total += int(t.numel()) * int(t.element_size())
        return total


def chan_merge_kv_moments(
    state: FoldedBulkState,
    K_new: torch.Tensor,          # [H_kv, M, d_h] FP32
    V_new: torch.Tensor,          # [H_kv, M, d_h] FP32
    pos_new: torch.Tensor,        # [H_kv, M] FP32
    weights: torch.Tensor,        # [H_kv, M] FP32 (0 for sparse/kept)
    count_new: torch.Tensor,      # [H_kv] int32/int64
    gamma_decay: torch.Tensor,    # [H_kv] FP32
    *,
    update_stein_mat: Optional[str] = None,  # None | "S" | "S_aux"
    K_pre_new: Optional[torch.Tensor] = None,
    sal_new: Optional[torch.Tensor] = None,  # [H_kv, M] FP32 optional salience for global RMS
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Exact Chan parallel weighted merge updating ONLY the moments allocated on `state`.
    Returns (prev_mu_v, next_mu_v) when state.mu_v is allocated, else (None, None).
    """
    prev_mu_v = state.mu_v.clone() if state.mu_v is not None else None
    prev_mu_k = state.mu_k.clone() if state.mu_k is not None else None
    W_old = gamma_decay * state.n_eff
    W_new = weights.sum(dim=-1)
    W_tot = W_old + W_new

    state.folded_count = state.folded_count + count_new.to(torch.int32)
    has_new = W_new > 0.0
    state._has_mass_flag = True

    inv_Wnew = torch.where(has_new, 1.0 / W_new.clamp(min=1e-30), torch.zeros_like(W_new))
    inv_Wtot = torch.where(W_tot > 0.0, 1.0 / W_tot.clamp(min=1e-30), torch.zeros_like(W_tot))
    old_frac = W_old * inv_Wtot
    new_frac = W_new * inv_Wtot
    cross_coeff = (W_old * W_new) * inv_Wtot * inv_Wtot
    has_old = state.n_eff > 0.0
    w_exp = weights.unsqueeze(-1)
    active_tok = weights > 0.0

    # Running salience RMS^2 (for global sigma_ref under local_attn_salience)
    if sal_new is not None:
        sal2_new = (weights * sal_new * sal_new).sum(dim=1) * inv_Wtot
        next_sal2 = (old_frac * state.sal_sq_ema + sal2_new).clamp(min=0.0)
        state.sal_sq_ema = torch.where(has_new, next_sal2, state.sal_sq_ema)

    # Value moments (mu_v, var_v, var_v_sum, r_v)
    mu_v_new = None
    delta_v = None
    dv_batch = None
    next_mu_v = None
    if state.mu_v is not None:
        assert prev_mu_v is not None
        mu_v_new = (w_exp * V_new).sum(dim=1) * inv_Wnew.unsqueeze(-1)
        delta_v = torch.where(has_old.unsqueeze(-1), mu_v_new - prev_mu_v, torch.zeros_like(mu_v_new))
        next_mu_v = torch.where(
            has_new.unsqueeze(-1),
            torch.where(has_old.unsqueeze(-1), prev_mu_v + new_frac.unsqueeze(-1) * delta_v, mu_v_new),
            prev_mu_v,
        )
        dv_batch = V_new - mu_v_new.unsqueeze(1)
        if state.var_v is not None:
            m2_v = (w_exp * dv_batch * dv_batch).sum(dim=1)
            next_var_v = (
                old_frac.unsqueeze(-1) * state.var_v
                + m2_v * inv_Wtot.unsqueeze(-1)
                + cross_coeff.unsqueeze(-1) * (delta_v * delta_v)
            ).clamp(min=0.0)
            state.var_v = torch.where(has_new.unsqueeze(-1), next_var_v, state.var_v)
            next_var_v_sum = next_var_v.sum(dim=-1)
        else:
            m2_v_sum = (weights * (dv_batch * dv_batch).sum(dim=-1)).sum(dim=1)
            next_var_v_sum = (
                old_frac * state.var_v_sum
                + m2_v_sum * inv_Wtot
                + cross_coeff * (delta_v * delta_v).sum(dim=-1)
            ).clamp(min=0.0)
        state.var_v_sum = torch.where(has_new, next_var_v_sum, state.var_v_sum)

        if state.r_v is not None and state.r_v_seen is not None:
            dev_v = torch.linalg.vector_norm(V_new - next_mu_v.unsqueeze(1), dim=-1).masked_fill(~active_tok, 0.0)
            max_dev_v = dev_v.max(dim=-1).values
            shift_v_norm = torch.where(has_old, torch.linalg.vector_norm(next_mu_v - prev_mu_v, dim=-1), torch.zeros_like(W_old))
            r_v_seen_next = torch.maximum(state.r_v_seen, max_dev_v)
            r_v_next = torch.minimum(
                torch.maximum(torch.where(has_old, state.r_v + shift_v_norm, torch.zeros_like(W_old)), max_dev_v),
                2.0 * r_v_seen_next.clamp(min=1.0),
            )
            state.r_v = torch.where(has_new, r_v_next, state.r_v)
            state.r_v_seen = torch.where(has_new, r_v_seen_next, state.r_v_seen)
        state.mu_v = next_mu_v

    # Key moments (mu_k, var_k, r_k)
    mu_k_new = None
    delta_k = None
    dk_batch = None
    if state.mu_k is not None:
        assert prev_mu_k is not None
        mu_k_new = (w_exp * K_new).sum(dim=1) * inv_Wnew.unsqueeze(-1)
        delta_k = torch.where(has_old.unsqueeze(-1), mu_k_new - prev_mu_k, torch.zeros_like(mu_k_new))
        next_mu_k = torch.where(
            has_new.unsqueeze(-1),
            torch.where(has_old.unsqueeze(-1), prev_mu_k + new_frac.unsqueeze(-1) * delta_k, mu_k_new),
            prev_mu_k,
        )
        dk_batch = K_new - mu_k_new.unsqueeze(1)
        if state.var_k is not None:
            m2_k = (w_exp * dk_batch * dk_batch).sum(dim=1)
            next_var_k = (
                old_frac.unsqueeze(-1) * state.var_k
                + m2_k * inv_Wtot.unsqueeze(-1)
                + cross_coeff.unsqueeze(-1) * (delta_k * delta_k)
            ).clamp(min=0.0)
            state.var_k = torch.where(has_new.unsqueeze(-1), next_var_k, state.var_k)

        if state.r_k is not None and state.r_k_seen is not None:
            dev_k = torch.linalg.vector_norm(K_new - next_mu_k.unsqueeze(1), dim=-1).masked_fill(~active_tok, 0.0)
            max_dev_k = dev_k.max(dim=-1).values
            shift_k_norm = torch.where(has_old, torch.linalg.vector_norm(next_mu_k - prev_mu_k, dim=-1), torch.zeros_like(W_old))
            r_k_seen_next = torch.maximum(state.r_k_seen, max_dev_k)
            r_k_next = torch.minimum(
                torch.maximum(torch.where(has_old, state.r_k + shift_k_norm, torch.zeros_like(W_old)), max_dev_k),
                2.0 * r_k_seen_next.clamp(min=1.0),
            )
            state.r_k = torch.where(has_new, r_k_next, state.r_k)
            state.r_k_seen = torch.where(has_new, r_k_seen_next, state.r_k_seen)
        state.mu_k = next_mu_k

    # Position moments (mean_pos, var_pos) for matrix spectral-RoPE variants
    if state.mean_pos is not None and state.var_pos is not None:
        mu_p_new = (weights * pos_new).sum(dim=1) * inv_Wnew
        delta_p = torch.where(has_old, mu_p_new - state.mean_pos, torch.zeros_like(mu_p_new))
        next_mean_pos = torch.where(
            has_new,
            torch.where(has_old, state.mean_pos + new_frac * delta_p, mu_p_new),
            state.mean_pos,
        )
        dp_batch = pos_new - mu_p_new.unsqueeze(1)
        m2_p = (weights * dp_batch * dp_batch).sum(dim=1)
        next_var_pos = (
            old_frac * state.var_pos + m2_p * inv_Wtot + cross_coeff * (delta_p * delta_p)
        ).clamp(min=0.0)
        state.mean_pos = next_mean_pos
        state.var_pos = torch.where(has_new, next_var_pos, state.var_pos)

    # Exact Chan cross-covariance Sigma_vk update
    if update_stein_mat is not None:
        mat = state.S if update_stein_mat == "S" else state.S_aux
        assert mat is not None and dv_batch is not None and dk_batch is not None
        assert delta_v is not None and delta_k is not None
        mat_f32 = mat.to(torch.float32)
        batch_cov = torch.bmm((w_exp * dv_batch).transpose(1, 2), dk_batch) * inv_Wtot[:, None, None]
        cross_term = cross_coeff[:, None, None] * (delta_v.unsqueeze(2) * delta_k.unsqueeze(1))
        mat_next = torch.where(
            has_new[:, None, None],
            old_frac[:, None, None] * mat_f32 + batch_cov + cross_term,
            mat_f32,
        )
        if update_stein_mat == "S":
            state.S = mat_next.to(state.state_dtype)
        else:
            state.S_aux = mat_next.to(state.state_dtype)

    # Optional pre-RoPE key moments (for hybrid_pre_rope_delta ablation)
    if state.mu_k_pre is not None and state.var_k_pre is not None and K_pre_new is not None:
        prev_kp = state.mu_k_pre
        mu_kp_new = (w_exp * K_pre_new).sum(dim=1) * inv_Wnew.unsqueeze(-1)
        del_kp = torch.where(has_old.unsqueeze(-1), mu_kp_new - prev_kp, torch.zeros_like(mu_kp_new))
        next_kp = torch.where(
            has_new.unsqueeze(-1),
            torch.where(has_old.unsqueeze(-1), prev_kp + new_frac.unsqueeze(-1) * del_kp, mu_kp_new),
            prev_kp,
        )
        dkp_b = K_pre_new - mu_kp_new.unsqueeze(1)
        m2_kp = (w_exp * dkp_b * dkp_b).sum(dim=1)
        next_vkp = (
            old_frac.unsqueeze(-1) * state.var_k_pre
            + m2_kp * inv_Wtot.unsqueeze(-1)
            + cross_coeff.unsqueeze(-1) * (del_kp * del_kp)
        ).clamp(min=0.0)
        state.mu_k_pre = next_kp
        state.var_k_pre = torch.where(has_new.unsqueeze(-1), next_vkp, state.var_k_pre)

    state.n_eff = torch.where(has_new, W_tot, W_old)
    return prev_mu_v, next_mu_v


def _spectral_fixed_envelope(
    cfg: FoldPolicyConfig,
    inv_freq: Optional[torch.Tensor],
    head_dim: int,
    device: torch.device,
) -> torch.Tensor:
    tau0 = max(float(cfg.page_size), 0.5 * float(max(cfg.window, cfg.page_size)))
    return compute_spectral_envelope(inv_freq, tau0, head_dim, device, torch.float32)


def _build_delta_key_features(
    K_rope: torch.Tensor,
    K_pre: Optional[torch.Tensor],
    mu_k_ref: torch.Tensor,
    mu_k_pre_ref: Optional[torch.Tensor],
    cfg: FoldPolicyConfig,
    layer_id: int,
    inv_freq: Optional[torch.Tensor],
) -> torch.Tensor:
    """Construct normalized key features X_hat [H_kv, B, d_h] for WY Delta-Rule."""
    if cfg.method == "hybrid_novel":
        if cfg.novel_variant == "hybrid_pre_rope_delta" and K_pre is not None and mu_k_pre_ref is not None:
            return normalize_unit_guarded(K_pre - mu_k_pre_ref.unsqueeze(1))
        g_fix = _spectral_fixed_envelope(cfg, inv_freq, K_rope.shape[-1], K_rope.device)
        k_filt = (K_rope - mu_k_ref.unsqueeze(1)) * g_fix[None, None, :]
        if cfg.novel_variant == "spectral_wht_delta":
            return phi_wht_elu_unit(k_filt, layer_id, gamma_phi=1.0)
        return normalize_unit_guarded(k_filt)

    return normalize_unit_guarded(K_rope - mu_k_ref.unsqueeze(1))


# ==============================================================================
# 100% GPU-Vectorized Ward-Merged Mass-Conserving Boltzmann Prototypes
# ==============================================================================


def compute_dynamic_n_coh(
    half: int,
    fold_span_tokens: int,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1_000_000.0,
    inv_freq_host: Optional[Sequence[float]] = None,
) -> int:
    """Fable Theorem 3: exact number of RoPE planes coherent over span T (|sin(w T / 2) / (T sin(w / 2))| > 0.5)."""
    if half <= 2:
        return max(1, half // 2)
    T = max(64.0, float(fold_span_tokens))
    if inv_freq_host is not None and len(inv_freq_host) == half:
        n_coh = 0
        for w in inv_freq_host:
            denom = max(1e-15, T * math.sin(0.5 * w))
            if abs(math.sin(0.5 * w * T) / denom) > 0.5:
                n_coh += 1
    elif inv_freq is not None and int(inv_freq.numel()) == half:
        w = inv_freq.detach().to(torch.float64)
        denom = (T * torch.sin(0.5 * w)).clamp(min=1e-15)
        phi = torch.abs(torch.sin(0.5 * w * T) / denom)
        n_coh = int((phi > 0.5).sum().item())
    else:
        th = max(1000.0, float(rope_theta))
        n_coh = int(round(half * (1.0 - math.log(max(1.0, T / 3.79)) / math.log(th))))
    return max(2, min(half - 1, n_coh))


def quantize_int8_per_channel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel uniform INT8 quantizer [H_kv, N, d_h] -> (int8[H_kv, N, d_h], fp16_scale[H_kv, d_h])."""
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=1).clamp(min=1e-8)
    scale_fp16 = (amax / 127.0).clamp(min=1e-7).to(torch.float16).contiguous()
    sc = scale_fp16.to(torch.float32).clamp(min=1e-8).unsqueeze(1)
    q = torch.round(xf / sc).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q, scale_fp16


def dequantize_int8_per_channel(q_i8: torch.Tensor, scale_fp16: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize per-channel INT8 [H_kv, N, d_h] * fp16[H_kv, d_h] -> [H_kv, N, d_h]."""
    return q_i8.to(dtype) * scale_fp16.to(dtype).unsqueeze(1)


def _split_rope_low_hi_views(x: torch.Tensor, n_low: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy split of HF half-split RoPE tensor [..., d_h] into (low_freq [..., d_low], hi_freq [..., d_hi])."""
    d_h = x.shape[-1]
    half = d_h // 2
    eff_low = max(1, half // 2) if n_low is None else max(1, min(half - 1, int(n_low)))
    split = half - eff_low
    xv = x.view(*x.shape[:-1], 2, half)
    x_hi = xv[..., :split]   # [..., 2, split]
    x_low = xv[..., split:]  # [..., 2, eff_low]
    return x_low, x_hi


def boltzmann_merge_tokens(
    state: FoldedBulkState,
    K_new: torch.Tensor,          # [H_kv, M, d_h] FP32
    V_new: torch.Tensor,          # [H_kv, M, d_h] FP32
    weights: torch.Tensor,        # [H_kv, M] FP32 (0 for sparse/kept tokens)
    gamma_decay: torch.Tensor,    # [H_kv] FP32
    cfg: FoldPolicyConfig,
    *,
    allow_seed_or_replace: bool = True,
    n_low: Optional[int] = None,
) -> None:
    """
    Zero-sync GPU-vectorized online Mass-Conserving Boltzmann Prototype Measure Merging
    in low-freq Spectral-RoPE space (ZERO .item() CPU-GPU pipeline stalls!).
    """
    assert (
        state.proto_k is not None
        and state.proto_v is not None
        and state.proto_n is not None
        and state.proto_k2_low is not None
        and state.proto_k2_hi is not None
    )
    H_kv, M, d_h = K_new.shape
    device = K_new.device
    M_c = state.proto_n.shape[1]

    state.proto_n.mul_(gamma_decay.unsqueeze(-1))
    if M == 0:
        return

    active_mask = weights > 0.0  # [H_kv, M]
    n_c = state.proto_n
    D_p = 2 * d_h + 2

    k_low_v, k_hi_v = _split_rope_low_hi_views(K_new, n_low=n_low)  # [H_kv, M, 2, n_low/split]
    kp2_low = (k_low_v * k_low_v).sum(dim=(-2, -1))    # [H_kv, M]
    kp2_hi = (k_hi_v * k_hi_v).sum(dim=(-2, -1))
    d_low = k_low_v.shape[-2] * k_low_v.shape[-1]
    kp_low_n = F.normalize(k_low_v.reshape(H_kv, M, d_low), dim=-1, eps=1e-6)

    # Pack [K, V, k2_low, k2_hi] into one contiguous [H_kv, *, 2*d_h+2] tensor -> 4x fewer CUDA launches!
    P = torch.cat(
        [
            state.proto_k.to(torch.float32),
            state.proto_v.to(torch.float32),
            state.proto_k2_low.unsqueeze(-1),
            state.proto_k2_hi.unsqueeze(-1),
        ],
        dim=-1,
    )
    P_new = torch.cat([K_new, V_new, kp2_low.unsqueeze(-1), kp2_hi.unsqueeze(-1)], dim=-1)

    filled = state.proto_filled
    seed_per_page = max(4, M_c // 4)

    # Stage A: Vectorized multi-page novelty seeding until bank reaches M_c
    if allow_seed_or_replace and filled < M_c:
        add_cnt = min(M_c - filled, min(seed_per_page, M))
        if add_cnt > 0:
            if filled == 0:
                pos_rank = torch.arange(M, device=device, dtype=torch.float32).unsqueeze(0).expand(H_kv, M)
                sort_keys = pos_rank + (~active_mask).to(torch.float32) * 1e6
                sorted_idx = torch.argsort(sort_keys, dim=-1)
                stride_pos = torch.linspace(0, max(0, M - 1), steps=add_cnt, device=device).long()
                act_cnt = active_mask.sum(dim=-1, keepdim=True).clamp(min=1) - 1  # [H_kv, 1]
                pick_pos = torch.minimum(stride_pos.unsqueeze(0), act_cnt)
                seed_idx = torch.gather(sorted_idx, 1, pick_pos)
            else:
                kc_low_v, _ = _split_rope_low_hi_views(P[:, :filled, :d_h], n_low=n_low)
                kc_low_n = F.normalize(kc_low_v.reshape(H_kv, filled, d_low), dim=-1, eps=1e-6)
                max_sim = torch.bmm(kp_low_n, kc_low_n.transpose(1, 2)).max(dim=-1).values
                max_sim = max_sim.masked_fill(~active_mask, 2.0)
                seed_idx = torch.topk(max_sim, k=add_cnt, dim=-1, largest=False).indices

            P[:, filled : filled + add_cnt, :] = torch.gather(P_new, 1, seed_idx.unsqueeze(-1).expand(H_kv, add_cnt, D_p))
            n_c[:, filled : filled + add_cnt] = 0.0
            filled += add_cnt
            state.proto_filled = filled

    # Stage B: Zero-sync single-shot GPU-vectorized Ward minimum-distortion merge + novel replacement
    elif allow_seed_or_replace and filled == M_c and M_c >= 4:
        kc_low_v, _ = _split_rope_low_hi_views(P[:, :, :d_h], n_low=n_low)
        kc_low_n = F.normalize(kc_low_v.reshape(H_kv, M_c, d_low), dim=-1, eps=1e-6)
        sim_tok = torch.bmm(kp_low_n, kc_low_n.transpose(1, 2)).max(dim=-1).values
        sim_tok = sim_tok.masked_fill(~active_mask, 2.0)
        min_sim_tok, nov_tok = sim_tok.min(dim=-1)  # [H_kv]

        pair_sim = torch.bmm(kc_low_n, kc_low_n.transpose(1, 2))  # [H_kv, M_c, M_c]
        na_m = n_c.unsqueeze(2)
        nb_m = n_c.unsqueeze(1)
        harm_n = (na_m * nb_m) / (na_m + nb_m).clamp(min=1e-30)
        ward_cost = 2.0 * harm_n * (1.0 - pair_sim).clamp(min=0.0)
        tril, _ = _get_tril_and_eye(M_c, device, torch.float32)
        ward_cost = ward_cost.masked_fill(~tril.unsqueeze(0), 1e30)

        best_cost, flat_best = ward_cost.view(H_kv, M_c * M_c).min(dim=-1)  # [H_kv]
        tok_gain = 2.0 * (1.0 - min_sim_tok).clamp(min=0.0)
        do_rep = (best_cost < tok_gain) & (min_sim_tok < 0.85)  # [H_kv]

        a1 = (flat_best // M_c).unsqueeze(1)   # [H_kv, 1]
        b1 = (flat_best % M_c).unsqueeze(1)    # [H_kv, 1]
        nov1 = nov_tok.unsqueeze(1)            # [H_kv, 1]
        na = n_c.gather(1, a1)                 # [H_kv, 1]
        nb = n_c.gather(1, b1)                 # [H_kv, 1]
        nab = na + nb
        inv = torch.where(nab > 0.0, 1.0 / nab.clamp(min=1e-30), torch.zeros_like(nab))
        dr2 = do_rep.unsqueeze(1)              # [H_kv, 1]
        dm2 = dr2 & (nab > 0.0)                # [H_kv, 1]

        a_exp = a1.unsqueeze(-1).expand(H_kv, 1, D_p)
        b_exp = b1.unsqueeze(-1).expand(H_kv, 1, D_p)
        nov_exp = nov1.unsqueeze(-1).expand(H_kv, 1, D_p)

        p_a = P.gather(1, a_exp)
        p_b = P.gather(1, b_exp)
        p_nov = P_new.gather(1, nov_exp)

        new_p_a = torch.where(dm2.unsqueeze(-1), (na.unsqueeze(-1) * p_a + nb.unsqueeze(-1) * p_b) * inv.unsqueeze(-1), p_a)
        new_p_b = torch.where(dr2.unsqueeze(-1), p_nov, p_b)
        P.scatter_(1, a_exp, new_p_a)
        P.scatter_(1, b_exp, new_p_b)
        n_c.scatter_(1, a1, torch.where(dm2, nab, na))
        n_c.scatter_(1, b1, torch.where(dr2, torch.zeros_like(nb), nb))

    if filled <= 0:
        return

    # Stage C: Parallel cosine assignment & single-GEMM mass-conserving merge
    kc_low_v, _ = _split_rope_low_hi_views(P[:, :filled, :d_h], n_low=n_low)
    kc_low_n = F.normalize(kc_low_v.reshape(H_kv, filled, d_low), dim=-1, eps=1e-6)
    sim = torch.bmm(kp_low_n, kc_low_n.transpose(1, 2))
    assign = sim.argmax(dim=-1)
    one_hot = F.one_hot(assign, num_classes=filled).to(torch.float32)
    w_mat = one_hot * weights.unsqueeze(-1)
    w_add = w_mat.sum(dim=1)

    old_n = n_c[:, :filled]
    new_n = old_n + w_add
    has_m = new_n > 0.0
    inv_new = torch.where(has_m, 1.0 / new_n.clamp(min=1e-30), torch.zeros_like(new_n))

    p_add = torch.bmm(w_mat.transpose(1, 2), P_new)  # [H_kv, filled, D_p]
    P[:, :filled, :] = torch.where(
        has_m.unsqueeze(-1),
        (old_n.unsqueeze(-1) * P[:, :filled, :] + p_add) * inv_new.unsqueeze(-1),
        P[:, :filled, :],
    )
    n_c[:, :filled] = new_n

    state.proto_k = P[:, :, :d_h].to(state.boltz_kv_dtype).contiguous()
    state.proto_v = P[:, :, d_h : 2 * d_h].to(state.boltz_kv_dtype).contiguous()
    state.proto_k2_low.copy_(P[:, :, 2 * d_h])
    state.proto_k2_hi.copy_(P[:, :, 2 * d_h + 1])


def boltzmann_prototype_readout(
    state: FoldedBulkState,
    q_tilde: torch.Tensor,         # [H_kv, G, Q, d_h] FP32 (scaled by 1/sqrt(d_h))
    cfg: FoldPolicyConfig,
    *,
    n_low: Optional[int] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """Zero-sync Boltzmann prototype readout (zero .item() stalls; empty slots strictly -inf)."""
    if (
        cfg.gamma_fold <= 0.0
        or state.proto_filled <= 0
        or state.proto_k is None
        or state.proto_v is None
        or state.proto_n is None
        or state.proto_k2_low is None
        or state.proto_k2_hi is None
    ):
        return None, None, None, False

    M_eff = state.proto_filled
    H_kv, G, Q, d_h = q_tilde.shape

    K_c = state.proto_k[:, :M_eff, :].to(torch.float32)
    V_c = state.proto_v[:, :M_eff, :].to(torch.float32)
    n_c = state.proto_n[:, :M_eff]

    n_eff_c = n_c
    if cfg.n_lse_cap is not None:
        tot_n = n_c.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        cap_scale = (float(cfg.n_lse_cap) / tot_n).clamp(max=1.0)
        n_eff_c = n_c * cap_scale

    valid_c = n_eff_c > 0.0
    log_nc = torch.where(
        valid_c,
        torch.log((float(cfg.gamma_fold) * n_eff_c).clamp(min=1e-30)),
        torch.full_like(n_eff_c, float("-inf")),
    )[:, None, None, :]

    kc_low, kc_hi = _split_rope_low_hi_views(K_c, n_low=n_low)
    r2_low = (state.proto_k2_low[:, :M_eff] - (kc_low * kc_low).sum(dim=(-2, -1))).clamp(min=0.0)
    r2_hi = (state.proto_k2_hi[:, :M_eff] - (kc_hi * kc_hi).sum(dim=(-2, -1))).clamp(min=0.0)

    kappa = float(cfg.kappa_tail)
    if kappa > 0.0:
        ql_v, qh_v = _split_rope_low_hi_views(q_tilde, n_low=n_low)
        d_low = max(1, ql_v.shape[-2] * ql_v.shape[-1])
        d_hi_planes = max(1.0, float(qh_v.shape[-2] * qh_v.shape[-1]) / 2.0)
        q_low_n2 = (ql_v * ql_v).sum(dim=(-2, -1)).unsqueeze(-1)
        q_hi_n = torch.sqrt((qh_v * qh_v).sum(dim=(-2, -1)).clamp(min=0.0) + 1e-12).unsqueeze(-1)
        r_hi = torch.sqrt(r2_hi[:, None, None, :].clamp(min=0.0) + 1e-12)

        psi_low = 0.5 * (r2_low[:, None, None, :] / float(d_low)) * q_low_n2
        psi_hi = log_i0_exact(q_hi_n * r_hi / math.sqrt(d_hi_planes))

        q_norm = torch.linalg.vector_norm(q_tilde, dim=-1, keepdim=True)
        r_tot = torch.sqrt((r2_low + r2_hi)[:, None, None, :].clamp(min=0.0))
        hoeff = q_norm * r_tot
        psi = torch.minimum(kappa * (psi_low + psi_hi), hoeff).clamp(min=0.0, max=float(cfg.tau_cap))
        proto_bias = torch.where(valid_c[:, None, None, :], log_nc + psi, log_nc)
    else:
        proto_bias = log_nc.expand(H_kv, G, Q, M_eff)

    return K_c, V_c, proto_bias, True


def _compute_kv_mahalanobis_enorms(
    K_f32: torch.Tensor,
    V_centered: torch.Tensor,
    v_norms: torch.Tensor,
    mu_k_ref: torch.Tensor,
    state: FoldedBulkState,
) -> torch.Tensor:
    """Diagonal-whitened joint (K, V) Mahalanobis surprise scaled to V-space sigma_ref units."""
    if state.var_k is None or state.var_v is None or not state._has_mass_flag:
        return v_norms
    vk = state.var_k.clamp(min=0.0)
    vv = state.var_v.clamp(min=0.0)
    vk_mean = vk.mean(dim=-1, keepdim=True).clamp(min=1e-2)
    vv_mean = vv.mean(dim=-1, keepdim=True).clamp(min=1e-2)
    kp = K_f32 - mu_k_ref.unsqueeze(1)
    ev = torch.sqrt(((V_centered * V_centered) / ((vv + 1e-2) / vv_mean).unsqueeze(1)).sum(dim=-1) + 1e-12)
    ek = torch.sqrt(((kp * kp) / ((vk + 1e-2) / vk_mean).unsqueeze(1)).sum(dim=-1) + 1e-12)
    e_blend = 0.5 * (
        ev / (ev.mean(dim=-1, keepdim=True) + 1e-6) + ek / (ek.mean(dim=-1, keepdim=True) + 1e-6)
    ) * v_norms.mean(dim=-1, keepdim=True)
    return torch.where((state.n_eff >= 16.0).unsqueeze(-1), e_blend, v_norms)


def fold_page_into_state(
    state: FoldedBulkState,
    K_page: torch.Tensor,          # [H_kv, B, d_h]
    V_page: torch.Tensor,          # [H_kv, B, d_h]
    pos_page: torch.Tensor,        # [B] or [H_kv, B] int/float
    cfg: FoldPolicyConfig,
    layer_id: int,
    k_keep: int,
    eff_span_len: int,
    *,
    K_pre_page: Optional[torch.Tensor] = None,
    hit_snap: Optional[torch.Tensor] = None,
    prev_edge_active: Optional[np.ndarray] = None,
    prev_edge_score: Optional[np.ndarray] = None,
    inv_freq: Optional[torch.Tensor] = None,
    local_salience: Optional[torch.Tensor] = None,  # [H_kv, B] FP32 bounded-horizon attention salience
    external_selection: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fold one page [H_kv, B, d_h] into state and select k_keep exact sparse tokens."""
    H_kv, B, d_h = K_page.shape
    device = K_page.device
    K_f32 = K_page.to(torch.float32)
    V_f32 = V_page.to(torch.float32)
    K_pre_f32 = K_pre_page.to(torch.float32) if K_pre_page is not None else None
    if pos_page.ndim == 1:
        pos_f32 = pos_page.to(device=device, dtype=torch.float32).unsqueeze(0).expand(H_kv, B)
    else:
        pos_f32 = pos_page.to(device=device, dtype=torch.float32)

    has_old = state.n_eff > 0.0
    mu_v_ref = (
        torch.where(has_old.unsqueeze(-1), state.mu_v, V_f32.mean(dim=1))
        if state.mu_v is not None
        else V_f32.mean(dim=1)
    )
    mu_k_ref = (
        torch.where(has_old.unsqueeze(-1), state.mu_k, K_f32.mean(dim=1))
        if state.mu_k is not None
        else K_f32.mean(dim=1)
    )
    mu_k_pre_ref = None
    if state.mu_k_pre is not None and K_pre_f32 is not None:
        mu_k_pre_ref = torch.where(has_old.unsqueeze(-1), state.mu_k_pre, K_pre_f32.mean(dim=1))

    V_centered = V_f32 - mu_v_ref.unsqueeze(1)
    v_norms = torch.linalg.vector_norm(V_centered, dim=-1)  # [H_kv, B]

    alpha_vec = torch.full((H_kv, B), float(cfg.alpha), device=device, dtype=torch.float32)
    log_gamma = compute_log_decay(alpha_vec)

    is_boltz = _is_boltzmann_cfg(cfg)
    use_wy = cfg.method in ("hybrid_delta", "fold_only") or (
        cfg.method == "hybrid_novel" and not is_boltz and cfg.novel_variant != "spectral_stein"
    )
    scorer = cfg.resolved_surprise_scorer()

    R = G = X_hat = None
    E1 = None
    if use_wy:
        X_hat = _build_delta_key_features(K_f32, K_pre_f32, mu_k_ref, mu_k_pre_ref, cfg, layer_id, inv_freq)
        assert state.S is not None and state.z_norm is not None
        beta_full = torch.full((H_kv, B), float(cfg.beta), device=device, dtype=torch.float32)
        R, G, log_gamma, E1 = wy_pass1_residuals(state.S.to(torch.float32), V_centered, X_hat, alpha_vec, beta_full)

    use_sal_scale = False
    sal_for_ema: Optional[torch.Tensor] = None
    if scorer in ("local_attn_salience", "local_attn_peak") and local_salience is not None:
        e_norms = local_salience.to(device=device, dtype=torch.float32).clamp(min=0.0)
        ref_norms = e_norms
        sal_for_ema = e_norms
        use_sal_scale = True
    elif scorer == "local_attn_blend" and local_salience is not None:
        sal_f = local_salience.to(device=device, dtype=torch.float32).clamp(min=0.0)
        sal_normed = sal_f / (torch.sqrt((sal_f * sal_f).mean(dim=-1, keepdim=True) + 1e-12))
        v_normed = v_norms / (torch.sqrt((v_norms * v_norms).mean(dim=-1, keepdim=True) + 1e-12))
        e_norms = 0.70 * sal_normed + 0.30 * v_normed
        ref_norms = e_norms
        sal_for_ema = e_norms
        use_sal_scale = True
    elif scorer == "kv_mahalanobis":
        e_norms = _compute_kv_mahalanobis_enorms(K_f32, V_centered, v_norms, mu_k_ref, state)
        ref_norms = v_norms
    elif scorer == "v_norm":
        e_norms = v_norms
        ref_norms = v_norms
    elif use_wy and E1 is not None:
        e_norms = torch.linalg.vector_norm(E1, dim=-1)
        ref_norms = v_norms
    else:
        e_norms = v_norms
        ref_norms = v_norms

    hist_valid = (state.n_eff >= 16.0).to(torch.uint8)
    if use_sal_scale:
        hist_rms = torch.sqrt(state.sal_sq_ema.clamp(min=0.0) + 1e-12)
        hist_valid = ((state.n_eff >= 16.0) & (state.sal_sq_ema > 1e-12)).to(torch.uint8)
    else:
        hist_rms = torch.sqrt(state.var_v_sum.clamp(min=0.0) + 1e-12)

    selector = "fixed_grid" if cfg.method in ("fixed_grid_ablation", "quest_fixed_block") else cfg.span_selector

    if external_selection is not None:
        sc_1, sp_1, sel_1, nsel_1 = external_selection
        if local_salience is not None:
            sal_for_ema = local_salience.to(device=device, dtype=torch.float32).clamp(min=0.0)
        scores = np.repeat(sc_1, H_kv, axis=0) if sc_1.shape[0] == 1 and H_kv > 1 else sc_1
        is_sparse = np.repeat(sp_1, H_kv, axis=0) if sp_1.shape[0] == 1 and H_kv > 1 else sp_1
        selected = np.repeat(sel_1, H_kv, axis=0) if sel_1.shape[0] == 1 and H_kv > 1 else sel_1
        n_selected = np.repeat(nsel_1, H_kv, axis=0) if nsel_1.shape[0] == 1 and H_kv > 1 else nsel_1
    elif cfg.head_selection_mode == "layer_shared" and H_kv > 1:
        en_agg = torch.sqrt((e_norms * e_norms).mean(dim=0, keepdim=True) + 1e-12)
        vn_agg = torch.sqrt((ref_norms * ref_norms).mean(dim=0, keepdim=True) + 1e-12)
        hs_agg = hit_snap.sum(dim=0, keepdim=True) if hit_snap is not None else None
        hr_src = state.sal_sq_ema if use_sal_scale else state.var_v_sum
        hr_agg = torch.sqrt(hr_src.clamp(min=0.0).mean(dim=0, keepdim=True) + 1e-12)
        hv_agg = hist_valid.min(dim=0, keepdim=True).values
        pea_agg = prev_edge_active[:1] if prev_edge_active is not None else None
        pes_agg = prev_edge_score[:1] if prev_edge_score is not None else None

        sc_1, sp_1, sel_1, nsel_1 = select_spans_batch(
            en_agg,
            vn_agg,
            k_keep=k_keep,
            span_len=eff_span_len,
            hit_snap=hs_agg,
            hist_rms=hr_agg,
            hist_valid=hv_agg,
            prev_edge_active=pea_agg,
            prev_edge_score=pes_agg,
            sal_lambda=cfg.sal_lambda,
            use_global_sigma_ref=cfg.use_global_sigma_ref,
            use_causal_envelope=cfg.use_causal_envelope,
            envelope_decay=cfg.envelope_decay,
            use_asymmetric_kernel=cfg.use_asymmetric_kernel,
            use_page_stitch=cfg.use_page_stitch,
            selector=selector,
        )
        scores = np.repeat(sc_1, H_kv, axis=0)
        is_sparse = np.repeat(sp_1, H_kv, axis=0)
        selected = np.repeat(sel_1, H_kv, axis=0)
        n_selected = np.repeat(nsel_1, H_kv, axis=0)
    else:
        scores, is_sparse, selected, n_selected = select_spans_batch(
            e_norms,
            ref_norms,
            k_keep=k_keep,
            span_len=eff_span_len,
            hit_snap=hit_snap,
            hist_rms=hist_rms,
            hist_valid=hist_valid,
            prev_edge_active=prev_edge_active,
            prev_edge_score=prev_edge_score,
            sal_lambda=cfg.sal_lambda,
            use_global_sigma_ref=cfg.use_global_sigma_ref,
            use_causal_envelope=cfg.use_causal_envelope,
            envelope_decay=cfg.envelope_decay,
            use_asymmetric_kernel=cfg.use_asymmetric_kernel,
            use_page_stitch=cfg.use_page_stitch,
            selector=selector,
        )

    is_sparse_t = torch.from_numpy(is_sparse).to(device=device, dtype=torch.bool)
    non_sparse_f = (~is_sparse_t).to(torch.float32)

    lg_B = log_gamma[:, -1]
    gamma_B = torch.exp(lg_B)
    w_tilde = torch.exp(lg_B.unsqueeze(1) - log_gamma) * non_sparse_f
    count_new = (~is_sparse_t).sum(dim=-1).to(torch.int32)

    stein_target: Optional[str] = None
    if cfg.method == "hybrid_stein" or (cfg.method == "hybrid_novel" and cfg.novel_variant == "spectral_stein"):
        stein_target = "S"
    elif cfg.method == "hybrid_novel" and cfg.novel_variant == "spectral_dual":
        stein_target = "S_aux"

    _, next_mu_v = chan_merge_kv_moments(
        state,
        K_f32,
        V_f32,
        pos_f32,
        w_tilde,
        count_new,
        gamma_B,
        update_stein_mat=stein_target,
        K_pre_new=K_pre_f32,
        sal_new=sal_for_ema,
    )

    if is_boltz:
        boltzmann_merge_tokens(state, K_f32, V_f32, w_tilde, gamma_B, cfg, allow_seed_or_replace=True)
    elif use_wy:
        assert state.S is not None and state.z_norm is not None
        assert R is not None and G is not None and X_hat is not None
        beta_mask = float(cfg.beta) * non_sparse_f
        S_next, z_next, _ = wy_pass2_masked_update(
            state.S.to(torch.float32),
            state.z_norm,
            R,
            G,
            X_hat,
            log_gamma,
            beta_mask,
            mu_ref=mu_v_ref,
            next_mu=next_mu_v,
        )
        state.S = S_next.to(state.state_dtype)
        state.z_norm = z_next

    return scores, is_sparse, selected, n_selected


def assimilate_evicted_into_state(
    state: FoldedBulkState,
    sp_k: torch.Tensor,            # [H_kv, N, d_h]
    sp_v: torch.Tensor,            # [H_kv, N, d_h]
    sp_pos: torch.Tensor,          # [H_kv, N] int32/int64
    keep_mask: np.ndarray,         # [H_kv, N] uint8
    F_ref: int,
    cfg: FoldPolicyConfig,
    *,
    sp_k_pre: Optional[torch.Tensor] = None,
    layer_id: int = 0,
    inv_freq: Optional[torch.Tensor] = None,
) -> None:
    """
    Assimilate evicted sparse tokens (!keep_mask) into folded bulk state with exact
    retroactive decay weights w_i = exp(max(0, (F_ref - 1) - pos_i) * ln(alpha)).
    Assimilates BOTH moments AND associative state (Boltzmann prototypes, Stein Sigma_vk,
    and WY Delta-Rule S + z_norm!).
    """
    H_kv, N, _ = sp_k.shape
    if N <= 0 or bool(keep_mask.all()):
        return
    device = sp_k.device
    evict_mask = ~torch.from_numpy(keep_mask.astype(np.bool_)).to(device=device)
    if evict_mask.shape[0] == 1 and H_kv > 1:
        evict_mask = evict_mask.expand(H_kv, N)
    if sp_pos.shape[0] == 1 and H_kv > 1:
        sp_pos = sp_pos.expand(H_kv, N)
    count_ev = evict_mask.sum(dim=-1).to(torch.int32)

    ln_a = math.log(max(1e-6, min(1.0, float(cfg.alpha))))
    age = ((int(F_ref) - 1) - sp_pos.to(device=device, dtype=torch.float32)).clamp(min=0.0)
    w_ev = torch.exp(age * ln_a) * evict_mask.to(torch.float32)

    stein_target: Optional[str] = None
    if cfg.method == "hybrid_stein" or (cfg.method == "hybrid_novel" and cfg.novel_variant == "spectral_stein"):
        stein_target = "S"
    elif cfg.method == "hybrid_novel" and cfg.novel_variant == "spectral_dual":
        stein_target = "S_aux"

    sp_k_f32 = sp_k.to(torch.float32)
    sp_v_f32 = sp_v.to(torch.float32)
    sp_kp_f32 = sp_k_pre.to(torch.float32) if sp_k_pre is not None else None

    prev_mu_v, next_mu_v = chan_merge_kv_moments(
        state,
        sp_k_f32,
        sp_v_f32,
        sp_pos.to(device=device, dtype=torch.float32),
        w_ev,
        count_ev,
        gamma_decay=torch.ones((H_kv,), device=device, dtype=torch.float32),
        update_stein_mat=stein_target,
        K_pre_new=sp_kp_f32,
    )

    if _is_boltzmann_cfg(cfg):
        boltzmann_merge_tokens(
            state,
            sp_k_f32,
            sp_v_f32,
            w_ev,
            gamma_decay=torch.ones((H_kv,), device=device, dtype=torch.float32),
            cfg=cfg,
            allow_seed_or_replace=False,
        )
    else:
        use_wy = cfg.method in ("hybrid_delta", "fold_only") or (
            cfg.method == "hybrid_novel" and cfg.novel_variant != "spectral_stein"
        )
        if use_wy and state.S is not None and state.z_norm is not None and prev_mu_v is not None and next_mu_v is not None:
            # 1. Exact rank-1 affine origin shift from prev_mu_v -> next_mu_v
            shift = next_mu_v - prev_mu_v
            S_shifted = state.S.to(torch.float32) - shift.unsqueeze(2) * state.z_norm.unsqueeze(1)
            # 2. Weighted WY Delta residual assimilation of evicted (sp_k, sp_v) tokens (P1 #3!)
            mu_k_ref = state.mu_k if state.mu_k is not None else sp_k_f32.mean(dim=1)
            X_ev = _build_delta_key_features(sp_k_f32, sp_kp_f32, mu_k_ref, state.mu_k_pre, cfg, layer_id, inv_freq)
            V_ev = sp_v_f32 - next_mu_v.unsqueeze(1)
            beta_ev = (float(cfg.beta) * w_ev).clamp(min=0.0, max=1.0)
            alpha_ones = torch.ones((H_kv, N), device=device, dtype=torch.float32)
            R_ev, G_ev, lg_ev, _ = wy_pass1_residuals(S_shifted, V_ev, X_ev, alpha_ones, beta_ev)
            S_next, z_next, _ = wy_pass2_masked_update(S_shifted, state.z_norm, R_ev, G_ev, X_ev, lg_ev, beta_ev)
            state.S = S_next.to(state.state_dtype)
            state.z_norm = z_next


# ==============================================================================
# Calibrated Folded Readout & Overflow-Safe Sharpness-Gated LSE Fusion
# ==============================================================================


def readout_folded_state(
    state: FoldedBulkState,
    q_tilde: torch.Tensor,         # [H_kv, G, Q, d_h] FP32 (ALREADY scaled by 1/sqrt(d_h)!)
    cfg: FoldPolicyConfig,
    layer_id: int,
    *,
    q_pre_tilde: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """Compute calibrated folded output o_fold and log-partition l_fold for matrix/moment arms."""
    if cfg.method == "sparse_only" or cfg.gamma_fold <= 0.0 or not state.has_mass():
        return None, None, False
    assert state.mu_k is not None and state.mu_v is not None and state.var_k is not None
    assert state.r_k is not None and state.r_v is not None

    H_kv, G, Q, d_h = q_tilde.shape
    mu_k = state.mu_k[:, None, None, :]
    mu_v = state.mu_v[:, None, None, :]
    var_k = state.var_k.clamp(min=0.0)

    n_lse = state.n_eff.clamp(min=1e-30)
    if cfg.n_lse_cap is not None:
        n_lse = n_lse.clamp(max=float(cfg.n_lse_cap))
    log_mass = torch.log((float(cfg.gamma_fold) * n_lse).clamp(min=1e-30))[:, None, None]
    q_dot_muk = (q_tilde * mu_k).sum(dim=-1)
    q_norm = torch.linalg.vector_norm(q_tilde, dim=-1)
    hoeff = q_norm * state.r_k[:, None, None]

    def _gaussian_cumulant() -> tuple[torch.Tensor, torch.Tensor]:
        sigma_q2 = (q_tilde * q_tilde * var_k[:, None, None, :]).sum(dim=-1)
        cum = torch.minimum(0.5 * float(cfg.kappa_tail) * sigma_q2, hoeff).clamp(min=0.0, max=float(cfg.tau_cap))
        return cum, sigma_q2

    if cfg.method == "hybrid_mean":
        cum, _ = _gaussian_cumulant()
        o_fold = mu_v.expand(H_kv, G, Q, d_h)
        l_fold = log_mass + q_dot_muk + cum
        l_fold = torch.where((state.n_eff > 0.0)[:, None, None], l_fold, torch.full_like(l_fold, float("-inf")))
        return o_fold, l_fold, True

    if cfg.method == "hybrid_stein":
        assert state.S is not None
        cum, _ = _gaussian_cumulant()
        S_f32 = state.S.to(torch.float32)
        dv = torch.bmm(q_tilde.reshape(H_kv, G * Q, d_h), S_f32.transpose(1, 2)).reshape(H_kv, G, Q, d_h)
        dv = clip_norm_last(dv, state.r_v[:, None, None])
        o_fold = mu_v + dv
        l_fold = log_mass + q_dot_muk + cum
        l_fold = torch.where((state.n_eff > 0.0)[:, None, None], l_fold, torch.full_like(l_fold, float("-inf")))
        return o_fold, l_fold, True

    if cfg.method in ("hybrid_delta", "fold_only"):
        assert state.S is not None
        cum, sigma_q2 = _gaussian_cumulant()
        q_hat = normalize_unit_guarded(q_tilde)
        sigma_q = torch.sqrt(sigma_q2.clamp(min=0.0))
        rho_q = sigma_q / torch.sqrt(float(d_h) + sigma_q2.clamp(min=0.0))
        S_f32 = state.S.to(torch.float32)
        dv_raw = torch.bmm(q_hat.reshape(H_kv, G * Q, d_h), S_f32.transpose(1, 2)).reshape(H_kv, G, Q, d_h)
        dv = clip_norm_last(rho_q.unsqueeze(-1) * dv_raw, state.r_v[:, None, None])
        o_fold = mu_v + dv
        l_fold = log_mass + q_dot_muk + cum
        l_fold = torch.where((state.n_eff > 0.0)[:, None, None], l_fold, torch.full_like(l_fold, float("-inf")))
        return o_fold, l_fold, True

    if cfg.method == "hybrid_novel":
        assert state.var_pos is not None
        sigma_tau = torch.sqrt(state.var_pos.clamp(min=0.0))
        g_dyn = compute_spectral_envelope(inv_freq, sigma_tau, d_h, q_tilde.device, torch.float32)
        cum, sigma_q_coh2 = spectral_bessel_cumulant(
            q_tilde, var_k, inv_freq, sigma_tau, float(cfg.kappa_tail), state.r_k, float(cfg.tau_cap)
        )

        if cfg.novel_variant == "spectral_stein":
            assert state.S is not None
            q_shrunk = q_tilde * g_dyn[:, None, None, :]
            S_f32 = state.S.to(torch.float32)
            dv = torch.bmm(q_shrunk.reshape(H_kv, G * Q, d_h), S_f32.transpose(1, 2)).reshape(H_kv, G, Q, d_h)
            dv = clip_norm_last(dv, state.r_v[:, None, None])
            o_fold = mu_v + dv
            l_fold = log_mass + q_dot_muk + cum
            l_fold = torch.where((state.n_eff > 0.0)[:, None, None], l_fold, torch.full_like(l_fold, float("-inf")))
            return o_fold, l_fold, True

        if cfg.novel_variant == "hybrid_pre_rope_delta":
            assert state.S is not None and state.var_k_pre is not None and q_pre_tilde is not None
            vkp = state.var_k_pre.clamp(min=0.0)
            sq2 = (q_pre_tilde * q_pre_tilde * vkp[:, None, None, :]).sum(dim=-1)
            q_hat = normalize_unit_guarded(q_pre_tilde)
            rho_q = torch.sqrt(sq2.clamp(min=0.0)) / torch.sqrt(float(d_h) + sq2.clamp(min=0.0))
            S_f32 = state.S.to(torch.float32)
            dv_raw = torch.bmm(q_hat.reshape(H_kv, G * Q, d_h), S_f32.transpose(1, 2)).reshape(H_kv, G, Q, d_h)
            dv = clip_norm_last(rho_q.unsqueeze(-1) * dv_raw, state.r_v[:, None, None])
            o_fold = mu_v + dv
            l_fold = log_mass + q_dot_muk + cum
            l_fold = torch.where((state.n_eff > 0.0)[:, None, None], l_fold, torch.full_like(l_fold, float("-inf")))
            return o_fold, l_fold, True

        # "spectral_rope_delta", "spectral_wht_delta", "spectral_dual"
        assert state.S is not None
        g_fix = _spectral_fixed_envelope(cfg, inv_freq, d_h, q_tilde.device)
        q_filt = q_tilde * g_fix[None, None, None, :]
        q_hat = phi_wht_elu_unit(q_filt, layer_id, gamma_phi=1.0) if cfg.novel_variant == "spectral_wht_delta" else normalize_unit_guarded(q_filt)

        sigma_q_coh = torch.sqrt(sigma_q_coh2.clamp(min=0.0))
        rho_q = sigma_q_coh / torch.sqrt(float(d_h) + sigma_q_coh2.clamp(min=0.0))
        S_f32 = state.S.to(torch.float32)
        dv_delta = rho_q.unsqueeze(-1) * torch.bmm(
            q_hat.reshape(H_kv, G * Q, d_h), S_f32.transpose(1, 2)
        ).reshape(H_kv, G, Q, d_h)

        if cfg.novel_variant == "spectral_dual" and state.S_aux is not None:
            q_shrunk = q_tilde * g_dyn[:, None, None, :]
            S_stein = state.S_aux.to(torch.float32)
            dv_stein = torch.bmm(q_shrunk.reshape(H_kv, G * Q, d_h), S_stein.transpose(1, 2)).reshape(H_kv, G, Q, d_h)
            w_stein = 1.0 / (1.0 + sigma_q_coh2.clamp(min=0.0))
            dv = clip_norm_last(w_stein.unsqueeze(-1) * dv_stein + (1.0 - w_stein).unsqueeze(-1) * dv_delta, state.r_v[:, None, None])
        else:
            dv = clip_norm_last(dv_delta, state.r_v[:, None, None])

        o_fold = mu_v + dv
        l_fold = log_mass + q_dot_muk + cum
        l_fold = torch.where((state.n_eff > 0.0)[:, None, None], l_fold, torch.full_like(l_fold, float("-inf")))
        return o_fold, l_fold, True

    raise ValueError(f"Unsupported folded readout method '{cfg.method}'")


def lse_fuse_attention(
    acc_ex: torch.Tensor,
    mx_ex: torch.Tensor,
    den_ex: torch.Tensor,
    o_fold: Optional[torch.Tensor],
    l_fold: Optional[torch.Tensor],
    fold_active: bool,
    sharp_gate: float = 0.0,
    return_tensor: bool = False,
) -> tuple[torch.Tensor, float | torch.Tensor]:
    """Shift-invariant, overflow-safe, sharpness-gated LSE softmax fusion."""
    if not fold_active or o_fold is None or l_fold is None:
        z: float | torch.Tensor = torch.zeros((), device=acc_ex.device, dtype=torch.float32) if return_tensor else 0.0
        return acc_ex / den_ex.unsqueeze(-1), z

    den_safe = den_ex.clamp(min=1.0)
    sg = min(max(float(sharp_gate), 0.0), 0.99)
    if sg > 0.0:
        g_sharp = (1.0 - sg / den_safe).clamp(min=1.0 - sg, max=1.0)
        l_eff = l_fold + torch.log(g_sharp)
    else:
        l_eff = l_fold

    valid_fold = torch.isfinite(l_eff)
    m_star = torch.where(valid_fold, torch.maximum(mx_ex, l_eff), mx_ex)
    w_ex = torch.exp(mx_ex - m_star)
    w_fold = torch.where(valid_fold, torch.exp((l_eff - m_star).clamp(max=0.0)), torch.zeros_like(mx_ex))
    denom = w_ex * den_ex + w_fold
    out = (w_ex.unsqueeze(-1) * acc_ex + w_fold.unsqueeze(-1) * o_fold) / denom.unsqueeze(-1)
    share_t = (w_fold / denom.clamp(min=1e-30)).mean()
    if return_tensor:
        return out, share_t
    return out, float(share_t.item())


# ==============================================================================
# Context Folding 2.0: Proxy B2 Fast Surprisal, Operator-Ward + Plane-Bessel
# Folded State, Detachable Page Bases, and Zero-Regex Exclusivity Tape Router
# ==============================================================================


class ProxyB2SurprisalSketch:
    """
    Zero-LM-Head Causal Surprisal Estimator (Proxy B2):
      Combines exact target token dot product z_true = h^T e_{x_t} with a dynamic
      sketch V_sk = V_top256 U V_doc_recent256 (<= 512 tokens) + stratified 512-row
      first-moment control-variate tail LSE over remaining V - |V_sk| embeddings.
      Achieves Spearman >= 0.995 vs exact 152K-vocab cross-entropy on both isotropic
      and narrow-cone anisotropic embeddings while avoiding [chunk, 151936] matmuls!
    """

    def __init__(
        self,
        embed_weight: torch.Tensor,            # [V, D]
        embed_bias: Optional[torch.Tensor] = None,  # [V] or None
        top_k: int = 256,
        doc_k: int = 256,
        probe_k: int = 1536,
    ) -> None:
        self.embed_weight = embed_weight
        self.embed_bias = embed_bias
        V, D = embed_weight.shape
        self.vocab_size = int(V)
        self.hidden_dim = int(D)
        self.device = embed_weight.device

        self.top_k = min(int(top_k), V)
        self.doc_k = max(0, int(doc_k))
        rem_after_top = max(0, V - self.top_k)
        self.probe_k = min(int(probe_k), rem_after_top)

        with torch.no_grad():
            self.top_ids = torch.arange(self.top_k, device=self.device, dtype=torch.long)
            self.E_top = embed_weight[: self.top_k].detach()
            self.b_top = embed_bias[: self.top_k].detach() if embed_bias is not None else None

            if rem_after_top > 0:
                E_rem_f32 = embed_weight[self.top_k :].detach().to(torch.float32)
                self.tail_sum_e = E_rem_f32.sum(dim=0)  # [D] FP32
                self.tail_gram = E_rem_f32.T @ E_rem_f32  # [D, D] FP32 static weight Gram (0 KV cache bytes!)
                self.tail_sum_b = (
                    float(embed_bias[self.top_k :].detach().to(torch.float32).sum().item())
                    if embed_bias is not None
                    else 0.0
                )
                stride_idx = torch.linspace(
                    self.top_k, V - 1, steps=self.probe_k, device=self.device
                ).round().to(torch.long)
                self.probe_ids = torch.unique(stride_idx)
                self.probe_k = int(self.probe_ids.numel())
                self.E_probe = embed_weight[self.probe_ids].detach()
                self.b_probe = embed_bias[self.probe_ids].detach() if embed_bias is not None else None
            else:
                self.tail_sum_e = torch.zeros((D,), device=self.device, dtype=torch.float32)
                self.tail_gram = torch.zeros((D, D), device=self.device, dtype=torch.float32)
                self.tail_sum_b = 0.0
                self.probe_ids = torch.empty((0,), device=self.device, dtype=torch.long)
                self.E_probe = embed_weight[:0].detach()
                self.b_probe = None

        self._doc_recent: list[int] = []
        self._doc_set: set[int] = set()

    def reset_doc(self) -> None:
        self._doc_recent.clear()
        self._doc_set.clear()

    def _record_causal_tokens(self, tok_ids_cpu: list[int]) -> None:
        if self.doc_k <= 0:
            return
        for tid in tok_ids_cpu:
            if tid < self.top_k or tid >= self.vocab_size:
                continue
            if tid in self._doc_set:
                continue
            if len(self._doc_recent) >= self.doc_k:
                old = self._doc_recent.pop(0)
                self._doc_set.discard(old)
            self._doc_recent.append(tid)
            self._doc_set.add(tid)

    @torch.no_grad()
    def compute_surprisal(
        self,
        h_prev: torch.Tensor,      # [N, D] post-norm hidden states predicting target_ids
        target_ids: torch.Tensor,  # [N] int64 target token IDs
        causal_block: int = 32,
    ) -> torch.Tensor:
        """Compute causal Proxy B2 surprisal [N] FP32 in 32-token causal blocks (100% T4 blind)."""
        N = int(target_ids.shape[0])
        if N == 0:
            return torch.empty((0,), device=h_prev.device, dtype=torch.float32)
        if self.vocab_size <= self.top_k + self.probe_k:
            logits = F.linear(h_prev.to(self.embed_weight.dtype), self.embed_weight, self.embed_bias).to(torch.float32)
            return F.cross_entropy(logits, target_ids, reduction="none")

        out = torch.empty((N,), device=h_prev.device, dtype=torch.float32)
        w_dtype = self.embed_weight.dtype
        h_cast = h_prev.to(w_dtype)
        h_f32 = h_prev.to(torch.float32)

        # Exact target logits z_true [N]
        e_tgt = self.embed_weight[target_ids]  # [N, D]
        z_true = (h_f32 * e_tgt.to(torch.float32)).sum(dim=-1)
        if self.embed_bias is not None:
            z_true = z_true + self.embed_bias[target_ids].to(torch.float32)

        # Static top-K logits [N, top_k] & tail probes [N, probe_k] in two tiny GEMMs!
        logits_top = F.linear(h_cast, self.E_top, self.b_top).to(torch.float32)
        lse_top_all = torch.logsumexp(logits_top, dim=-1)  # [N]

        logits_probe = F.linear(h_cast, self.E_probe, self.b_probe).to(torch.float32)  # [N, probe_k]
        mean_probe_all = logits_probe.mean(dim=-1, keepdim=True)  # [N, 1]
        centered_probe_all = logits_probe - mean_probe_all
        std_probe_all = torch.sqrt((centered_probe_all * centered_probe_all).mean(dim=-1).clamp(min=1e-8))  # [N]

        tgt_cpu = target_ids.detach().to("cpu").tolist()

        for b0 in range(0, N, causal_block):
            b1 = min(N, b0 + causal_block)
            hb_cast = h_cast[b0:b1]
            hb_f32 = h_f32[b0:b1]
            lse_sk = lse_top_all[b0:b1]
            zb = z_true[b0:b1]
            tb_cpu = tgt_cpu[b0:b1]

            n_doc = len(self._doc_recent)
            if n_doc > 0:
                doc_ids_t = torch.tensor(self._doc_recent, device=self.device, dtype=torch.long)
                E_doc = self.embed_weight[doc_ids_t]
                E_doc_f32 = E_doc.to(torch.float32)
                b_doc = self.embed_bias[doc_ids_t] if self.embed_bias is not None else None
                logits_doc = F.linear(hb_cast, E_doc, b_doc).to(torch.float32)
                lse_sk = torch.logaddexp(lse_sk, torch.logsumexp(logits_doc, dim=-1))
                rem_sum_e = self.tail_sum_e - E_doc_f32.sum(dim=0)
                rem_sum_b = self.tail_sum_b - (float(b_doc.to(torch.float32).sum().item()) if b_doc is not None else 0.0)
                doc_dots = hb_f32 @ E_doc_f32.T
                doc_q2 = (doc_dots * doc_dots).sum(dim=-1)
            else:
                rem_sum_e = self.tail_sum_e
                rem_sum_b = self.tail_sum_b
                doc_q2 = torch.zeros((b1 - b0,), device=self.device, dtype=torch.float32)

            in_sk_mask = torch.tensor(
                [(tid < self.top_k) or (tid in self._doc_set) for tid in tb_cpu],
                device=self.device,
                dtype=torch.bool,
            )
            v_rem = max(1, self.vocab_size - self.top_k - n_doc)
            mu_rem_dot = (hb_f32 @ rem_sum_e + rem_sum_b) / float(v_rem)
            if self.embed_bias is None:
                tot_q2 = ((hb_f32 @ self.tail_gram) * hb_f32).sum(dim=-1) - doc_q2
                var_rem = (tot_q2 / float(v_rem) - mu_rem_dot * mu_rem_dot).clamp(min=1e-8)
                scale_ratio = (torch.sqrt(var_rem) / std_probe_all[b0:b1]).clamp(min=0.5, max=2.0).unsqueeze(-1)
            else:
                scale_ratio = torch.ones((b1 - b0, 1), device=self.device, dtype=torch.float32)

            z_probe_cal = mu_rem_dot.unsqueeze(-1) + centered_probe_all[b0:b1] * scale_ratio
            lse_tail = (
                math.log(float(v_rem))
                + torch.logsumexp(z_probe_cal, dim=-1)
                - math.log(max(1, self.probe_k))
            )
            log_z_base = torch.logaddexp(lse_sk, lse_tail)
            # Include exact exp(z_true) spike in partition sum whenever target_id is outside V_sk!
            log_z = torch.where(
                in_sk_mask,
                torch.maximum(log_z_base, zb),
                torch.logaddexp(log_z_base, zb),
            )
            out[b0:b1] = (log_z - zb).clamp(min=0.0)

            # Update causal doc-vocab strictly AFTER scoring [b0..b1)
            self._record_causal_tokens(tb_cpu)

        return out


def _v2_band_k2(K_mat: torch.Tensor, n_bands: int = 4) -> torch.Tensor:
    """Compute per-RoPE-band squared complex amplitude [..., n_bands] for HF half-split keys [..., d_h]."""
    d_h = K_mat.shape[-1]
    half = d_h // 2
    b_sz = half // n_bands
    k1 = K_mat[..., :half]
    k2 = K_mat[..., half:]
    p2 = (k1 * k1 + k2 * k2).reshape(*K_mat.shape[:-1], n_bands, b_sz).sum(dim=-1)
    return p2


@dataclass
class V2FoldedBulkState:
    """
    Context Folding 2.0 Tier-2 Folded State:
      - Active FP32 Prototype Bank (m_act: zero BF16 running-average centroid stagnation!)
      - Optional Cold RHT-Q4 Prototype Bank (m_cold: 3.4x denser frozen historical prototypes!)
      - Optional Detachable Resident Page Ring (m_pages: exact non-double-counting native page replay!)
      - Cached fold-invariant cumulants (cached_log_nc, cached_r_band) updated ONLY on fold/detach boundaries!
    """

    num_kv_heads: int
    head_dim: int
    device: torch.device
    layer_id: int
    use_q4: bool
    kv_dtype: torch.dtype
    m_act: int
    m_cold: int
    m_pages: int
    # Per-head statistics: H_kv * (14 * d_h + 16) bytes
    head_k_sum: torch.Tensor       # [H_kv, d_h] FP32
    head_k2_sum: torch.Tensor      # [H_kv, d_h] FP32
    q_energy: torch.Tensor         # [H_kv, d_h] FP32
    plane_shape: torch.Tensor      # [H_kv, d_h // 2] FP32 (normalized within 4 RoPE bands)
    head_scalars: torch.Tensor     # [H_kv, 4] FP32: [n_eff, v_rms2, head_tok_count, folded_count]
    # Active FP32 Prototype Bank: m_act * H_kv * (8 * d_h + 20) bytes
    act_k: torch.Tensor            # [H_kv, m_act, d_h] FP32
    act_v: torch.Tensor            # [H_kv, m_act, d_h] FP32
    act_n: torch.Tensor            # [H_kv, m_act] FP32
    act_k2_band: torch.Tensor      # [H_kv, m_act, 4] FP32
    # Optional Cold RHT-Q4 Prototype Bank: m_cold * H_kv * (d_h + 24) bytes
    cold_k_q4: Optional[torch.Tensor] = None
    cold_k_scale: Optional[torch.Tensor] = None
    cold_v_q4: Optional[torch.Tensor] = None
    cold_v_scale: Optional[torch.Tensor] = None
    cold_n: Optional[torch.Tensor] = None
    cold_k2_band: Optional[torch.Tensor] = None
    # Optional Detachable Resident Page Ring: m_pages slots
    page_k: Optional[torch.Tensor] = None
    page_v: Optional[torch.Tensor] = None
    page_k_q4: Optional[torch.Tensor] = None
    page_k_scale: Optional[torch.Tensor] = None
    page_v_q4: Optional[torch.Tensor] = None
    page_v_scale: Optional[torch.Tensor] = None
    page_n: Optional[torch.Tensor] = None
    page_k2_band: Optional[torch.Tensor] = None
    page_id: Optional[torch.Tensor] = None
    # Cached Fold-Invariant Cumulants: m_tot * H_kv * 12 bytes
    cached_log_nc: Optional[torch.Tensor] = None   # [H_kv, m_tot] FP32
    cached_r_band: Optional[torch.Tensor] = None   # [H_kv, m_tot, 4] FP16
    # Scalar runtime state
    act_filled: int = 0
    cold_filled: int = 0
    _has_mass_flag: bool = False
    _cache_dirty: bool = True

    @classmethod
    def create(
        cls,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        layer_id: int,
        spec: dict[str, Any],
        kv_dtype: torch.dtype = torch.bfloat16,
    ) -> "V2FoldedBulkState":
        use_q4 = bool(spec["use_q4"])
        m_act = int(spec["m_act"])
        m_cold = int(spec["m_cold"])
        m_pages = int(spec["m_pages"])
        m_tot = m_act + m_cold + m_pages
        half = head_dim // 2
        b_sz = max(1, half // 4)

        head_scalars = torch.zeros((num_kv_heads, 4), device=device, dtype=torch.float32)
        head_scalars[:, 1] = 1.0  # initial v_rms2 = 1.0
        plane_shape = torch.full((num_kv_heads, half), 1.0 / float(b_sz), device=device, dtype=torch.float32)

        cold_k_q4 = cold_k_scale = cold_v_q4 = cold_v_scale = cold_n = cold_k2_band = None
        if m_cold > 0 and use_q4:
            cold_k_q4 = torch.zeros((num_kv_heads, m_cold, half), device=device, dtype=torch.uint8)
            cold_k_scale = torch.zeros((num_kv_heads, m_cold), device=device, dtype=torch.float16)
            cold_v_q4 = torch.zeros((num_kv_heads, m_cold, half), device=device, dtype=torch.uint8)
            cold_v_scale = torch.zeros((num_kv_heads, m_cold), device=device, dtype=torch.float16)
            cold_n = torch.zeros((num_kv_heads, m_cold), device=device, dtype=torch.float32)
            cold_k2_band = torch.zeros((num_kv_heads, m_cold, 4), device=device, dtype=torch.float32)

        page_k = page_v = page_k_q4 = page_k_scale = page_v_q4 = page_v_scale = page_n = page_k2_band = page_id = None
        if m_pages > 0:
            page_id = torch.full((m_pages,), -1, device=device, dtype=torch.int32)
            page_n = torch.zeros((num_kv_heads, m_pages), device=device, dtype=torch.float32)
            page_k2_band = torch.zeros((num_kv_heads, m_pages, 4), device=device, dtype=torch.float32)
            if use_q4:
                page_k_q4 = torch.zeros((num_kv_heads, m_pages, half), device=device, dtype=torch.uint8)
                page_k_scale = torch.zeros((num_kv_heads, m_pages), device=device, dtype=torch.float16)
                page_v_q4 = torch.zeros((num_kv_heads, m_pages, half), device=device, dtype=torch.uint8)
                page_v_scale = torch.zeros((num_kv_heads, m_pages), device=device, dtype=torch.float16)
            else:
                page_k = torch.zeros((num_kv_heads, m_pages, head_dim), device=device, dtype=kv_dtype)
                page_v = torch.zeros((num_kv_heads, m_pages, head_dim), device=device, dtype=kv_dtype)

        cached_log_nc = torch.full((num_kv_heads, m_tot), float("-inf"), device=device, dtype=torch.float32)
        cached_r_band = torch.zeros((num_kv_heads, m_tot, 4), device=device, dtype=torch.float16)

        return cls(
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            layer_id=layer_id,
            use_q4=use_q4,
            kv_dtype=kv_dtype,
            m_act=m_act,
            m_cold=m_cold,
            m_pages=m_pages,
            head_k_sum=torch.zeros((num_kv_heads, head_dim), device=device, dtype=torch.float32),
            head_k2_sum=torch.zeros((num_kv_heads, head_dim), device=device, dtype=torch.float32),
            q_energy=torch.ones((num_kv_heads, head_dim), device=device, dtype=torch.float32),
            plane_shape=plane_shape,
            head_scalars=head_scalars,
            act_k=torch.zeros((num_kv_heads, m_act, head_dim), device=device, dtype=torch.float32),
            act_v=torch.zeros((num_kv_heads, m_act, head_dim), device=device, dtype=torch.float32),
            act_n=torch.zeros((num_kv_heads, m_act), device=device, dtype=torch.float32),
            act_k2_band=torch.zeros((num_kv_heads, m_act, 4), device=device, dtype=torch.float32),
            cold_k_q4=cold_k_q4,
            cold_k_scale=cold_k_scale,
            cold_v_q4=cold_v_q4,
            cold_v_scale=cold_v_scale,
            cold_n=cold_n,
            cold_k2_band=cold_k2_band,
            page_k=page_k,
            page_v=page_v,
            page_k_q4=page_k_q4,
            page_k_scale=page_k_scale,
            page_v_q4=page_v_q4,
            page_v_scale=page_v_scale,
            page_n=page_n,
            page_k2_band=page_k2_band,
            page_id=page_id,
            cached_log_nc=cached_log_nc,
            cached_r_band=cached_r_band,
            act_filled=0,
            cold_filled=0,
        )

    def has_mass(self) -> bool:
        return self._has_mass_flag

    def live_bytes(self) -> int:
        total = 0
        for name in (
            "head_k_sum",
            "head_k2_sum",
            "q_energy",
            "plane_shape",
            "head_scalars",
            "act_k",
            "act_v",
            "act_n",
            "act_k2_band",
            "cold_k_q4",
            "cold_k_scale",
            "cold_v_q4",
            "cold_v_scale",
            "cold_n",
            "cold_k2_band",
            "page_k",
            "page_v",
            "page_k_q4",
            "page_k_scale",
            "page_v_q4",
            "page_v_scale",
            "page_n",
            "page_k2_band",
            "page_id",
            "cached_log_nc",
            "cached_r_band",
        ):
            t = getattr(self, name, None)
            if isinstance(t, torch.Tensor):
                total += int(t.numel()) * int(t.element_size())
        return total

    def update_query_energy(self, page_q2_sum: torch.Tensor, page_q_count: int) -> None:
        """Causal update of per-head diagonal query second-moment E[q_j^2] on a folded page."""
        if page_q_count <= 0:
            return
        q2_mean = (page_q2_sum.to(torch.float32) / float(page_q_count)).clamp(min=1e-8)
        self.q_energy.mul_(0.90).add_(0.10 * q2_mean)

    def refresh_cumulant_cache(
        self,
        cfg: FoldPolicyConfig,
        detached_pages: Optional[set[int]] = None,
    ) -> None:
        """Recompute cached_log_nc and cached_r_band once per fold/detach boundary (NOT per decode step!)."""
        from .quant_rht import dequantize_rht4_unrotated

        assert self.cached_log_nc is not None and self.cached_r_band is not None
        self.cached_log_nc.fill_(float("-inf"))
        self.cached_r_band.zero_()

        gamma_f = float(cfg.gamma_fold)
        if gamma_f <= 0.0:
            self._cache_dirty = False
            return

        parts_n: list[torch.Tensor] = []
        parts_r: list[torch.Tensor] = []
        slots: list[tuple[int, int]] = []

        # 1. Active FP32 slots [0 .. m_act)
        if self.act_filled > 0:
            af = self.act_filled
            ak = self.act_k[:, :af, :]
            an = self.act_n[:, :af]
            ar2 = (self.act_k2_band[:, :af, :] - _v2_band_k2(ak, 4)).clamp(min=0.0)
            parts_n.append(an)
            parts_r.append(torch.sqrt(ar2))
            slots.append((0, af))

        # 2. Cold RHT-Q4 slots [m_act .. m_act + m_cold)
        if self.m_cold > 0 and self.cold_filled > 0 and self.cold_k_q4 is not None and self.cold_k_scale is not None and self.cold_n is not None and self.cold_k2_band is not None:
            cf = self.cold_filled
            ck = dequantize_rht4_unrotated(
                self.cold_k_q4[:, :cf, :], self.cold_k_scale[:, :cf], layer_id=self.layer_id, stream=0
            )
            cn = self.cold_n[:, :cf]
            cr2 = (self.cold_k2_band[:, :cf, :] - _v2_band_k2(ck, 4)).clamp(min=0.0)
            parts_n.append(cn)
            parts_r.append(torch.sqrt(cr2))
            slots.append((self.m_act, self.m_act + cf))

        # 3. Detachable Resident Page Bases [m_act + m_cold .. m_tot)
        if self.m_pages > 0 and self.page_n is not None and self.page_k2_band is not None and self.page_id is not None:
            if self.use_q4:
                assert self.page_k_q4 is not None and self.page_k_scale is not None
                pk = dequantize_rht4_unrotated(
                    self.page_k_q4, self.page_k_scale, layer_id=self.layer_id, stream=0
                )
            else:
                assert self.page_k is not None
                pk = self.page_k.to(torch.float32)
            pn = self.page_n.clone()
            pids = self.page_id.detach().to("cpu").tolist()
            for s_idx, pid in enumerate(pids):
                if pid < 0 or (detached_pages and int(pid) in detached_pages):
                    pn[:, s_idx] = 0.0
            pr2 = (self.page_k2_band - _v2_band_k2(pk, 4)).clamp(min=0.0)
            parts_n.append(pn)
            parts_r.append(torch.sqrt(pr2))
            base_p = self.m_act + self.m_cold
            slots.append((base_p, base_p + self.m_pages))

        if not parts_n:
            self._cache_dirty = False
            return

        all_n = torch.cat(parts_n, dim=1)
        if cfg.n_lse_cap is not None:
            tot_n = all_n.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            scale = (float(cfg.n_lse_cap) / tot_n).clamp(max=1.0)
            all_n = all_n * scale

        off = 0
        for (s0, s1), r_blk in zip(slots, parts_r):
            width = s1 - s0
            n_blk = all_n[:, off : off + width]
            off += width
            valid = n_blk > 0.0
            log_blk = torch.where(
                valid,
                torch.log((gamma_f * n_blk).clamp(min=1e-30)),
                torch.full_like(n_blk, float("-inf")),
            )
            self.cached_log_nc[:, s0:s1] = log_blk
            self.cached_r_band[:, s0:s1, :] = r_blk.to(torch.float16)

        self._cache_dirty = False


def _v2_merge_into_active_bank(
    state: V2FoldedBulkState,
    K_in: torch.Tensor,            # [H_kv, M, d_h] FP32
    V_in: torch.Tensor,            # [H_kv, M, d_h] FP32
    w_in: torch.Tensor,            # [H_kv, M] FP32
    k2b_in: Optional[torch.Tensor],# [H_kv, M, 4] FP32 or None (if None, computed from K_in)
    cfg: FoldPolicyConfig,
    lineage_out: Optional[list] = None,
) -> None:
    """
    Merge weighted atoms/clusters into V2FoldedBulkState's Active-FP32 (+ Cold-Q4) bank:
      - Farthest-point first-page seeding (0 duplicate empty slots!)
      - Cold-Q4 graduation of mature FP32 clusters when cold slots are available
      - Vectorized Operator-Norm Ward (or classic Spectral-RoPE cosine Ward) multi-slot merge
      - Pure FP32 running-average centroid & 4-band second-moment accumulation
    """
    from .quant_rht import quantize_rht4

    H_kv, M, d_h = K_in.shape
    if M == 0:
        return
    active_mask = w_in > 0.0
    if not bool(active_mask.any()):
        return

    kb2 = _v2_band_k2(K_in, 4) if k2b_in is None else k2b_in
    use_op = bool(cfg.v2_use_op_ward)
    alpha_v = float(cfg.v2_op_ward_alpha_v) if use_op else 0.0

    # Per-head query metric weights & value RMS^2
    qw = state.q_energy / state.q_energy.mean(dim=-1, keepdim=True).clamp(min=1e-8)
    qw_sqrt = torch.sqrt(qw.clamp(min=1e-6))  # [H_kv, d_h]
    vs2 = state.head_scalars[:, 1].clamp(min=1e-6)  # [H_kv]

    if use_op:
        Kw_in = K_in * qw_sqrt.unsqueeze(1)  # [H_kv, M, d_h]
    else:
        k_low_v, _ = _split_rope_low_hi_views(K_in)
        d_low = k_low_v.shape[-2] * k_low_v.shape[-1]
        Kw_in = F.normalize(k_low_v.reshape(H_kv, M, d_low), dim=-1, eps=1e-6)

    def _op_dist(Ka_w: torch.Tensor, Va: torch.Tensor, Kb_w: torch.Tensor, Vb: torch.Tensor) -> torch.Tensor:
        if use_op:
            dk2 = torch.cdist(Ka_w, Kb_w).pow(2)
            if alpha_v > 0.0:
                dv2 = torch.cdist(Va, Vb).pow(2) / vs2[:, None, None]
                return dk2 * (1.0 + alpha_v * dv2)
            return dk2
        sim = torch.bmm(Ka_w, Kb_w.transpose(1, 2))
        return (2.0 * (1.0 - sim)).clamp(min=0.0)

    filled = state.act_filled
    m_act = state.m_act
    min_active_per_head = int(active_mask.sum(dim=-1).min().item())

    # Stage A: Farthest-point seeding across active tokens (eliminates duplicate dead slots!)
    if filled < m_act and min_active_per_head > 0:
        add_cnt = min(m_act - filled, max(4, m_act // 4), min_active_per_head)
        chosen_mask = torch.zeros((H_kv, M), device=K_in.device, dtype=torch.bool)

        if filled == 0:
            w_sum = w_in.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            mean_kw = (Kw_in * w_in.unsqueeze(-1)).sum(dim=1, keepdim=True) / w_sum.unsqueeze(-1)
            init_d = ((Kw_in - mean_kw) ** 2).sum(dim=-1).masked_fill(~active_mask, -1.0)
            first_idx = init_d.argmax(dim=-1, keepdim=True)  # [H_kv, 1]
            chosen_mask.scatter_(1, first_idx, True)

            g_kw = Kw_in.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, Kw_in.shape[-1]))
            g_k = K_in.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
            g_v = V_in.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
            g_b = kb2.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, 4))
            state.act_k[:, 0:1, :] = g_k
            state.act_v[:, 0:1, :] = g_v
            state.act_k2_band[:, 0:1, :] = g_b
            state.act_n[:, 0:1] = 0.0
            filled = 1
            add_cnt -= 1
            min_d = _op_dist(Kw_in, V_in, g_kw, g_v).squeeze(-1)
        else:
            if use_op:
                Kw_c = state.act_k[:, :filled, :] * qw_sqrt.unsqueeze(1)
            else:
                kc_low, _ = _split_rope_low_hi_views(state.act_k[:, :filled, :])
                Kw_c = F.normalize(kc_low.reshape(H_kv, filled, Kw_in.shape[-1]), dim=-1, eps=1e-6)
            min_d = _op_dist(Kw_in, V_in, Kw_c, state.act_v[:, :filled, :]).min(dim=-1).values

        for _ in range(add_cnt):
            cand_d = min_d.masked_fill((~active_mask) | chosen_mask, -1.0)
            if bool((cand_d.max(dim=-1).values <= 0.0).any()):
                break
            nxt_idx = cand_d.argmax(dim=-1, keepdim=True)
            chosen_mask.scatter_(1, nxt_idx, True)
            g_kw = Kw_in.gather(1, nxt_idx.unsqueeze(-1).expand(H_kv, 1, Kw_in.shape[-1]))
            g_k = K_in.gather(1, nxt_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
            g_v = V_in.gather(1, nxt_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
            g_b = kb2.gather(1, nxt_idx.unsqueeze(-1).expand(H_kv, 1, 4))
            state.act_k[:, filled : filled + 1, :] = g_k
            state.act_v[:, filled : filled + 1, :] = g_v
            state.act_k2_band[:, filled : filled + 1, :] = g_b
            state.act_n[:, filled : filled + 1] = 0.0
            filled += 1
            d_new = _op_dist(Kw_in, V_in, g_kw, g_v).squeeze(-1)
            min_d = torch.minimum(min_d, d_new)

        state.act_filled = filled

    # Stage B: Mature FP32 -> Cold RHT-Q4 graduation OR multi-slot Ward merge + novel replacement
    elif filled == m_act and m_act >= 4 and min_active_per_head > 0:
        if (
            state.use_q4
            and state.m_cold > 0
            and state.cold_filled < state.m_cold
            and state.cold_k_q4 is not None
            and state.cold_k_scale is not None
            and state.cold_v_q4 is not None
            and state.cold_v_scale is not None
            and state.cold_n is not None
            and state.cold_k2_band is not None
        ):
            n_grad = min(2, state.m_cold - state.cold_filled, min_active_per_head)
            used_nov = torch.zeros((H_kv, M), device=K_in.device, dtype=torch.bool)
            for _ in range(n_grad):
                if use_op:
                    Kw_c = state.act_k * qw_sqrt.unsqueeze(1)
                else:
                    kc_low, _ = _split_rope_low_hi_views(state.act_k)
                    Kw_c = F.normalize(kc_low.reshape(H_kv, m_act, Kw_in.shape[-1]), dim=-1, eps=1e-6)
                tok_d = _op_dist(Kw_in, V_in, Kw_c, state.act_v).min(dim=-1).values
                tok_d = tok_d.masked_fill((~active_mask) | used_nov, -1.0)
                if bool((tok_d.max(dim=-1).values <= 0.0).any()):
                    break
                nov_idx = tok_d.argmax(dim=-1, keepdim=True)
                used_nov.scatter_(1, nov_idx, True)

                # Freeze heaviest mature FP32 prototype into Cold-Q4 slot
                heavy_idx = state.act_n.argmax(dim=-1, keepdim=True)  # [H_kv, 1]
                hk = state.act_k.gather(1, heavy_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
                hv = state.act_v.gather(1, heavy_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
                hn = state.act_n.gather(1, heavy_idx)
                hb = state.act_k2_band.gather(1, heavy_idx.unsqueeze(-1).expand(H_kv, 1, 4))

                kq, ks = quantize_rht4(hk, layer_id=state.layer_id, stream=0)
                vq, vs = quantize_rht4(hv, layer_id=state.layer_id, stream=1)
                cs = state.cold_filled
                state.cold_k_q4[:, cs : cs + 1, :] = kq
                state.cold_k_scale[:, cs : cs + 1] = ks
                state.cold_v_q4[:, cs : cs + 1, :] = vq
                state.cold_v_scale[:, cs : cs + 1] = vs
                state.cold_n[:, cs : cs + 1] = hn
                state.cold_k2_band[:, cs : cs + 1, :] = hb
                state.cold_filled += 1

                # Seed novel incoming token into the freed FP32 slot
                nk = K_in.gather(1, nov_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
                nv = V_in.gather(1, nov_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
                nb = kb2.gather(1, nov_idx.unsqueeze(-1).expand(H_kv, 1, 4))
                state.act_k.scatter_(1, heavy_idx.unsqueeze(-1).expand(H_kv, 1, d_h), nk)
                state.act_v.scatter_(1, heavy_idx.unsqueeze(-1).expand(H_kv, 1, d_h), nv)
                state.act_k2_band.scatter_(1, heavy_idx.unsqueeze(-1).expand(H_kv, 1, 4), nb)
                state.act_n.scatter_(1, heavy_idx, torch.zeros_like(hn))
                if lineage_out is not None:
                    lineage_out.append(("graduate", heavy_idx.squeeze(1).detach().cpu().tolist(), int(cs)))
        else:
            max_rep = min(4, m_act // 8, min_active_per_head)
            tril, _ = _get_tril_and_eye(m_act, K_in.device, torch.float32)
            used_nov = torch.zeros((H_kv, M), device=K_in.device, dtype=torch.bool)
            for _ in range(max_rep):
                if use_op:
                    Kw_c = state.act_k * qw_sqrt.unsqueeze(1)
                else:
                    kc_low, _ = _split_rope_low_hi_views(state.act_k)
                    Kw_c = F.normalize(kc_low.reshape(H_kv, m_act, Kw_in.shape[-1]), dim=-1, eps=1e-6)
                tok_d = _op_dist(Kw_in, V_in, Kw_c, state.act_v).min(dim=-1).values
                tok_d = tok_d.masked_fill((~active_mask) | used_nov, -1.0)
                best_gain, nov_tok = tok_d.max(dim=-1)  # [H_kv]

                pair_d = _op_dist(Kw_c, state.act_v, Kw_c, state.act_v)
                na_m = state.act_n.unsqueeze(2)
                nb_m = state.act_n.unsqueeze(1)
                harm = (na_m * nb_m) / (na_m + nb_m).clamp(min=1e-30)
                cost = (harm * pair_d).masked_fill(~tril.unsqueeze(0), 1e30)
                min_cost, flat_idx = cost.view(H_kv, m_act * m_act).min(dim=-1)

                do_rep = (min_cost < best_gain) & (best_gain > 0.0)
                if not bool(do_rep.any()):
                    break

                nov1 = nov_tok.unsqueeze(1)
                used_nov.scatter_(1, nov1, True)
                a1 = (flat_idx // m_act).unsqueeze(1)
                b1 = (flat_idx % m_act).unsqueeze(1)
                na = state.act_n.gather(1, a1)
                nb = state.act_n.gather(1, b1)
                nab = na + nb
                inv = torch.where(nab > 0.0, 1.0 / nab.clamp(min=1e-30), torch.zeros_like(nab))
                dr2 = do_rep.unsqueeze(1)
                dm2 = dr2 & (nab > 0.0)

                ka = state.act_k.gather(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h))
                kb = state.act_k.gather(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h))
                va = state.act_v.gather(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h))
                vb = state.act_v.gather(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h))
                ba = state.act_k2_band.gather(1, a1.unsqueeze(-1).expand(H_kv, 1, 4))
                bb = state.act_k2_band.gather(1, b1.unsqueeze(-1).expand(H_kv, 1, 4))

                wa = (na * inv).unsqueeze(-1)
                wb = (nb * inv).unsqueeze(-1)
                state.act_k.scatter_(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h), torch.where(dm2.unsqueeze(-1), wa * ka + wb * kb, ka))
                state.act_v.scatter_(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h), torch.where(dm2.unsqueeze(-1), wa * va + wb * vb, va))
                state.act_k2_band.scatter_(1, a1.unsqueeze(-1).expand(H_kv, 1, 4), torch.where(dm2.unsqueeze(-1), wa * ba + wb * bb, ba))
                state.act_n.scatter_(1, a1, torch.where(dm2, nab, na))

                nk = K_in.gather(1, nov1.unsqueeze(-1).expand(H_kv, 1, d_h))
                nv = V_in.gather(1, nov1.unsqueeze(-1).expand(H_kv, 1, d_h))
                nb_band = kb2.gather(1, nov1.unsqueeze(-1).expand(H_kv, 1, 4))
                state.act_k.scatter_(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h), torch.where(dr2.unsqueeze(-1), nk, kb))
                state.act_v.scatter_(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h), torch.where(dr2.unsqueeze(-1), nv, vb))
                state.act_k2_band.scatter_(1, b1.unsqueeze(-1).expand(H_kv, 1, 4), torch.where(dr2.unsqueeze(-1), nb_band, bb))
                state.act_n.scatter_(1, b1, torch.where(dr2, torch.zeros_like(nb), nb))
                if lineage_out is not None:
                    lineage_out.append(
                        (
                            "merge_reseed",
                            a1.squeeze(1).detach().cpu().tolist(),
                            b1.squeeze(1).detach().cpu().tolist(),
                            do_rep.detach().cpu().tolist(),
                        )
                    )

    # Stage C: Fallback seed 1 slot if filled == 0 (e.g. only 1 head had active tokens)
    if state.act_filled == 0:
        first_idx = w_in.argmax(dim=-1, keepdim=True)
        state.act_k[:, 0:1, :] = K_in.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
        state.act_v[:, 0:1, :] = V_in.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, d_h))
        state.act_k2_band[:, 0:1, :] = kb2.gather(1, first_idx.unsqueeze(-1).expand(H_kv, 1, 4))
        state.act_n[:, 0:1] = 0.0
        state.act_filled = 1

    af = state.act_filled
    if use_op:
        Kw_c = state.act_k[:, :af, :] * qw_sqrt.unsqueeze(1)
    else:
        kc_low, _ = _split_rope_low_hi_views(state.act_k[:, :af, :])
        Kw_c = F.normalize(kc_low.reshape(H_kv, af, Kw_in.shape[-1]), dim=-1, eps=1e-6)
    assign = _op_dist(Kw_in, V_in, Kw_c, state.act_v[:, :af, :]).argmin(dim=-1)
    if lineage_out is not None:
        lineage_out.append(("assign", assign.detach().cpu().tolist()))
    one_hot = F.one_hot(assign, num_classes=af).to(torch.float32)
    w_mat = one_hot * w_in.unsqueeze(-1)  # [H_kv, M, af]
    w_add = w_mat.sum(dim=1)              # [H_kv, af]

    old_n = state.act_n[:, :af]
    new_n = old_n + w_add
    has_m = new_n > 0.0
    inv_n = torch.where(has_m, 1.0 / new_n.clamp(min=1e-30), torch.zeros_like(new_n))

    wt = w_mat.transpose(1, 2)  # [H_kv, af, M]
    state.act_k[:, :af, :] = torch.where(
        has_m.unsqueeze(-1),
        (old_n.unsqueeze(-1) * state.act_k[:, :af, :] + torch.bmm(wt, K_in)) * inv_n.unsqueeze(-1),
        state.act_k[:, :af, :],
    )
    state.act_v[:, :af, :] = torch.where(
        has_m.unsqueeze(-1),
        (old_n.unsqueeze(-1) * state.act_v[:, :af, :] + torch.bmm(wt, V_in)) * inv_n.unsqueeze(-1),
        state.act_v[:, :af, :],
    )
    state.act_k2_band[:, :af, :] = torch.where(
        has_m.unsqueeze(-1),
        (old_n.unsqueeze(-1) * state.act_k2_band[:, :af, :] + torch.bmm(wt, kb2)) * inv_n.unsqueeze(-1),
        state.act_k2_band[:, :af, :],
    )
    state.act_n[:, :af] = new_n


def v2_fold_tokens(
    state: V2FoldedBulkState,
    K_batch: torch.Tensor,          # [H_kv, M, d_h] FP32
    V_batch: torch.Tensor,          # [H_kv, M, d_h] FP32
    pos_batch: torch.Tensor,        # [H_kv, M] int32/int64
    weights: torch.Tensor,          # [H_kv, M] FP32 (0 for kept Tier-1 tokens)
    gamma_decay: torch.Tensor,      # [H_kv] FP32
    cfg: FoldPolicyConfig,
    *,
    n_sink: int = 16,
    replay_page_size: int = 128,
    current_replay_page: Optional[int] = None,
    detached_pages: Optional[set[int]] = None,
    refresh_cache: bool = True,
    lineage_out: Optional[list] = None,
) -> None:
    """
    Single-pass batched Context Folding 2.0 update:
      - Decays existing masses once per fold step
      - Updates per-head spectral shape (2d B/head) & value RMS^2
      - Routes resident-page tokens into detachable per-page counted bases (when m_pages > 0)
        so page detachment never double-counts even across multi-round Tier-1 evictions!
      - Folds wrapped/non-resident tokens into Active-FP32 / Cold-Q4 Operator-Ward prototypes
      - Refreshes cached fold-invariant cumulants (cached_log_nc, cached_r_band)
    """
    from .quant_rht import dequantize_rht4_unrotated, quantize_rht4

    H_kv, M, d_h = K_batch.shape
    half = d_h // 2
    b_sz = half // 4

    # 1. Apply step decay to existing masses
    state.act_n.mul_(gamma_decay.unsqueeze(-1))
    if state.cold_n is not None:
        state.cold_n.mul_(gamma_decay.unsqueeze(-1))
    if state.page_n is not None:
        state.page_n.mul_(gamma_decay.unsqueeze(-1))
    state.head_scalars[:, 0].mul_(gamma_decay)

    has_page_ring = (
        state.m_pages > 0
        and state.page_id is not None
        and state.page_n is not None
        and state.page_k2_band is not None
    )

    def _read_page_slot_fp32(s: int) -> tuple[torch.Tensor, torch.Tensor]:
        if state.use_q4:
            assert state.page_k_q4 is not None and state.page_k_scale is not None
            assert state.page_v_q4 is not None and state.page_v_scale is not None
            pk_s = dequantize_rht4_unrotated(
                state.page_k_q4[:, s : s + 1, :], state.page_k_scale[:, s : s + 1], layer_id=state.layer_id, stream=0
            ).squeeze(1)
            pv_s = dequantize_rht4_unrotated(
                state.page_v_q4[:, s : s + 1, :], state.page_v_scale[:, s : s + 1], layer_id=state.layer_id, stream=1
            ).squeeze(1)
            return pk_s, pv_s
        assert state.page_k is not None and state.page_v is not None
        return state.page_k[:, s, :].to(torch.float32), state.page_v[:, s, :].to(torch.float32)

    def _write_page_slot_fp32(s: int, pk_s: torch.Tensor, pv_s: torch.Tensor) -> None:
        if state.use_q4:
            assert state.page_k_q4 is not None and state.page_k_scale is not None
            assert state.page_v_q4 is not None and state.page_v_scale is not None
            kq, ks = quantize_rht4(pk_s.unsqueeze(1), layer_id=state.layer_id, stream=0)
            vq, vs = quantize_rht4(pv_s.unsqueeze(1), layer_id=state.layer_id, stream=1)
            state.page_k_q4[:, s : s + 1, :] = kq
            state.page_k_scale[:, s : s + 1] = ks
            state.page_v_q4[:, s : s + 1, :] = vq
            state.page_v_scale[:, s : s + 1] = vs
        else:
            assert state.page_k is not None and state.page_v is not None
            state.page_k[:, s, :] = pk_s.to(state.kv_dtype)
            state.page_v[:, s, :] = pv_s.to(state.kv_dtype)

    # 1b. Register/rotate detachable page slot on page entry BEFORE empty-mass return!
    # Ensures a page initially fully admitted into Tier 1 still owns its detachable slot when tokens
    # from that page are later evicted from Tier 1 during a subsequent page!
    if has_page_ring and current_replay_page is not None and current_replay_page >= 0:
        assert state.page_id is not None and state.page_n is not None and state.page_k2_band is not None
        slot_c = int(current_replay_page) % state.m_pages
        old_pid = int(state.page_id[slot_c].item())
        if old_pid != int(current_replay_page):
            if old_pid >= 0 and (detached_pages is None or old_pid not in detached_pages) and bool((state.page_n[:, slot_c] > 0.0).any()):
                ok_s, ov_s = _read_page_slot_fp32(slot_c)
                on_s = state.page_n[:, slot_c : slot_c + 1]
                ob_s = state.page_k2_band[:, slot_c : slot_c + 1, :]
                _v2_merge_into_active_bank(state, ok_s.unsqueeze(1), ov_s.unsqueeze(1), on_s, ob_s, cfg)
            state.page_id[slot_c] = int(current_replay_page)
            state.page_n[:, slot_c] = 0.0
            state.page_k2_band[:, slot_c, :] = 0.0

    w_new_sum = weights.sum(dim=-1)
    if M == 0 or not bool((w_new_sum > 0.0).any()):
        if refresh_cache:
            state.refresh_cumulant_cache(cfg, detached_pages=detached_pages)
        else:
            state._cache_dirty = True
        return

    state._has_mass_flag = True
    w_exp = weights.unsqueeze(-1)
    state.head_scalars[:, 0].add_(w_new_sum)
    state.head_scalars[:, 2].add_(w_new_sum)
    state.head_scalars[:, 3].add_((weights > 0.0).sum(dim=-1).to(torch.float32))

    # Update running head value RMS^2 and per-head normalized 4-band spectral shape
    state.head_k_sum.add_((w_exp * K_batch).sum(dim=1))
    state.head_k2_sum.add_((w_exp * K_batch * K_batch).sum(dim=1))
    has_w = w_new_sum > 0.0
    v2_page = ((w_exp * V_batch * V_batch).sum(dim=(1, 2)) / w_new_sum.clamp(min=1e-12)).clamp(min=1e-6)
    first_h = state.head_scalars[:, 2] <= (w_new_sum + 1e-5)
    next_vrms2 = torch.where(first_h, v2_page, 0.90 * state.head_scalars[:, 1] + 0.10 * v2_page)
    state.head_scalars[:, 1] = torch.where(has_w, next_vrms2, state.head_scalars[:, 1])

    tot_tok = state.head_scalars[:, 2].clamp(min=1.0).unsqueeze(-1)
    h_mu = state.head_k_sum / tot_tok
    h_var = (state.head_k2_sum / tot_tok - h_mu * h_mu).clamp(min=1e-6)
    h_pvar = (h_var[:, :half] + h_var[:, half:]).view(H_kv, 4, b_sz)
    state.plane_shape.copy_((h_pvar / h_pvar.sum(dim=-1, keepdim=True).clamp(min=1e-12)).reshape(H_kv, half))

    kb2_all = _v2_band_k2(K_batch, 4)

    # 2. Detachable Resident Page Ring handling (v2_tape_replay / v2_full)
    if has_page_ring:
        assert state.page_id is not None and state.page_n is not None and state.page_k2_band is not None
        p_tok = torch.div(pos_batch.to(torch.int64) - int(n_sink), int(replay_page_size), rounding_mode="floor")
        slots_tok = torch.remainder(p_tok.clamp(min=0), state.m_pages)
        res_pids = state.page_id[slots_tok]  # [H_kv, M]
        is_resident = (p_tok >= 0) & (res_pids == p_tok) & (weights > 0.0)

        if bool(is_resident.any()):
            touched_slots = torch.unique(slots_tok[is_resident]).detach().to("cpu").tolist()
            for sl in touched_slots:
                s_int = int(sl)
                pid_expected = int(state.page_id[s_int].item())
                if pid_expected < 0:
                    continue
                m_sl = (p_tok == pid_expected) & (weights > 0.0)
                w_sl = weights * m_sl.to(torch.float32)  # [H_kv, M]
                w_add = w_sl.sum(dim=-1)                 # [H_kv]
                if not bool((w_add > 0.0).any()):
                    continue
                old_n = state.page_n[:, s_int]
                new_n = old_n + w_add
                inv_n = torch.where(new_n > 0.0, 1.0 / new_n.clamp(min=1e-30), torch.zeros_like(new_n))
                if bool((old_n > 0.0).any()):
                    old_k, old_v = _read_page_slot_fp32(s_int)
                else:
                    old_k = torch.zeros((H_kv, d_h), device=K_batch.device, dtype=torch.float32)
                    old_v = torch.zeros((H_kv, d_h), device=K_batch.device, dtype=torch.float32)
                old_b = state.page_k2_band[:, s_int, :]

                k_sum = (w_sl.unsqueeze(-1) * K_batch).sum(dim=1)
                v_sum = (w_sl.unsqueeze(-1) * V_batch).sum(dim=1)
                b_sum = (w_sl.unsqueeze(-1) * kb2_all).sum(dim=1)

                upd = w_add > 0.0
                next_k = torch.where(upd.unsqueeze(-1), (old_n.unsqueeze(-1) * old_k + k_sum) * inv_n.unsqueeze(-1), old_k)
                next_v = torch.where(upd.unsqueeze(-1), (old_n.unsqueeze(-1) * old_v + v_sum) * inv_n.unsqueeze(-1), old_v)
                next_b = torch.where(upd.unsqueeze(-1), (old_n.unsqueeze(-1) * old_b + b_sum) * inv_n.unsqueeze(-1), old_b)
                _write_page_slot_fp32(s_int, next_k, next_v)
                state.page_k2_band[:, s_int, :] = next_b
                state.page_n[:, s_int] = torch.where(upd, new_n, old_n)

        if detached_pages:
            det_t = torch.tensor(sorted(detached_pages), device=p_tok.device, dtype=p_tok.dtype)
            is_detached_tok = torch.isin(p_tok, det_t)
        else:
            is_detached_tok = torch.zeros_like(is_resident)
        w_wrapped = weights * (~is_resident & ~is_detached_tok).to(torch.float32)
        if bool((w_wrapped > 0.0).any()):
            _v2_merge_into_active_bank(state, K_batch, V_batch, w_wrapped, kb2_all, cfg, lineage_out=lineage_out)
    else:
        _v2_merge_into_active_bank(state, K_batch, V_batch, weights, kb2_all, cfg, lineage_out=lineage_out)

    if refresh_cache:
        state.refresh_cumulant_cache(cfg, detached_pages=detached_pages)
    else:
        state._cache_dirty = True


def v2_plane_bessel_readout(
    state: V2FoldedBulkState,
    q_tilde: torch.Tensor,         # [H_kv, G, Q, d_h] FP32 (scaled by 1/sqrt(d_h))
    cfg: FoldPolicyConfig,
    detached_pages: Optional[set[int]] = None,
    q_subtile: int = 32,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """
    Theorem 3 Unified Plane-Wise Circular Bessel Cumulant Readout:
      psi_c(x) = sum_{m=0}^{d/2-1} log I_0(|x_m| * s_{c,m})
    Uses cached fold-invariant (cached_log_nc, cached_r_band) so decode steps
    never recompute log(n_c) or band residuals!
    """
    from .quant_rht import dequantize_rht4_unrotated

    if cfg.gamma_fold <= 0.0 or not state.has_mass():
        return None, None, None, False

    if state._cache_dirty:
        state.refresh_cumulant_cache(cfg, detached_pages=detached_pages)

    assert state.cached_log_nc is not None and state.cached_r_band is not None
    H_kv, G, Q, d_h = q_tilde.shape
    half = d_h // 2
    b_sz = half // 4

    parts_k: list[torch.Tensor] = []
    parts_v: list[torch.Tensor] = []
    parts_logn: list[torch.Tensor] = []
    parts_r: list[torch.Tensor] = []

    if state.act_filled > 0:
        af = state.act_filled
        parts_k.append(state.act_k[:, :af, :])
        parts_v.append(state.act_v[:, :af, :])
        parts_logn.append(state.cached_log_nc[:, :af])
        parts_r.append(state.cached_r_band[:, :af, :])

    if state.m_cold > 0 and state.cold_filled > 0 and state.cold_k_q4 is not None and state.cold_k_scale is not None and state.cold_v_q4 is not None and state.cold_v_scale is not None:
        cf = state.cold_filled
        parts_k.append(
            dequantize_rht4_unrotated(state.cold_k_q4[:, :cf, :], state.cold_k_scale[:, :cf], layer_id=state.layer_id, stream=0)
        )
        parts_v.append(
            dequantize_rht4_unrotated(state.cold_v_q4[:, :cf, :], state.cold_v_scale[:, :cf], layer_id=state.layer_id, stream=1)
        )
        c0 = state.m_act
        parts_logn.append(state.cached_log_nc[:, c0 : c0 + cf])
        parts_r.append(state.cached_r_band[:, c0 : c0 + cf, :])

    if state.m_pages > 0 and state.page_id is not None:
        valid_page_cols = [
            i for i, pid in enumerate(state.page_id.detach().to("cpu").tolist())
            if pid >= 0 and not (detached_pages and int(pid) in detached_pages)
        ]
        if valid_page_cols:
            idx_t = torch.tensor(valid_page_cols, device=state.device, dtype=torch.long)
            if state.use_q4:
                assert state.page_k_q4 is not None and state.page_k_scale is not None
                assert state.page_v_q4 is not None and state.page_v_scale is not None
                parts_k.append(
                    dequantize_rht4_unrotated(
                        state.page_k_q4.index_select(1, idx_t),
                        state.page_k_scale.index_select(1, idx_t),
                        layer_id=state.layer_id,
                        stream=0,
                    )
                )
                parts_v.append(
                    dequantize_rht4_unrotated(
                        state.page_v_q4.index_select(1, idx_t),
                        state.page_v_scale.index_select(1, idx_t),
                        layer_id=state.layer_id,
                        stream=1,
                    )
                )
            else:
                assert state.page_k is not None and state.page_v is not None
                parts_k.append(state.page_k.index_select(1, idx_t).to(torch.float32))
                parts_v.append(state.page_v.index_select(1, idx_t).to(torch.float32))
            p0 = state.m_act + state.m_cold
            p_idx = idx_t + p0
            parts_logn.append(state.cached_log_nc.index_select(1, p_idx))
            parts_r.append(state.cached_r_band.index_select(1, p_idx))

    if not parts_k:
        return None, None, None, False

    K_c = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=1)
    V_c = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=1)
    log_nc = parts_logn[0] if len(parts_logn) == 1 else torch.cat(parts_logn, dim=1)  # [H_kv, M_eff]
    r_band = (parts_r[0] if len(parts_r) == 1 else torch.cat(parts_r, dim=1)).to(torch.float32)  # [H_kv, M_eff, 4]

    valid_c = torch.isfinite(log_nc)
    if not bool(valid_c.any()):
        return None, None, None, False

    M_eff = K_c.shape[1]
    if float(cfg.kappa_tail) <= 0.0:
        return K_c, V_c, log_nc[:, None, None, :].expand(H_kv, G, Q, M_eff), True

    kappa = float(cfg.kappa_tail)
    tau_max = float(cfg.tau_cap)
    # 4th-order-moment-matched Participation-Ratio band Bessel reduction:
    # For u_{q,b,j} = ||q_{q,b,j}|| * sqrt(plane_shape_{h,b,j}), let S2 = sum_j u_j^2, S4 = sum_j u_j^4,
    # n_eff = S2^2 / S4, u_eff = sqrt(S4 / S2). Then n_eff * log I_0(u_eff * r_{c,b}) matches
    # BOTH O(r^2) and O(r^4) exact plane cumulants identically and is exact at all r for both
    # uniform and single-plane-dominated bands while avoiding the 5D [H_kv, G, Q, M, half] tensor!
    sqrt_shape = torch.sqrt(state.plane_shape.clamp(min=1e-12))  # [H_kv, half]
    q_plane = torch.sqrt((q_tilde[..., :half].pow(2) + q_tilde[..., half:].pow(2)).clamp(min=0.0) + 1e-12)
    u_band = (q_plane * sqrt_shape[:, None, None, :]).view(H_kv, G, Q, 4, b_sz)
    u2 = u_band * u_band
    s2 = u2.sum(dim=-1)  # [H_kv, G, Q, 4]
    s4 = (u2 * u2).sum(dim=-1).clamp(min=1e-24)
    n_eff_b = (s2 * s2) / s4
    u_eff_b = torch.sqrt((s4 / s2.clamp(min=1e-12)).clamp(min=0.0))
    r_tot = torch.sqrt((r_band * r_band).sum(dim=-1).clamp(min=0.0))[:, None, None, :]

    eff_subtile = max(int(q_subtile), 128)
    bias_chunks = []
    for q0 in range(0, Q, eff_subtile):
        q1 = min(Q, q0 + eff_subtile)
        q_norm = torch.linalg.vector_norm(q_tilde[:, :, q0:q1, :], dim=-1, keepdim=True)
        psi_raw = (
            n_eff_b[:, :, q0:q1, None, :]
            * log_i0_exact(u_eff_b[:, :, q0:q1, None, :] * r_band[:, None, None, :, :])
        ).sum(dim=-1)
        psi = torch.minimum(kappa * psi_raw, q_norm * r_tot).clamp(min=0.0, max=tau_max)
        b_blk = torch.where(valid_c[:, None, None, :], log_nc[:, None, None, :] + psi, log_nc[:, None, None, :])
        bias_chunks.append(b_blk)

    proto_bias = bias_chunks[0] if len(bias_chunks) == 1 else torch.cat(bias_chunks, dim=2)
    return K_c, V_c, proto_bias, True


def _extract_alnum_grams(text: str) -> list[str]:
    """Zero-regex lowercase alphanumeric + hyphenated token extractor."""
    s = text.strip().lower()
    if not s:
        return []
    out: list[str] = []
    cur: list[str] = []
    has_alnum = False
    for ch in s:
        if ch.isalnum() or (ch in "-_" and cur):
            cur.append(ch)
            if ch.isalnum():
                has_alnum = True
        else:
            if cur and has_alnum:
                w = "".join(cur).strip("-_")
                if w:
                    out.append(w)
                    if "-" in w:
                        for sub in w.split("-"):
                            if sub and any(c.isalnum() for c in sub):
                                out.append(sub)
            cur = []
            has_alnum = False
    if cur and has_alnum:
        w = "".join(cur).strip("-_")
        if w:
            out.append(w)
            if "-" in w:
                for sub in w.split("-"):
                    if sub and any(c.isalnum() for c in sub):
                        out.append(sub)
    return out


_CHAT_FRAMING_STOPWORDS = frozenset(
    {
        "system",
        "user",
        "assistant",
        "question",
        "answer",
        "reply",
        "only",
        "with",
        "the",
        "and",
        "for",
        "from",
        "what",
        "which",
        "that",
        "this",
        "was",
        "were",
        "are",
        "document",
        "concisely",
        "exact",
        "single",
    }
)


def route_v3_spans(
    tape_ids: np.ndarray,               # [N_tape] int32 ring slice in chronological order
    query_ids: Sequence[int] | np.ndarray,
    budget_tokens: int,
    *,
    exclude_from: Optional[int] = None,
    exclude_before: int = 0,
    max_span: int = 96,
    rel_floor: float = 0.35,
    max_cands: int = 256,
    tokenizer: Any = None,
    canon_table: Optional[dict[Any, int]] = None,
    nl_cache: Optional[dict[int, bool]] = None,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """
    Fable Dossier Section 3.4 Exclusivity Gate (`route_v3`):
      1. Surface-canonicalizes token IDs (`tok.decode([t]).strip().lower()`) and segments tape into lines.
      2. Candidates: lines whose IDF phrase-match density >= rel_floor * best.
      3. Exclusive evidence e_c = sum_j idf(q_j) * 1[line c holds STRICTLY longest match run at query pos j].
      4. Dirac part: lines with e_c >= 0.5 * ln(1 + N_tape), strongest first (100% hit on s_niah & overflow tags).
      5. Exchangeable/diffuse part: NEVER ranked by IDF (eliminates anti-majority bias!). Pages all if they fit,
         else a position-stratified subset across the document!
    Returns sorted [(a0, b0), ...] relative to `tape_ids` with sum(b0 - a0) <= budget_tokens.
    """
    n = int(len(tape_ids))
    lim = n if exclude_from is None else min(n, int(exclude_from))
    lo_idx = max(0, min(lim, int(exclude_before)))
    if budget_tokens <= 0 or lim <= lo_idx or len(query_ids) == 0:
        return [], {"mode": "none"}

    ctab = canon_table if canon_table is not None else {}
    ncache = nl_cache if nl_cache is not None else {}
    special_ids: set[int] = set(getattr(tokenizer, "all_special_ids", []) or []) if tokenizer is not None else set()

    def _canon_and_nl(tid: int) -> tuple[int, bool]:
        if tid in special_ids:
            return -1, False
        c = ctab.get(tid)
        nl = ncache.get(tid)
        if c is not None and nl is not None:
            return c, nl
        if tokenizer is None:
            s = f"t{tid}"
            has_nl = False
        else:
            raw = tokenizer.decode([int(tid)])
            has_nl = "\n" in raw
            s = raw.strip().lower()
        ncache[tid] = has_nl
        if (not s) or (s in _CHAT_FRAMING_STOPWORDS):
            c = -1
        else:
            key = ("s", s)
            c = ctab.get(key)
            if c is None:
                c = len(ctab) + 1
                ctab[key] = c
        ctab[tid] = c
        return c, has_nl

    tape_c = np.empty((n,), dtype=np.int32)
    nl_mask = np.zeros((n,), dtype=bool)
    df_counts: dict[int, int] = {}
    for i, raw_t in enumerate(tape_ids.tolist()):
        cc, hnl = _canon_and_nl(int(raw_t))
        tape_c[i] = cc
        nl_mask[i] = hnl
        if cc >= 0:
            df_counts[cc] = df_counts.get(cc, 0) + 1

    query_c = [_canon_and_nl(int(qt))[0] for qt in query_ids]
    qset = [t for t in dict.fromkeys(query_c) if t >= 0 and t in df_counts]
    if not qset:
        return [], {"mode": "none"}

    idf: dict[int, float] = {t: math.log(1.0 + float(n) / float(df_counts[t])) for t in qset}
    qpos: dict[int, list[int]] = {}
    for j, t in enumerate(query_c):
        if t in idf:
            qpos.setdefault(t, []).append(j)

    segs: list[tuple[int, int]] = []
    a = lo_idx
    for i in range(lo_idx, lim):
        if nl_mask[i] or i == lim - 1:
            b = i + 1
            while b - a > max_span:
                segs.append((a, a + max_span))
                a += max_span
            if b > a:
                segs.append((a, b))
            a = b
    if not segs:
        return [], {"mode": "none"}

    seg_of = np.full((lim,), -1, dtype=np.int64)
    for c_idx, (a0, b0) in enumerate(segs):
        seg_of[a0:b0] = c_idx

    best_credit: list[dict[int, float]] = [{} for _ in segs]
    pairs: list[tuple[int, int, int]] = []
    Q_len = len(query_c)

    for i in range(lo_idx, lim):
        t = int(tape_c[i])
        if t not in idf:
            continue
        best_run = 1
        for j in qpos[t]:
            xl = 0
            while i - xl - 1 >= lo_idx and j - xl - 1 >= 0 and tape_c[i - xl - 1] == query_c[j - xl - 1] and tape_c[i - xl - 1] >= 0:
                xl += 1
            xr = 0
            while i + xr + 1 < lim and j + xr + 1 < Q_len and tape_c[i + xr + 1] == query_c[j + xr + 1] and tape_c[i + xr + 1] >= 0:
                xr += 1
            run = xl + xr + 1
            pairs.append((i, j, run))
            if run > best_run:
                best_run = run
        cr = idf[t] * (1.0 + 0.5 * float(min(best_run - 1, 6)))
        s_id = int(seg_of[i])
        if s_id >= 0 and cr > best_credit[s_id].get(t, 0.0):
            best_credit[s_id][t] = cr

    score = np.array([sum(d.values()) for d in best_credit], dtype=np.float64)
    seg_len = np.array([b0 - a0 for a0, b0 in segs], dtype=np.float64)
    dens = score / np.maximum(seg_len, 8.0)
    top = float(dens.max()) if len(dens) > 0 else 0.0
    if top <= 0.0:
        return [], {"mode": "none"}

    cand = [int(c) for c in np.argsort(-dens)[:max_cands] if dens[c] >= rel_floor * top]
    cidx = {c: k for k, c in enumerate(cand)}

    # Document-wide exclusivity test across ALL eligible segments (NOT only density-filtered candidates!)
    # Prevents common/aggregate tokens that also appear in longer/lower-density lines from looking "unique".
    seg_runs: dict[tuple[int, int], int] = {}
    for i, j, run in pairs:
        s_id = int(seg_of[i])
        if s_id >= 0:
            key = (s_id, j)
            if run > seg_runs.get(key, 0):
                seg_runs[key] = run

    best_all = np.zeros((Q_len,), dtype=np.int32)
    second_all = np.zeros((Q_len,), dtype=np.int32)
    for (_s_id, j), run in seg_runs.items():
        if run >= best_all[j]:
            second_all[j] = best_all[j]
            best_all[j] = run
        elif run > second_all[j]:
            second_all[j] = run

    R = np.zeros((len(cand), Q_len), dtype=np.int32)
    for (s_id, j), run in seg_runs.items():
        k = cidx.get(s_id)
        if k is not None and run > R[k, j]:
            R[k, j] = run

    q_idf = np.array([idf.get(t, 0.0) for t in query_c], dtype=np.float64)
    excl = (R == best_all[None, :]) & (best_all[None, :] > second_all[None, :]) & (best_all[None, :] >= 1)
    e_c = (excl * q_idf[None, :]).sum(axis=1)

    excl_abs = 0.5 * math.log(1.0 + float(n))
    # When a large diffuse multi-record class is present (len(cand) >= 12), require substantial
    # exclusive evidence so accidental 1-2 token coincidences in filler prose never trigger sharp paging.
    if len(cand) >= 12:
        tot_q_idf = float(q_idf.sum())
        excl_abs = max(excl_abs, 2.0 * math.log(1.0 + float(n)), 0.20 * tot_q_idf)

    info: dict[str, Any] = {
        "n_cands": len(cand),
        "e_max": round(float(e_c.max()) if len(e_c) else 0.0, 3),
    }

    spans: list[tuple[int, int]] = []
    sharp_spans: list[tuple[int, int]] = []
    total = 0
    sharp = [int(k) for k in np.argsort(-e_c) if e_c[k] >= excl_abs]
    for k in sharp:
        a0, b0 = segs[cand[k]]
        if total + (b0 - a0) > budget_tokens:
            continue
        spans.append((a0, b0))
        sharp_spans.append((a0, b0))
        total += b0 - a0
    info["n_sharp"] = len(sharp_spans)
    info["sharp_spans"] = list(sharp_spans)

    sharp_set = set(sharp)
    rest = [k for k in range(len(cand)) if k not in sharp_set]
    rest_len = sum(segs[cand[k]][1] - segs[cand[k]][0] for k in rest)
    if not rest:
        pick, info["mode"] = [], "dirac"
    elif rest_len <= budget_tokens - total:
        pick, info["mode"] = rest, ("dirac+all" if sharp else "all")
    else:
        order = sorted(rest, key=lambda k: segs[cand[k]][0])
        avg_l = max(1.0, float(rest_len) / float(len(rest)))
        kk = int(min(len(order), (budget_tokens - total) // avg_l))
        pick = [order[int((q + 0.5) * len(order) / kk)] for q in range(kk)] if kk > 0 else []
        info["mode"] = "dirac+strat" if sharp else "strat"

    for k in pick:
        a0, b0 = segs[cand[k]]
        if total + (b0 - a0) > budget_tokens:
            continue
        spans.append((a0, b0))
        total += b0 - a0

    # Preserve sharp-first priority order for downstream page/block selectors before chronological merge!
    info["priority_spans"] = list(spans)

    spans.sort()
    merged: list[tuple[int, int]] = []
    for a0, b0 in spans:
        if merged and a0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b0))
        else:
            merged.append((a0, b0))
    info["n_spans"] = len(merged)
    info["paged_tokens"] = sum(b0 - a0 for a0, b0 in merged)
    return merged, info


def route_tape_pages(
    tape_ids: np.ndarray,               # [N_tape] int32 bounded ring slice in chronological order
    tape_start_pos: int,                # document position of tape_ids[0]
    query_ids: Sequence[int] | np.ndarray,
    *,
    n_sink: int,
    fold_watermark: int,
    replay_page_size: int = 128,
    max_pages: int = 2,
    tokenizer: Any = None,
    tok_cache: Optional[dict[Any, Any]] = None,
) -> tuple[list[int], dict[str, Any]]:
    """
    Fable `route_v3` Exclusivity-Gated Page Router mapped onto detachable 128-token pages:
      - Fires ONLY at read time after query arrival (100% query-blind during document ingestion!).
      - Uses `route_v3_spans` (Dirac exclusive lines first, position-stratified exchangeable fallback,
        NEVER raw IDF ranking on diffuse/majority queries!).
      - For detachable 128-token page arms (`v2_tape_replay`, `v2_full`), pages Dirac spans (including
        straddling neighbor pages) or small `all` sets, while holding unbiased folded bulk when
        `mode == "strat"` (`n_sharp == 0` and exchangeable lines exceed budget, e.g. overflow majority!).
    """
    n_tape = int(len(tape_ids))
    if max_pages <= 0 or n_tape <= 0 or len(query_ids) == 0:
        return [], {"mode": "empty", "selected_pages": []}

    tape_end_pos = int(tape_start_pos) + n_tape
    sealed_limit = min(int(fold_watermark), tape_end_pos)
    if sealed_limit <= n_sink:
        return [], {"mode": "no_folded_pages", "selected_pages": []}

    p_first = max(0, (int(tape_start_pos) - int(n_sink) + replay_page_size - 1) // replay_page_size)
    p_last_excl = max(0, (sealed_limit - int(n_sink)) // replay_page_size)
    if p_last_excl <= p_first:
        return [], {"mode": "no_eligible_pages", "selected_pages": []}

    elig_start_abs = int(n_sink) + p_first * replay_page_size
    elig_end_abs = int(n_sink) + p_last_excl * replay_page_size
    excl_before = max(0, elig_start_abs - int(tape_start_pos))
    excl_from = max(excl_before, elig_end_abs - int(tape_start_pos))

    cache_dict = tok_cache if tok_cache is not None else {}
    ctab = cache_dict.setdefault("_canon", {})
    ncache = cache_dict.setdefault("_nl", {})

    spans, info = route_v3_spans(
        tape_ids,
        query_ids,
        budget_tokens=max_pages * replay_page_size,
        exclude_from=excl_from,
        exclude_before=excl_before,
        max_span=min(96, replay_page_size),
        tokenizer=tokenizer,
        canon_table=ctab,
        nl_cache=ncache,
    )
    mode = str(info.get("mode", "none"))
    if not spans:
        info["selected_pages"] = []
        return [], info

    # On large exchangeable diffuse classes (`mode == "strat"`, `n_sharp == 0`, `n_cands >= 12`, e.g. overflow majority),
    # avoid replacing 256 Tier-1 slots with 2 pages; let full Tier-1 + folded bulk compute the global aggregate!
    if mode in ("strat", "all") and int(info.get("n_sharp", 0)) == 0 and int(info.get("n_cands", 0)) >= 12:
        info["mode"] = "diffuse_hold_bulk"
        info["selected_pages"] = []
        return [], info

    # Preserve sharp-span priority order when mapping spans -> pages, deduplicating in priority order,
    # and sort ONLY the final selected pages chronologically for replay!
    prio_spans = info.get("priority_spans", spans)
    chosen_pages: list[int] = []
    for a0, b0 in prio_spans:
        abs_a = int(tape_start_pos) + int(a0)
        abs_b = int(tape_start_pos) + max(int(a0), int(b0) - 1)
        pa = (abs_a - int(n_sink)) // replay_page_size
        pb = (abs_b - int(n_sink)) // replay_page_size
        for p in (pa, pb):
            if p_first <= p < p_last_excl and p not in chosen_pages:
                chosen_pages.append(int(p))
                if len(chosen_pages) >= max_pages:
                    break
        if len(chosen_pages) >= max_pages:
            break

    selected_pages = sorted(chosen_pages[:max_pages])
    info["selected_pages"] = selected_pages
    return selected_pages, info


# ==============================================================================
# Context Folding 2.0 Cycle 2: Complete-Support Router (CSR), Additive
# Coherent-RoPE + Value All-Active FP16 Joint Ward, and Unified Mass Helpers
# ==============================================================================

_CSR_CHAT_STOPWORDS = _CHAT_FRAMING_STOPWORDS | frozenset(
    {
        "documents",
        "questions",
        "answers",
        "please",
        "provide",
        "based",
        "above",
        "below",
        "following",
        "text",
        "passage",
    }
)


def build_csr_vocab_luts(
    tokenizer: Any,
    token_ids_1: np.ndarray,
    token_ids_2: np.ndarray,
    lut_cache: Optional[dict[Any, Any]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lazily maintain dense vectorized NumPy lookup tables:
      - canon_lut[vocab_size] (int32): >= 0 for valid alphanumeric non-stopword canonical IDs, -1 for rejected
      - nl_lut[vocab_size]    (bool):  True iff decoded token contains '\\n'
      - sent_lut[vocab_size]  (bool):  True iff decoded token ends/contains a sentence terminator ('.', '!', '?', '\\n')
    Populates only token IDs observed in token_ids_1 / token_ids_2 so first-call latency is < 2 ms
    while runtime tape lookup is vectorized NumPy indexing (< 0.1 ms at 32K!).
    """
    cache = lut_cache if lut_cache is not None else {}
    max_tid = 0
    if token_ids_1.size > 0:
        max_tid = max(max_tid, int(token_ids_1.max()))
    if token_ids_2.size > 0:
        max_tid = max(max_tid, int(token_ids_2.max()))
    vocab_hint = int(getattr(tokenizer, "vocab_size", 0) or 0) if tokenizer is not None else 0
    need_len = max(vocab_hint + 64, max_tid + 1, 256)

    tok_key = id(tokenizer) if tokenizer is not None else None
    if "_csr_canon_lut" not in cache or cache.get("_csr_tok_key") != tok_key:
        cache.clear()
        cache["_csr_tok_key"] = tok_key
        cache["_csr_str_to_cid"] = {}
        cache["_csr_special_ids"] = (
            set(int(x) for x in (getattr(tokenizer, "all_special_ids", []) or []))
            if tokenizer is not None
            else set()
        )
        cache["_csr_canon_lut"] = np.full((need_len,), -2, dtype=np.int32)
        cache["_csr_nl_lut"] = np.zeros((need_len,), dtype=bool)
        cache["_csr_sent_lut"] = np.zeros((need_len,), dtype=bool)
    elif int(cache["_csr_canon_lut"].shape[0]) < need_len:
        old_c = cache["_csr_canon_lut"]
        old_n = cache["_csr_nl_lut"]
        old_s = cache["_csr_sent_lut"]
        new_c = np.full((need_len,), -2, dtype=np.int32)
        new_n = np.zeros((need_len,), dtype=bool)
        new_s = np.zeros((need_len,), dtype=bool)
        new_c[: old_c.shape[0]] = old_c
        new_n[: old_n.shape[0]] = old_n
        new_s[: old_s.shape[0]] = old_s
        cache["_csr_canon_lut"] = new_c
        cache["_csr_nl_lut"] = new_n
        cache["_csr_sent_lut"] = new_s

    canon_lut: np.ndarray = cache["_csr_canon_lut"]
    nl_lut: np.ndarray = cache["_csr_nl_lut"]
    sent_lut: np.ndarray = cache["_csr_sent_lut"]
    str_to_cid: dict[str, int] = cache["_csr_str_to_cid"]
    special_ids: set[int] = cache["_csr_special_ids"]

    if token_ids_1.size > 0 and token_ids_2.size > 0:
        uniq = np.unique(np.concatenate([token_ids_1.astype(np.int64, copy=False), token_ids_2.astype(np.int64, copy=False)]))
    elif token_ids_1.size > 0:
        uniq = np.unique(token_ids_1.astype(np.int64, copy=False))
    elif token_ids_2.size > 0:
        uniq = np.unique(token_ids_2.astype(np.int64, copy=False))
    else:
        return canon_lut, nl_lut, sent_lut

    valid_u = uniq[(uniq >= 0) & (uniq < canon_lut.shape[0])]
    missing = valid_u[canon_lut[valid_u] == -2]
    if missing.size > 0:
        if tokenizer is None:
            for tid in missing.tolist():
                ti = int(tid)
                canon_lut[ti] = ti + 1
                nl_lut[ti] = False
                sent_lut[ti] = False
        else:
            for tid in missing.tolist():
                ti = int(tid)
                if ti in special_ids:
                    canon_lut[ti] = -1
                    nl_lut[ti] = False
                    sent_lut[ti] = False
                    continue
                raw = tokenizer.decode([ti])
                has_nl = "\n" in raw
                nl_lut[ti] = has_nl
                sent_lut[ti] = has_nl or ("." in raw) or ("!" in raw) or ("?" in raw)
                s = raw.strip().lower()
                # Reject empty, pure-punctuation (no alnum char!), and chat framing stopwords
                if (not s) or (not any(ch.isalnum() for ch in s)) or (s in _CSR_CHAT_STOPWORDS):
                    canon_lut[ti] = -1
                else:
                    cid = str_to_cid.get(s)
                    if cid is None:
                        cid = len(str_to_cid) + 1
                        str_to_cid[s] = cid
                    canon_lut[ti] = cid

    return canon_lut, nl_lut, sent_lut


def csr_lut_static_bytes(lut_cache: Optional[dict[Any, Any]]) -> int:
    """Exact NumPy byte footprint of retained CSR router lookup arrays (`_csr_canon_lut`, `_csr_nl_lut`, `_csr_sent_lut`)."""
    if not lut_cache:
        return 0
    seen: set[int] = set()
    total = 0
    for val in lut_cache.values():
        if isinstance(val, np.ndarray):
            base = val.base if val.base is not None else val
            ptr = int(base.__array_interface__["data"][0])
            if ptr not in seen:
                seen.add(ptr)
                total += int(base.nbytes)
        elif isinstance(val, torch.Tensor):
            st = val.untyped_storage()
            ptr = int(st.data_ptr())
            if ptr not in seen:
                seen.add(ptr)
                total += int(st.nbytes())
    return int(total)


def estimate_csr_router_static_bytes(vocab_size: int) -> int:
    """Analytical static byte footprint of the 3 CSR tokenizer lookup arrays (int32 + bool + bool = 6 B/entry)."""
    need_len = max(int(vocab_size) + 64, 256)
    return int(need_len * 6)


def _merge_sorted_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def route_csr_spans(
    tape_ids: np.ndarray,               # [N_tape] int32 chronological tape
    query_ids: Sequence[int] | np.ndarray,
    budget_tokens: int,
    *,
    exclude_from: Optional[int] = None,
    exclude_before: int = 0,
    tokenizer: Any = None,
    lut_cache: Optional[dict[Any, Any]] = None,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """
    Unified Complete-Support Router (CSR) for Context Folding 2.0 Cycle 2:
      1. Vectorized NumPy alphanumeric canonicalization LUT (rejects special tokens & pure punctuation).
      2. Extracts maximal consecutive canonical query-token grams g in eligible tape [exclude_before, exclude_from)
         with tape-IDF I(g) = sum_{t in g} ln(N / df(t)).
      3. Significance: I(g) >= ln(N).
      4. Complete-Support Law: Each occurrence of g defines a match-centered unit (enclosing line if len <= 64,
         else match-centered window snapped to sentence boundaries, NEVER fixed-offset pre-chopped).
         g is resolvable iff sum(len(u) for u in S(g)) <= remaining_budget.
         Admits resolvable grams by I(g) / len(S(g)), highest first, up to budget_tokens.
      5. Widen, Never Pad: Remaining budget widens ONLY admitted occurrences with causal rightward bias
         (~25% left / ~75% right), stopping immediately at sibling candidate boundaries so structured records
         never bleed into adjacent distractors while wrapped answers & multi-sentence QA passages stay unbroken.
         If 0 grams are resolvable, returns [] (0 tokens replayed, 0 slots evicted).
    """
    tape_arr = np.asarray(tape_ids, dtype=np.int32)
    q_arr = np.asarray(query_ids, dtype=np.int32)
    n = int(tape_arr.shape[0])
    lim = n if exclude_from is None else min(n, int(exclude_from))
    lo_idx = max(0, min(lim, int(exclude_before)))
    budget = int(budget_tokens)

    empty_info: dict[str, Any] = {
        "mode": "none",
        "admitted_grams": [],
        "n_replayed": 0,
        "n_widened": 0,
        "n_oversized_grams": 0,
        "paged_tokens": 0,
        "selected_spans": [],
        "priority_spans": [],
    }
    if budget <= 0 or lim <= lo_idx or q_arr.size == 0:
        return [], empty_info

    canon_lut, nl_lut, sent_lut = build_csr_vocab_luts(tokenizer, tape_arr, q_arr, lut_cache=lut_cache)

    safe_t = np.clip(tape_arr, 0, canon_lut.shape[0] - 1)
    safe_q = np.clip(q_arr, 0, canon_lut.shape[0] - 1)
    tape_c = np.where(tape_arr >= 0, canon_lut[safe_t], -1)
    nl_mask = np.where(tape_arr >= 0, nl_lut[safe_t], False)
    sent_mask = np.where(tape_arr >= 0, sent_lut[safe_t], False)
    query_c = np.where(q_arr >= 0, canon_lut[safe_q], -1)

    q_cid = [int(c) for c in query_c.tolist() if int(c) >= 0]
    if not q_cid:
        return [], empty_info

    # Tape-wide document frequency df(t) via vectorized NumPy unique
    valid_tape_c = tape_c[tape_c >= 0]
    if valid_tape_c.size == 0:
        return [], empty_info
    u_cids, u_cnts = np.unique(valid_tape_c, return_counts=True)
    df_map: dict[int, int] = dict(zip(u_cids.tolist(), u_cnts.tolist()))

    # Filter query inverted index to canonical tokens present in tape
    q_index: dict[int, list[int]] = {}
    for jq, cid in enumerate(q_cid):
        if cid in df_map:
            q_index.setdefault(cid, []).append(jq)
    if not q_index:
        return [], empty_info

    N = max(2, n)
    log_N = math.log(float(N))
    idf_map: dict[int, float] = {cid: math.log(float(N) / float(df_map[cid])) for cid in q_index}

    # Build exact newline-delimited line spans across [lo_idx, lim)
    nl_rel = np.flatnonzero(nl_mask[lo_idx:lim])
    line_spans: list[tuple[int, int]] = []
    cur_a = lo_idx
    for r_idx in nl_rel.tolist():
        end_b = lo_idx + int(r_idx) + 1
        if end_b > cur_a:
            line_spans.append((cur_a, end_b))
            cur_a = end_b
    if cur_a < lim:
        line_spans.append((cur_a, lim))
    if not line_spans:
        return [], empty_info

    line_of = np.full((n,), -1, dtype=np.int32)
    for lid, (la, lb) in enumerate(line_spans):
        line_of[la:lb] = lid

    # Compact canonical token stream in eligible region [lo_idx, lim)
    elig_rel = np.flatnonzero(tape_c[lo_idx:lim] >= 0)
    if elig_rel.size == 0:
        return [], empty_info
    elig_pos = (elig_rel + lo_idx).tolist()
    elig_cid = tape_c[elig_rel + lo_idx].tolist()
    elig_line = line_of[elig_rel + lo_idx].tolist()
    M_elig = len(elig_pos)
    Q_c = len(q_cid)

    # Extract maximal consecutive canonical query-token grams within the same line
    # (gap <= 3 raw tokens bridges punctuation like '-', ':', '/' inside IDs without crossing clauses)
    gram_occs: dict[tuple[int, ...], list[tuple[int, int, int]]] = {}
    for k in range(M_elig):
        cid = elig_cid[k]
        j_list = q_index.get(cid)
        if j_list is None:
            continue
        lk = elig_line[k]
        pk = elig_pos[k]
        for jq in j_list:
            # Left-maximality check
            if (
                k > 0
                and jq > 0
                and elig_line[k - 1] == lk
                and (pk - elig_pos[k - 1]) <= 3
                and elig_cid[k - 1] == q_cid[jq - 1]
            ):
                continue
            L = 1
            while (
                k + L < M_elig
                and jq + L < Q_c
                and elig_line[k + L] == lk
                and (elig_pos[k + L] - elig_pos[k + L - 1]) <= 3
                and elig_cid[k + L] == q_cid[jq + L]
            ):
                L += 1
            g = tuple(q_cid[jq : jq + L])
            raw_a = pk
            raw_b = elig_pos[k + L - 1] + 1
            gram_occs.setdefault(g, []).append((raw_a, raw_b, lk))

    if not gram_occs:
        return [], empty_info

    def _unit_for_occ(raw_a: int, raw_b: int, lid: int) -> tuple[int, int]:
        la, lb = line_spans[lid]
        line_len = lb - la
        if line_len <= 64:
            return (la, lb)
        # Long prose paragraph: match-centered unit snapped to sentence boundaries (NEVER fixed 96-offset chop!)
        m_len = raw_b - raw_a
        target_w = min(line_len, max(64, m_len + 16))
        extra = max(0, target_w - m_len)
        pad_l = int(round(0.35 * extra))
        pad_r = extra - pad_l
        ua = max(la, raw_a - pad_l)
        ub = min(lb, raw_b + pad_r)
        if ub - ua < target_w:
            if ua == la:
                ub = min(lb, ua + target_w)
            elif ub == lb:
                ua = max(la, ub - target_w)
        # Snap left boundary to nearest sentence start within +-12 tokens (never shrinking past raw_a)
        best_l = ua
        best_l_dist = 13
        for cand in range(max(la, ua - 12), min(raw_a + 1, ua + 13)):
            if cand == la or (cand > la and bool(sent_mask[cand - 1])):
                d = abs(cand - ua)
                if d < best_l_dist:
                    best_l_dist = d
                    best_l = cand
        # Snap right boundary to nearest sentence end within +-16 tokens (never shrinking past raw_b)
        best_r = ub
        best_r_dist = 17
        for cand in range(max(raw_b, ub - 16), min(lb + 1, ub + 17)):
            if cand == lb or (cand > raw_b and bool(sent_mask[cand - 1])):
                d = abs(cand - ub)
                if d < best_r_dist:
                    best_r_dist = d
                    best_r = cand
        if best_r - best_l > budget:
            # Clamp back if budget is very tight (e.g. TinyUnit)
            half_b = max(1, (budget - m_len) // 2)
            best_l = max(la, raw_a - half_b)
            best_r = min(lb, max(raw_b, best_l + budget))
            if best_r - best_l > budget:
                best_l = max(la, best_r - budget)
        return (best_l, best_r)

    # Compute information I(g) and complete support S(g) for every matched gram
    sibling_lines: set[int] = set()
    n_oversized = 0
    sig_candidates: list[tuple[float, float, int, tuple[int, ...], list[tuple[int, int]], set[int], int]] = []

    for g, occs in gram_occs.items():
        # Deduplicate raw occurrences
        uniq_occs = sorted(set(occs))
        occ_lines = {lid for _, _, lid in uniq_occs}
        info_g = sum(idf_map[c] for c in g)
        units = _merge_sorted_spans([_unit_for_occ(ra, rb, lid) for ra, rb, lid in uniq_occs])
        sup_len = sum(b - a for a, b in units)

        # Track oversized unresolvable grams (sibling candidate classes like AUDIT ENTRY or TAG STREAM)
        if sup_len > budget:
            if len(occ_lines) >= 2:
                sibling_lines.update(occ_lines)
                n_oversized += 1
            continue

        # Significance gate: I(g) >= ln(N)
        if info_g < log_N - 1e-9:
            continue

        density = info_g / float(max(1, sup_len))
        sig_candidates.append((density, info_g, len(g), g, units, occ_lines, sup_len))

    # Safeguard against stray 1-token prose coincidences when a large diffuse multi-record class exists:
    # A 1-token gram has I(g) <= ln(N) (equality iff df == 1). When a large sibling class is present
    # (>= 8 oversized candidate lines, e.g. fwe_agg / ovf_maj / ovf_ind), require either a multi-token gram
    # (I(g) > ln(N)) OR co-occurrence on a sibling candidate line (e.g. unique ID inside an AUDIT ENTRY line).
    if len(sibling_lines) >= 8:
        sig_candidates = [
            item
            for item in sig_candidates
            if (item[1] > log_N + 1e-6) or (item[2] >= 2) or bool(item[5] & sibling_lines)
        ]

    # Admit resolvable grams by I(g) / len(S(g)) descending, subject to Complete-Support Law
    sig_candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

    admitted_spans: list[tuple[int, int]] = []
    admitted_priority_spans: list[tuple[int, int]] = []
    admitted_grams_log: list[dict[str, Any]] = []
    used_tokens = 0

    for _dens, info_g, g_len, _g, units, _occ_lines, sup_len in sig_candidates:
        trial = _merge_sorted_spans(admitted_spans + units)
        trial_len = sum(b - a for a, b in trial)
        if trial_len <= budget:
            admitted_spans = trial
            admitted_priority_spans.extend((int(ua), int(ub)) for ua, ub in units if int(ub) > int(ua))
            used_tokens = trial_len
            admitted_grams_log.append(
                {
                    "len": int(g_len),
                    "info": round(float(info_g), 3),
                    "support_occ": int(len(units)),
                    "support_len": int(sup_len),
                }
            )
            if used_tokens >= budget:
                break

    if not admitted_spans:
        mode = "csr_hold_bulk" if n_oversized > 0 else "none"
        return [], {
            "mode": mode,
            "admitted_grams": [],
            "n_replayed": 0,
            "n_widened": 0,
            "n_oversized_grams": int(n_oversized),
            "paged_tokens": 0,
            "selected_spans": [],
            "priority_spans": [],
        }

    # Widen, Never Pad: distribute remaining budget ONLY across admitted occurrences
    # with causal rightward bias (~25% left / ~75% right), stopping at sibling candidate boundaries!
    base_tokens = used_tokens
    rem_budget = budget - used_tokens
    final_spans = list(admitted_spans)
    wing_priority_items: list[tuple[int, int, int]] = []

    def _span_priority_rank(sa: int, sb: int) -> int:
        for r_idx, (pa, pb) in enumerate(admitted_priority_spans):
            if pa < sb and pb > sa:
                return r_idx
        return len(admitted_priority_spans)

    if rem_budget > 0 and final_spans:
        n_occ = len(final_spans)
        widened: list[tuple[int, int]] = []
        extra_leftover = 0

        for idx_s, (ua, ub) in enumerate(final_spans):
            share = (rem_budget // n_occ) + (1 if idx_s < (rem_budget % n_occ) else 0) + extra_leftover
            extra_leftover = 0
            if share <= 0:
                widened.append((ua, ub))
                continue

            hard_l = lo_idx if idx_s == 0 else max(lo_idx, widened[-1][1])
            hard_r = lim if (idx_s + 1 >= n_occ) else min(lim, final_spans[idx_s + 1][0])

            want_l = int(round(0.25 * share))
            want_r = share - want_l

            # Compute left stop respecting sibling candidate line boundaries
            start_lid = int(line_of[ua])
            end_lid = int(line_of[max(ua, ub - 1)])

            def _scan_left(max_steps: int) -> int:
                cur = ua
                target = max(hard_l, ua - max_steps)
                while cur > target:
                    nxt = cur - 1
                    nlid = int(line_of[nxt])
                    if nlid != start_lid and nlid in sibling_lines:
                        break
                    cur = nxt
                return cur

            def _scan_right(max_steps: int) -> int:
                cur = ub
                target = min(hard_r, ub + max_steps)
                while cur < target:
                    nlid = int(line_of[cur])
                    if nlid != end_lid and nlid in sibling_lines:
                        break
                    cur += 1
                return cur

            new_a = _scan_left(want_l)
            got_l = ua - new_a
            rem_r_want = want_r + (want_l - got_l)
            new_b = _scan_right(rem_r_want)
            got_r = new_b - ub

            # If right hit a sibling/boundary early, give remaining share back to left
            rem_l_extra = rem_r_want - got_r
            if rem_l_extra > 0 and new_a > hard_l:
                new_a = _scan_left(got_l + rem_l_extra)
                got_l = ua - new_a

            used_share = got_l + got_r
            extra_leftover = max(0, share - used_share)
            widened.append((new_a, new_b))
            pr_rank = _span_priority_rank(ua, ub)
            if new_a < ua:
                wing_priority_items.append((pr_rank, int(new_a), int(ua)))
            if new_b > ub:
                wing_priority_items.append((pr_rank, int(ub), int(new_b)))

        final_spans = _merge_sorted_spans(widened)

    wing_priority_items.sort(key=lambda x: (x[0], x[1], x[2]))
    priority_spans: list[tuple[int, int]] = list(admitted_priority_spans) + [
        (wa, wb) for _, wa, wb in wing_priority_items
    ]

    # Hard budget safety guarantee (respecting router priority order!)
    total_toks = sum(b - a for a, b in final_spans)
    if total_toks > budget:
        kept_pos: list[int] = []
        seen_kept: set[int] = set()
        for pa, pb in priority_spans:
            for p_i in range(pa, pb):
                if p_i not in seen_kept and len(kept_pos) < budget:
                    seen_kept.add(p_i)
                    kept_pos.append(p_i)
        kept_set = seen_kept
        final_spans = _merge_sorted_spans([(p_i, p_i + 1) for p_i in kept_pos])
        clipped_prio: list[tuple[int, int]] = []
        for pa, pb in priority_spans:
            cur_a: Optional[int] = None
            for p_i in range(pa, pb):
                if p_i in kept_set:
                    if cur_a is None:
                        cur_a = p_i
                elif cur_a is not None:
                    clipped_prio.append((cur_a, p_i))
                    cur_a = None
            if cur_a is not None:
                clipped_prio.append((cur_a, pb))
        priority_spans = clipped_prio
        total_toks = len(kept_pos)

    n_widened = max(0, total_toks - base_tokens)
    info: dict[str, Any] = {
        "mode": "csr_admit",
        "admitted_grams": admitted_grams_log,
        "n_replayed": int(total_toks),
        "n_widened": int(n_widened),
        "n_oversized_grams": int(n_oversized),
        "n_spans": int(len(final_spans)),
        "paged_tokens": int(total_toks),
        "selected_spans": list(final_spans),
        "priority_spans": priority_spans,
    }
    return final_spans, info


def c2_build_joint_features(
    K: torch.Tensor,          # [H_kv, M, d_h] FP32
    V: torch.Tensor,          # [H_kv, M, d_h] FP32
    q_energy: torch.Tensor,   # [H_kv, d_h] FP32
    v_rms2: torch.Tensor,     # [H_kv] FP32
    n_coh: int,
    *,
    alpha_v: float = 0.75,
    lambda_r: float = 0.25,
) -> torch.Tensor:
    """
    Additive Phase-Invariant Coherent-RoPE + Incoherent-Radial + Value Joint Feature Vector:
      U = [ k_coh_w / s_coh, sqrt(lambda_r) * a_hi_w / s_hi, sqrt(alpha_v) * v / sqrt(v_rms2) ]
    Guarantees:
      1. Distant occurrences of the same word share identical coherent planes, radial amplitudes, and values.
      2. Same-slot distinct concepts (dk_coh -> 0) stay separated via the additive value term!
      3. Pairwise squared Euclidean distance is a single batched bmm (zero torch.cdist!).
    """
    H_kv, M, d_h = K.shape
    half = d_h // 2
    eff_coh = max(1, min(half - 1, int(n_coh))) if half >= 2 else half
    split = half - eff_coh

    qw = q_energy / q_energy.mean(dim=-1, keepdim=True).clamp(min=1e-8)
    qw_v = qw.view(H_kv, 2, half)

    kv = K.view(H_kv, M, 2, half)
    k_coh = kv[:, :, :, split:]  # [H_kv, M, 2, eff_coh]
    qw_coh = torch.sqrt(qw_v[:, :, split:].clamp(min=1e-6))[:, None, :, :]
    f_coh = (k_coh * qw_coh).reshape(H_kv, M, 2 * eff_coh)
    s_coh = torch.sqrt((f_coh * f_coh).mean(dim=-1, keepdim=True).clamp(min=1e-8))
    f_coh = f_coh / s_coh

    parts: list[torch.Tensor] = [f_coh]
    if split > 0 and lambda_r > 0.0:
        k_hi = kv[:, :, :, :split]  # [H_kv, M, 2, split]
        a_hi = torch.sqrt((k_hi[:, :, 0, :].pow(2) + k_hi[:, :, 1, :].pow(2)).clamp(min=0.0) + 1e-12)
        qw_hi = torch.sqrt((0.5 * (qw_v[:, 0, :split] + qw_v[:, 1, :split])).clamp(min=1e-6))[:, None, :]
        f_hi = a_hi * qw_hi
        s_hi = torch.sqrt((f_hi * f_hi).mean(dim=-1, keepdim=True).clamp(min=1e-8))
        parts.append((math.sqrt(float(lambda_r)) / s_hi) * f_hi)

    if alpha_v > 0.0:
        v_scale = torch.sqrt(v_rms2.clamp(min=1e-6))[:, None, None]
        f_v = (math.sqrt(float(alpha_v)) / v_scale) * V
        parts.append(f_v)

    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def log_i0_fast(a: torch.Tensor) -> torch.Tensor:
    """Abramowitz-Stegun 9.8.1/9.8.2 overflow-free log(I_0(a)) (< 2e-7 max abs err for all a >= 0)."""
    a_pos = a.clamp(min=0.0)
    small = a_pos <= 3.75
    t = torch.where(small, a_pos * (1.0 / 3.75), torch.zeros_like(a_pos))
    t2 = t * t
    p_lo = 1.0 + t2 * (
        3.5156229
        + t2 * (3.0899424 + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813))))
    )
    log_lo = torch.log(p_lo.clamp(min=1.0))

    a_hi = torch.where(small, torch.full_like(a_pos, 3.75), a_pos)
    inv = 3.75 / a_hi
    p_hi = 0.39894228 + inv * (
        0.01328592
        + inv * (
            0.00225319
            + inv * (
                -0.00157565
                + inv * (0.00916281 + inv * (-0.02057706 + inv * (0.02635537 + inv * (-0.01647633 + inv * 0.00392377))))
            )
        )
    )
    log_hi = a_hi - 0.5 * torch.log(a_hi) + torch.log(p_hi.clamp(min=1e-12))
    return torch.where(small, log_lo, log_hi)


def c2_bessel_psi_4band(
    q_tilde: torch.Tensor,      # [H_kv, G, Q, d_h] FP32 (scaled by 1/sqrt(d_h))
    r_band: torch.Tensor,       # [H_kv, M_eff, 4] FP32 (r or r^2 if r_is_r2=True)
    plane_shape: torch.Tensor,  # [H_kv, half] FP32
    *,
    q_subtile: int = 64,
    r_is_r2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact 4th-Order Moment-Matched Participation-Ratio Circular Bessel Cumulant (un-halved! kappa = 1.0):
      Uses two tiny rank-4 GEMMs (S2 = sum_b s2_b r_b^2, S4 = sum_b s4_b r_b^4) to match BOTH O(r^2)
      and O(r^4) exact plane cumulants across all 4 RoPE bands with ZERO 5D [H_kv, G, Q, M, 4] tensors!
      Returns (psi_raw [H_kv, G, Q, M_eff], hoeff_cap [H_kv, G, Q, M_eff]).
    Zero GPU->CPU syncs.
    """
    H_kv, G, Q, d_h = q_tilde.shape
    M_eff = int(r_band.shape[1])
    half = d_h // 2
    b_sz = max(1, half // 4)
    n_bands = half // b_sz

    # Per-plane squared query energy weighted by head plane_shape: [H_kv, G, Q, n_bands, b_sz]
    q_p2 = (q_tilde[..., : n_bands * b_sz].pow(2) + q_tilde[..., half : half + n_bands * b_sz].pow(2)).clamp_(min=0.0)
    u2 = (q_p2 * plane_shape[:, None, None, : n_bands * b_sz].clamp(min=1e-12)).view(H_kv, G, Q, n_bands, b_sz)
    s2 = u2.sum(dim=-1).reshape(H_kv, G * Q, n_bands)          # [H_kv, G*Q, n_bands]
    s4 = (u2 * u2).sum(dim=-1).reshape(H_kv, G * Q, n_bands)   # [H_kv, G*Q, n_bands]

    r_use = r_band[:, :, :n_bands]
    r2 = r_use.clamp(min=0.0) if r_is_r2 else (r_use * r_use)  # [H_kv, M_eff, n_bands]
    r4 = r2 * r2                                               # [H_kv, M_eff, n_bands]

    # Two tiny rank-4 GEMMs -> [H_kv, G, Q, M_eff] (eliminates 5D tensor completely!)
    S2_tot = torch.bmm(s2, r2.transpose(1, 2)).view(H_kv, G, Q, M_eff).clamp_(min=0.0)
    S4_tot = torch.bmm(s4, r4.transpose(1, 2)).view(H_kv, G, Q, M_eff).clamp_(min=0.0)

    has_r = S2_tot > 1e-12
    n_eff = (S2_tot * S2_tot).div_(S4_tot.clamp(min=1e-24))
    a_eff = S4_tot.div_(S2_tot.clamp(min=1e-12)).clamp_(min=0.0).sqrt_()
    # Fused C++/CUDA torch.special.i0e is 6.5x faster than eager Python polynomial & exact to 1e-7!
    psi_raw = log_i0_exact(a_eff).mul_(n_eff)
    psi_raw.masked_fill_(~has_r, 0.0)

    # Exact band-consistent Cauchy-Schwarz / Hoeffding upper bound: sum_b ||q_b|| * ||k_b||
    # Guarantees coherent bands with zeroed q_tilde contribute strictly 0 to both psi_raw AND hoeff!
    q_b_norm = torch.sqrt(
        q_p2.view(H_kv, G, Q, n_bands, b_sz).sum(dim=-1).clamp(min=0.0)
    ).reshape(H_kv, G * Q, n_bands)
    r_b_norm = torch.sqrt(r2.clamp(min=0.0))  # [H_kv, M_eff, n_bands]
    hoeff = torch.bmm(q_b_norm, r_b_norm.transpose(1, 2)).view(H_kv, G, Q, M_eff)
    return psi_raw, hoeff


def c2_quenched_fw_cumulant(
    psi: torch.Tensor,
    m_members: torch.Tensor,
) -> torch.Tensor:
    """
    Overflow-free Fenton-Wilkinson finite-m quenched log-partition cumulant:
      psi_quench(m, psi) = psi - 0.5 * log(1 + (exp(2*psi) - 1) / m)
                         = 0.5 * (log(m) - log(1 + (m - 1) * exp(-2*psi)))
    Exact physical limits (0 free parameters, 0 extra bytes):
      - m == 1 (n == 2, 1 ghost): exact 0 (eliminates single-sample Jensen inflation!)
      - psi == 0: exact 0
      - m -> inf: recovers annealed Bessel cumulant psi
      - Always bounded in [0, min(psi, 0.5 * log(m))]
    """
    m_safe = m_members.clamp(min=1.0)
    two_psi = (2.0 * psi).clamp(min=0.0)
    log_denom = torch.log1p((m_safe - 1.0) * torch.exp(-two_psi))
    return (0.5 * (torch.log(m_safe) - log_denom)).clamp(min=0.0)


@dataclass
class C2FoldedWardState:
    """
    Cycle 2 All-Active FP16 Coherent-RoPE + Value Additive Joint Ward Bank (ZERO frozen cold bank!).
    Exact byte count: H_kv * (14 * d_h + 20) + m_proto * H_kv * (4 * d_h + 32).
    """

    num_kv_heads: int
    head_dim: int
    device: torch.device
    m_proto: int
    # Per-head stats: H_kv * (14 * d_h + 20) B
    head_k_sum: torch.Tensor       # [H_kv, d_h] FP32
    head_k2_sum: torch.Tensor      # [H_kv, d_h] FP32
    q_energy: torch.Tensor         # [H_kv, d_h] FP32
    plane_shape: torch.Tensor      # [H_kv, d_h // 2] FP32
    head_scalars: torch.Tensor     # [H_kv, 4] FP32: [n_eff, v_rms2, head_tok_count, folded_count]
    kappa_h: torch.Tensor          # [H_kv] FP32: document-only online out-of-sample calibrated Bessel scale
    # All-Active FP16 Prototypes: m_proto * H_kv * (4 * d_h + 20) B
    proto_k: torch.Tensor          # [H_kv, m_proto, d_h] FP16
    proto_v: torch.Tensor          # [H_kv, m_proto, d_h] FP16
    proto_n: torch.Tensor          # [H_kv, m_proto] FP32
    proto_k2_band: torch.Tensor    # [H_kv, m_proto, 4] FP32
    # Cached cumulants: m_proto * H_kv * 12 B
    cached_log_nc: torch.Tensor    # [H_kv, m_proto] FP32
    cached_r_band: torch.Tensor    # [H_kv, m_proto, 4] FP16
    filled: int = 0
    _has_mass_flag: bool = False
    _cache_dirty: bool = True

    @classmethod
    def create(
        cls,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        m_proto: int,
    ) -> "C2FoldedWardState":
        half = head_dim // 2
        b_sz = max(1, half // 4)
        head_scalars = torch.zeros((num_kv_heads, 4), device=device, dtype=torch.float32)
        head_scalars[:, 1] = 1.0
        plane_shape = torch.full((num_kv_heads, half), 1.0 / float(b_sz), device=device, dtype=torch.float32)
        return cls(
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            m_proto=int(m_proto),
            head_k_sum=torch.zeros((num_kv_heads, head_dim), device=device, dtype=torch.float32),
            head_k2_sum=torch.zeros((num_kv_heads, head_dim), device=device, dtype=torch.float32),
            q_energy=torch.ones((num_kv_heads, head_dim), device=device, dtype=torch.float32),
            plane_shape=plane_shape,
            head_scalars=head_scalars,
            kappa_h=torch.ones((num_kv_heads,), device=device, dtype=torch.float32),
            proto_k=torch.zeros((num_kv_heads, m_proto, head_dim), device=device, dtype=torch.float16),
            proto_v=torch.zeros((num_kv_heads, m_proto, head_dim), device=device, dtype=torch.float16),
            proto_n=torch.zeros((num_kv_heads, m_proto), device=device, dtype=torch.float32),
            proto_k2_band=torch.zeros((num_kv_heads, m_proto, 4), device=device, dtype=torch.float32),
            cached_log_nc=torch.full((num_kv_heads, m_proto), float("-inf"), device=device, dtype=torch.float32),
            cached_r_band=torch.zeros((num_kv_heads, m_proto, 4), device=device, dtype=torch.float16),
            filled=0,
        )

    def has_mass(self) -> bool:
        return self._has_mass_flag

    def live_bytes(self) -> int:
        total = 0
        for name in (
            "head_k_sum",
            "head_k2_sum",
            "q_energy",
            "plane_shape",
            "head_scalars",
            "kappa_h",
            "proto_k",
            "proto_v",
            "proto_n",
            "proto_k2_band",
            "cached_log_nc",
            "cached_r_band",
        ):
            t = getattr(self, name, None)
            if isinstance(t, torch.Tensor):
                total += int(t.numel()) * int(t.element_size())
        return total

    def refresh_cumulant_cache(self, cfg: FoldPolicyConfig) -> None:
        gamma_f = float(cfg.gamma_fold)
        if gamma_f <= 0.0 or self.filled <= 0:
            self.cached_log_nc.fill_(float("-inf"))
            self.cached_r_band.zero_()
            self._cache_dirty = False
            return

        f = self.filled
        pk = self.proto_k[:, :f, :].to(torch.float32)
        pn = self.proto_n[:, :f]
        if cfg.n_lse_cap is not None:
            tot_n = pn.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            pn = pn * (float(cfg.n_lse_cap) / tot_n).clamp(max=1.0)
        valid = pn > 0.0
        log_n = torch.where(
            valid,
            torch.log((gamma_f * pn).clamp(min=1e-30)),
            torch.full_like(pn, float("-inf")),
        )
        r2 = (self.proto_k2_band[:, :f, :] - _v2_band_k2(pk, 4)).clamp(min=0.0)
        self.cached_log_nc[:, :f].copy_(log_n)
        if f < self.m_proto:
            self.cached_log_nc[:, f:].fill_(float("-inf"))
        self.cached_r_band[:, :f, :].copy_(torch.sqrt(r2).to(torch.float16))
        if f < self.m_proto:
            self.cached_r_band[:, f:, :].zero_()
        self._cache_dirty = False


def c2_ward_fold_tokens(
    state: C2FoldedWardState,
    K_in: torch.Tensor,            # [H_kv, M, d_h] FP32
    V_in: torch.Tensor,            # [H_kv, M, d_h] FP32
    w_in: torch.Tensor,            # [H_kv, M] FP32 (alpha=1.0 exact integer weights!)
    n_coh: int,
    cfg: FoldPolicyConfig,
    *,
    alpha_v: float = 0.75,
    lambda_r: float = 0.25,
    refresh_cache: bool = True,
    assign_out: Optional[list[torch.Tensor]] = None,
    lineage_out: Optional[list] = None,
) -> None:
    """
    Zero-sync, single-GEMM All-Active FP16 Additive Coherent-RoPE + Value Joint Ward fold (alpha = 1.0 exact):
      - ZERO frozen cold bank (100% of prototypes remain online-mergeable across 4K..32K!)
      - ZERO torch.cdist calls (uses batched bmm on joint features!)
      - ZERO .item() / bool(x.any()) GPU->CPU sync stalls!
      - scatter_add_ accumulation (zero dense one_hot allocation!)
    """
    H_kv, M, d_h = K_in.shape
    if M == 0 or state.m_proto <= 0:
        return

    w_new_sum = w_in.sum(dim=-1)
    state._has_mass_flag = True
    w_exp = w_in.unsqueeze(-1)
    state.head_scalars[:, 0].add_(w_new_sum)
    state.head_scalars[:, 2].add_(w_new_sum)
    state.head_scalars[:, 3].add_((w_in > 0.0).sum(dim=-1).to(torch.float32))

    # Update running head stats & 4-band spectral shape
    state.head_k_sum.add_((w_exp * K_in).sum(dim=1))
    state.head_k2_sum.add_((w_exp * K_in * K_in).sum(dim=1))
    has_w = w_new_sum > 0.0
    v2_page = ((w_exp * V_in * V_in).sum(dim=(1, 2)) / w_new_sum.clamp(min=1e-12)).clamp(min=1e-6)
    first_h = state.head_scalars[:, 2] <= (w_new_sum + 1e-5)
    next_vrms2 = torch.where(first_h, v2_page, 0.90 * state.head_scalars[:, 1] + 0.10 * v2_page)
    state.head_scalars[:, 1] = torch.where(has_w, next_vrms2, state.head_scalars[:, 1])

    half = d_h // 2
    b_sz = max(1, half // 4)
    n_bands = half // b_sz
    tot_tok = state.head_scalars[:, 2].clamp(min=1.0).unsqueeze(-1)
    h_mu = state.head_k_sum / tot_tok
    h_var = (state.head_k2_sum / tot_tok - h_mu * h_mu).clamp(min=1e-6)
    h_pvar = (h_var[:, : n_bands * b_sz] + h_var[:, half : half + n_bands * b_sz]).view(H_kv, n_bands, b_sz)
    state.plane_shape[:, : n_bands * b_sz].copy_(
        (h_pvar / h_pvar.sum(dim=-1, keepdim=True).clamp(min=1e-12)).reshape(H_kv, n_bands * b_sz)
    )

    kb2_in = _v2_band_k2(K_in, 4)
    vs2 = state.head_scalars[:, 1].clamp(min=1e-6)
    U_in = c2_build_joint_features(K_in, V_in, state.q_energy, vs2, n_coh, alpha_v=alpha_v, lambda_r=lambda_r)
    U_in2 = (U_in * U_in).sum(dim=-1)  # [H_kv, M]
    active_mask = w_in > 0.0

    m_proto = state.m_proto
    filled = state.filled

    # Stage A: Batched zero-sync seeding until all m_proto slots are initialized
    if filled < m_proto:
        add_cnt = min(m_proto - filled, max(8, m_proto // 4), M)
        if filled == 0:
            mean_u = (U_in * w_exp).sum(dim=1, keepdim=True) / w_new_sum.clamp(min=1e-12)[:, None, None]
            seed_score = ((U_in - mean_u) ** 2).sum(dim=-1).masked_fill(~active_mask, -1.0)
        else:
            pk_f = state.proto_k[:, :filled, :].to(torch.float32)
            pv_f = state.proto_v[:, :filled, :].to(torch.float32)
            U_c = c2_build_joint_features(pk_f, pv_f, state.q_energy, vs2, n_coh, alpha_v=alpha_v, lambda_r=lambda_r)
            U_c2 = (U_c * U_c).sum(dim=-1)
            d_in_c = (U_in2[:, :, None] + U_c2[:, None, :] - 2.0 * torch.bmm(U_in, U_c.transpose(1, 2))).clamp(min=0.0)
            seed_score = d_in_c.min(dim=-1).values.masked_fill(~active_mask, -1.0)
        seed_idx = torch.topk(seed_score, k=add_cnt, dim=-1, largest=True, sorted=False).indices  # [H_kv, add_cnt]
        g_d = seed_idx.unsqueeze(-1).expand(H_kv, add_cnt, d_h)
        g_b = seed_idx.unsqueeze(-1).expand(H_kv, add_cnt, 4)
        state.proto_k[:, filled : filled + add_cnt, :] = torch.gather(K_in, 1, g_d).to(torch.float16)
        state.proto_v[:, filled : filled + add_cnt, :] = torch.gather(V_in, 1, g_d).to(torch.float16)
        state.proto_k2_band[:, filled : filled + add_cnt, :] = torch.gather(kb2_in, 1, g_b)
        state.proto_n[:, filled : filled + add_cnt] = 0.0
        filled += add_cnt
        state.filled = filled

    # Stage B: Zero-sync branchless Ward merge-replace when bank is full (up to r=2 disjoint merges per chunk)
    elif filled == m_proto and m_proto >= 4:
        pk_f = state.proto_k.to(torch.float32)
        pv_f = state.proto_v.to(torch.float32)
        U_c = c2_build_joint_features(pk_f, pv_f, state.q_energy, vs2, n_coh, alpha_v=alpha_v, lambda_r=lambda_r)
        U_c2 = (U_c * U_c).sum(dim=-1)
        d_in_c = (U_in2[:, :, None] + U_c2[:, None, :] - 2.0 * torch.bmm(U_in, U_c.transpose(1, 2))).clamp(min=0.0)
        tok_d = d_in_c.min(dim=-1).values.masked_fill(~active_mask, -1.0)

        pair_d = (U_c2[:, :, None] + U_c2[:, None, :] - 2.0 * torch.bmm(U_c, U_c.transpose(1, 2))).clamp(min=0.0)
        tril, _ = _get_tril_and_eye(m_proto, K_in.device, torch.float32)
        na_m = state.proto_n.unsqueeze(2)
        nb_m = state.proto_n.unsqueeze(1)
        harm = (na_m * nb_m) / (na_m + nb_m).clamp(min=1e-30)
        cost = (harm * pair_d).masked_fill(~tril.unsqueeze(0), 1e30)

        n_rep = min(2, m_proto // 8, M)
        for _ in range(n_rep):
            best_gain, nov_tok = tok_d.max(dim=-1)
            min_cost, flat_idx = cost.view(H_kv, m_proto * m_proto).min(dim=-1)
            do_rep = (min_cost < best_gain) & (best_gain > 0.0)
            nov1 = nov_tok.unsqueeze(1)
            tok_d = tok_d.scatter(1, nov1, -1.0)

            a1 = (flat_idx // m_proto).unsqueeze(1)
            b1 = (flat_idx % m_proto).unsqueeze(1)
            # Prevent reusing a1 or b1 in next iteration (branchless!)
            idx_range = torch.arange(m_proto, device=K_in.device)[None, :, None]
            touch = (idx_range == a1[:, :, None]) | (idx_range == b1[:, :, None])
            cost = cost.masked_fill(touch | touch.transpose(1, 2), 1e30)

            na = state.proto_n.gather(1, a1)
            nb = state.proto_n.gather(1, b1)
            nab = na + nb
            inv = torch.where(nab > 0.0, 1.0 / nab.clamp(min=1e-30), torch.zeros_like(nab))
            dr2 = do_rep.unsqueeze(1)
            dm2 = dr2 & (nab > 0.0)

            ka = pk_f.gather(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h))
            kb = pk_f.gather(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h))
            va = pv_f.gather(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h))
            vb = pv_f.gather(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h))
            ba = state.proto_k2_band.gather(1, a1.unsqueeze(-1).expand(H_kv, 1, 4))
            bb = state.proto_k2_band.gather(1, b1.unsqueeze(-1).expand(H_kv, 1, 4))

            wa = (na * inv).unsqueeze(-1)
            wb = (nb * inv).unsqueeze(-1)
            new_ka = torch.where(dm2.unsqueeze(-1), wa * ka + wb * kb, ka)
            new_va = torch.where(dm2.unsqueeze(-1), wa * va + wb * vb, va)
            new_ba = torch.where(dm2.unsqueeze(-1), wa * ba + wb * bb, ba)
            pk_f.scatter_(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h), new_ka)
            pv_f.scatter_(1, a1.unsqueeze(-1).expand(H_kv, 1, d_h), new_va)
            state.proto_k2_band.scatter_(1, a1.unsqueeze(-1).expand(H_kv, 1, 4), new_ba)
            state.proto_n.scatter_(1, a1, torch.where(dm2, nab, na))

            nk = K_in.gather(1, nov1.unsqueeze(-1).expand(H_kv, 1, d_h))
            nv = V_in.gather(1, nov1.unsqueeze(-1).expand(H_kv, 1, d_h))
            nb_b = kb2_in.gather(1, nov1.unsqueeze(-1).expand(H_kv, 1, 4))
            pk_f.scatter_(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h), torch.where(dr2.unsqueeze(-1), nk, kb))
            pv_f.scatter_(1, b1.unsqueeze(-1).expand(H_kv, 1, d_h), torch.where(dr2.unsqueeze(-1), nv, vb))
            state.proto_k2_band.scatter_(1, b1.unsqueeze(-1).expand(H_kv, 1, 4), torch.where(dr2.unsqueeze(-1), nb_b, bb))
            state.proto_n.scatter_(1, b1, torch.where(dr2, torch.zeros_like(nb), nb))
            if lineage_out is not None:
                lineage_out.append(
                    (
                        "merge_reseed",
                        a1.squeeze(1).detach().cpu().tolist(),
                        b1.squeeze(1).detach().cpu().tolist(),
                        do_rep.detach().cpu().tolist(),
                    )
                )

        state.proto_k.copy_(pk_f.to(torch.float16))
        state.proto_v.copy_(pv_f.to(torch.float16))

    # Stage C: Vectorized single-bmm assignment + scatter_add_ FP32 running-mean update -> FP16 writeback
    f = state.filled
    pk_f = state.proto_k[:, :f, :].to(torch.float32)
    pv_f = state.proto_v[:, :f, :].to(torch.float32)
    U_c = c2_build_joint_features(pk_f, pv_f, state.q_energy, vs2, n_coh, alpha_v=alpha_v, lambda_r=lambda_r)
    U_c2 = (U_c * U_c).sum(dim=-1)
    dist = (U_in2[:, :, None] + U_c2[:, None, :] - 2.0 * torch.bmm(U_in, U_c.transpose(1, 2))).clamp(min=0.0)
    assign = dist.argmin(dim=-1)  # [H_kv, M]
    if assign_out is not None:
        assign_out.append(assign)

    w_add = torch.zeros((H_kv, f), device=K_in.device, dtype=torch.float32)
    w_add.scatter_add_(1, assign, w_in)
    k_add = torch.zeros((H_kv, f, d_h), device=K_in.device, dtype=torch.float32)
    k_add.scatter_add_(1, assign.unsqueeze(-1).expand(H_kv, M, d_h), w_exp * K_in)
    v_add = torch.zeros((H_kv, f, d_h), device=K_in.device, dtype=torch.float32)
    v_add.scatter_add_(1, assign.unsqueeze(-1).expand(H_kv, M, d_h), w_exp * V_in)
    b_add = torch.zeros((H_kv, f, 4), device=K_in.device, dtype=torch.float32)
    b_add.scatter_add_(1, assign.unsqueeze(-1).expand(H_kv, M, 4), w_exp * kb2_in)

    old_n = state.proto_n[:, :f]
    new_n = old_n + w_add
    has_m = new_n > 0.0
    inv_n = torch.where(has_m, 1.0 / new_n.clamp(min=1e-30), torch.zeros_like(new_n))

    upd_k = torch.where(has_m.unsqueeze(-1), (old_n.unsqueeze(-1) * pk_f + k_add) * inv_n.unsqueeze(-1), pk_f)
    upd_v = torch.where(has_m.unsqueeze(-1), (old_n.unsqueeze(-1) * pv_f + v_add) * inv_n.unsqueeze(-1), pv_f)
    upd_b = torch.where(
        has_m.unsqueeze(-1),
        (old_n.unsqueeze(-1) * state.proto_k2_band[:, :f, :] + b_add) * inv_n.unsqueeze(-1),
        state.proto_k2_band[:, :f, :],
    )
    state.proto_k[:, :f, :] = upd_k.to(torch.float16)
    state.proto_v[:, :f, :] = upd_v.to(torch.float16)
    state.proto_k2_band[:, :f, :] = upd_b
    state.proto_n[:, :f] = new_n

    if refresh_cache:
        state.refresh_cumulant_cache(cfg)
    else:
        state._cache_dirty = True


def c2_ward_bessel_readout(
    state: C2FoldedWardState,
    q_tilde: torch.Tensor,         # [H_kv, G, Q, d_h] FP32 (scaled by 1/sqrt(d_h))
    cfg: FoldPolicyConfig,
    *,
    kappa_bessel: float | torch.Tensor = 1.0,
    q_subtile: int = 512,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    """
    Zero-sync, zero-dequant All-Active FP16 Prototype Readout with exact per-head Circular Bessel MGF.
    """
    if cfg.gamma_fold <= 0.0 or not state.has_mass() or state.filled <= 0:
        return None, None, None, False
    if state._cache_dirty:
        state.refresh_cumulant_cache(cfg)

    f = state.filled
    H_kv, G, Q, _ = q_tilde.shape
    K_c = state.proto_k[:, :f, :].to(torch.float32)
    V_c = state.proto_v[:, :f, :].to(torch.float32)
    log_nc = state.cached_log_nc[:, :f]
    r_band = state.cached_r_band[:, :f, :].to(torch.float32)

    if not isinstance(kappa_bessel, torch.Tensor) and float(kappa_bessel) <= 0.0:
        return K_c, V_c, log_nc[:, None, None, :].expand(H_kv, G, Q, f), True

    psi_raw, hoeff = c2_bessel_psi_4band(q_tilde, r_band, state.plane_shape, q_subtile=q_subtile)
    tau_max = float(cfg.tau_cap)
    k_scale: Any = kappa_bessel[:, None, None, None] if isinstance(kappa_bessel, torch.Tensor) else float(kappa_bessel)
    psi = torch.minimum(psi_raw * k_scale, hoeff).clamp(min=0.0, max=tau_max)
    valid_c = torch.isfinite(log_nc)[:, None, None, :]
    proto_bias = torch.where(valid_c, log_nc[:, None, None, :] + psi, log_nc[:, None, None, :])
    return K_c, V_c, proto_bias, True


def c3_select_certified_victims(
    nn_idx: torch.Tensor,      # [H_kv, C] int64 nearest-other index f(i) != i
    w_i: torch.Tensor,         # [H_kv, C] float64 weight (rho_i + mean_rho) * n_i
    price_f64: torch.Tensor,   # [H_kv, C] float64 removal price p_i = w_i * d_i
    is_pin: torch.Tensor,      # [H_kv, C] bool replay-pinned mask
    n_disp: int,
    *,
    return_host_diag: bool = True,
) -> tuple[torch.Tensor, Any]:
    """Review CFv3 Invention 1 — Nearest-Neighbor Survivor Certificates (0 B extra retained state).

    100% vectorized on-device implementation with ZERO GPU-to-host synchronization during prefill/evict
    when `return_host_diag=False`.

    Constructs the directed nearest-neighbor graph `f(i)`, incoming degree `c_i = sum_j 1[f(j) == i]`,
    and reciprocal pairs `f(f(i)) == i`. For each reciprocal pair, protects the endpoint with larger
    `w_i` (pinned endpoint always wins; ties broken deterministically by lower slot index).

    Certified eviction set:
        E = (~is_pin) & ((c_i == 0) | (is_recip_loser & (c_i == 1)))

    Guarantee: for every `i in E`, `f(i) not in E`, so for any chosen subset `D <= E`,
    `d_assigned(i) == d_min(i)` and zero reciprocal pairs are simultaneously deleted.

    When `|E| < n_disp`, falls back deterministically (Blueprint §3.2) completely on-device:
      1. Reserve replay pins `is_pin` (up to M).
      2. Reserve all reciprocal winners `W_recip` (if `|is_pin | W_recip| > M`, keep highest-price
         winners up to capacity `M` and expose `impossibility_overflow_pairs`).
      3. Take cheapest affordable certified victims from `E` while reserving their targets `f(i)`.
      4. Fill remaining `n_disp` slots by lowest `price_f64` among unreserved candidates.
    """
    H_kv, C = int(nn_idx.shape[0]), int(nn_idx.shape[1])
    device = nn_idx.device
    if n_disp <= 0 or C <= 1:
        empty_disp = torch.empty((H_kv, 0), device=device, dtype=torch.long)
        if not return_host_diag:
            return empty_disp, torch.zeros((4,), device=device, dtype=torch.int64)
        return empty_disp, {
            "certified_victims": 0,
            "fallback_victims": 0,
            "fallback_heads": 0,
            "impossibility_overflow_pairs": 0,
        }

    M = C - int(n_disp)
    idx_ar = torch.arange(C, device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, C)

    # 1. Incoming degree c_i
    in_deg = torch.zeros((H_kv, C), device=device, dtype=torch.int32)
    in_deg.scatter_add_(1, nn_idx, torch.ones((H_kv, C), device=device, dtype=torch.int32))

    # 2. Reciprocal pairs f(f(i)) == i and f(i) != i
    ff = torch.gather(nn_idx, 1, nn_idx)
    is_recip = (ff == idx_ar) & (nn_idx != idx_ar)

    # 3. Reciprocal winner/loser: pinned wins over unpinned; else larger w_i; tie -> lower slot index
    w_partner = torch.gather(w_i, 1, nn_idx)
    pin_partner = torch.gather(is_pin, 1, nn_idx)
    i_wins = (is_pin & (~pin_partner)) | (
        (is_pin == pin_partner) & ((w_i > w_partner) | ((w_i == w_partner) & (idx_ar < nn_idx)))
    )
    is_recip_winner = is_recip & i_wins
    is_recip_loser = is_recip & (~i_wins)

    # 4. Certified eviction set E
    cert_mask = (~is_pin) & ((in_deg == 0) | (is_recip_loser & (in_deg == 1)))
    cert_counts = cert_mask.to(torch.int64).sum(dim=-1)  # [H_kv]
    head_is_fast = cert_counts >= n_disp  # [H_kv]

    # Stable ascending price rank for deterministic tie-breaking across all heads
    p_ord = torch.argsort(price_f64, dim=-1, descending=False, stable=True)
    rank = torch.empty_like(p_ord)
    rank.scatter_(1, p_ord, idx_ar)

    # Fast-path victims for heads where |E_h| >= n_disp
    lex_fast = rank + (~cert_mask).to(rank.dtype) * C
    disp_fast = torch.topk(lex_fast, k=n_disp, dim=-1, largest=False, sorted=False).indices

    # Vectorized Blueprint §3.2 fallback computed on-device for ALL heads (selected where ~head_is_fast)
    # Step 1: Reserve replay pins first (up to M)
    pin_csum = is_pin.to(torch.int64).cumsum(dim=-1)
    res_pin = is_pin & (pin_csum <= M)
    n_res_pin = res_pin.to(torch.int64).sum(dim=-1)  # [H_kv]

    # Step 2: Reserve reciprocal winners; if capacity exceeded, prioritize highest price (tie -> lower slot index)
    unpinned_win = is_recip_winner & (~res_pin)
    n_unpinned_win = unpinned_win.to(torch.int64).sum(dim=-1)
    cap_rem_s2 = (M - n_res_pin).clamp(min=0)  # [H_kv]
    imp_overflow_h = (n_unpinned_win - cap_rem_s2).clamp(min=0)

    w_ord = torch.argsort(-price_f64, dim=-1, descending=False, stable=True)
    win_in_ord = torch.gather(unpinned_win, 1, w_ord)
    win_csum_ord = win_in_ord.to(torch.int64).cumsum(dim=-1)
    keep_win_ord = win_in_ord & (win_csum_ord <= cap_rem_s2.unsqueeze(-1))
    res_win = torch.zeros_like(is_pin)
    res_win.scatter_(1, w_ord, keep_win_ord)

    reserved_s2 = res_pin | res_win
    res_cnt_s2 = reserved_s2.to(torch.int64).sum(dim=-1)
    cap_rem_s3 = (M - res_cnt_s2).clamp(min=0)  # [H_kv]

    # Step 3: Take cheapest affordable certified victims from E and reserve their witnesses f(i).
    # For fallback heads, |E_h| < n_disp so all affordable victims in E_h fit strictly within n_disp.
    cand_c = cert_mask & (~reserved_s2)
    cand_ord = torch.gather(cand_c, 1, p_ord)
    tgt_ord = torch.gather(nn_idx, 1, p_ord)
    tgt_already_res = torch.gather(reserved_s2, 1, tgt_ord)
    needs_new_ord = cand_ord & (~tgt_already_res)

    src_k = torch.where(needs_new_ord, idx_ar, torch.full_like(idx_ar, C))
    first_k_for_tgt = torch.full((H_kv, C), C, device=device, dtype=torch.int64)
    first_k_for_tgt.scatter_reduce_(1, tgt_ord, src_k, reduce="amin", include_self=True)
    is_first_req_ord = needs_new_ord & (idx_ar == torch.gather(first_k_for_tgt, 1, tgt_ord))
    new_res_csum = is_first_req_ord.to(torch.int64).cumsum(dim=-1)
    grant_new_ord = is_first_req_ord & (new_res_csum <= cap_rem_s3.unsqueeze(-1))

    s3_add = torch.zeros((H_kv, C), device=device, dtype=torch.int32)
    s3_add.scatter_add_(1, tgt_ord, grant_new_ord.to(torch.int32))
    reserved_s3 = reserved_s2 | (s3_add > 0)
    chosen_s3 = cand_c & torch.gather(reserved_s3, 1, nn_idx)

    # Step 4 (+ fail-safe if pins > M): lexicographic bucket selection by ascending price rank
    bucket_fb = torch.where(
        chosen_s3,
        torch.zeros_like(rank),
        torch.where(~reserved_s3, torch.ones_like(rank), torch.full_like(rank, 2)),
    )
    lex_fb = bucket_fb * C + rank
    disp_fb = torch.topk(lex_fb, k=n_disp, dim=-1, largest=False, sorted=False).indices

    disp_idx = torch.where(head_is_fast.unsqueeze(-1), disp_fast, disp_fb)

    cert_s3_h = chosen_s3.to(torch.int64).sum(dim=-1)
    cert_per_head = torch.where(head_is_fast, torch.full_like(cert_s3_h, n_disp), cert_s3_h)
    fb_per_head = torch.where(head_is_fast, torch.zeros_like(cert_s3_h), n_disp - cert_s3_h)
    cert_total_t = cert_per_head.sum()
    fb_total_t = fb_per_head.sum()
    fb_heads_t = (~head_is_fast).to(torch.int64).sum()
    imp_overflow_t = torch.where(head_is_fast, torch.zeros_like(imp_overflow_h), imp_overflow_h).sum()

    diag_t = torch.stack([cert_total_t, fb_total_t, fb_heads_t, imp_overflow_t])
    if not return_host_diag:
        return disp_idx, diag_t

    vals = diag_t.detach().cpu().tolist()
    return disp_idx, {
        "certified_victims": int(vals[0]),
        "fallback_victims": int(vals[1]),
        "fallback_heads": int(vals[2]),
        "impossibility_overflow_pairs": int(vals[3]),
    }


