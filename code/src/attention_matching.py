"""Strict-byte Attention Matching fitting engine (arXiv:2602.16284v2 §§3.1-3.3, Appendix C.2).

Implements:
  - Single-allocation 8-byte-aligned reusable fitting arena `AttentionMatchingArena`
    with exact physical byte size `A'(c, r) = A(c, r) + align8(4r)` (or legacy `A(c, r)`)
    shared across all layers and KV heads.
  - Deterministic stratified reference query sampling `r = min(T_ref*G, 2*C)`.
  - Streaming online-softmax teacher target accumulation (`row_max` in FP32, `logZ_i` in FP64,
    `Y_i` in FP32) with full-body attention per reference query and zero cross-tile projection
    allocations when using tiled K/V callbacks.
  - Streaming RMS top-C key selection (`sum_i exp(2 * (l_ij - logZ_i))`) with deterministic
    earliest-position tie-breaking and chronological ordering.
  - Per-row logit-shifted bounded least-squares mass fit (`A_ij = exp(l_{i,S_j} - s_i)`,
    `b_i = exp(logZ_i - s_i)`, rank-aware warm start + box `[exp(-3), exp(3)]` + 2 PG steps)
    matching the authors' HighestAttnKeys implementation, plus legacy global-shift / unbounded
    NNLS modes for causal 1-factor ablations and unit tests.
  - Streaming thin-QR value least-squares fit (`argmin ||X V_c - Y||_F`) with rank-revealing
    minimum-norm solve (`rcond=0.01` for BF16/FP16, `1e-12` for FP64) and effective-rank reporting.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch

from .config import attention_matching_arena_bytes


def _align8(x: int) -> int:
    return ((int(x) + 7) // 8) * 8


class AttentionMatchingArena:
    """Single-allocation 8-byte-aligned reusable fitting arena for one KV head.

    All working buffers are carved as typed views from a single compact `uint8`
    slab of exact size `A'(c, r)` (when `include_row_max=True`) or `A(c, r)` bytes
    so physical backing storage equals the ledger formula to the exact byte and
    survives cleanly across fit tiles with zero hidden buffers.
    """

    def __init__(
        self,
        capacity: int,
        max_ref_queries: int,
        head_dim: int,
        kv_dtype: torch.dtype,
        device: torch.device | str,
        *,
        include_row_max: bool = True,
    ) -> None:
        self.capacity = int(capacity)
        self.max_ref_queries = int(max_ref_queries)
        self.head_dim = int(head_dim)
        self.kv_dtype = kv_dtype
        self.kv_dtype_bytes = int(torch.empty((), dtype=kv_dtype).element_size())
        self.device = torch.device(device)
        self.include_row_max = bool(include_row_max)

        c = self.capacity
        r = self.max_ref_queries
        D = self.head_dim
        s = self.kv_dtype_bytes

        total_bytes = attention_matching_arena_bytes(c, r, D, s, include_row_max=self.include_row_max)
        self.slab = torch.zeros((total_bytes,), dtype=torch.uint8, device=self.device)

        off = 0

        def _alloc_view(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            nonlocal off
            numel = 1
            for dim in shape:
                numel *= int(dim)
            raw = numel * int(torch.empty((), dtype=dtype).element_size())
            view = self.slab[off : off + raw].view(dtype).view(shape)
            off += _align8(raw)
            return view

        self.q_ref = _alloc_view((r, D), kv_dtype)
        self.y_target = _alloc_view((r, D), torch.float32)
        self.log_z = _alloc_view((r,), torch.float64)
        self.row_max: Optional[torch.Tensor] = _alloc_view((r,), torch.float32) if self.include_row_max else None
        self.k_sel = _alloc_view((c, D), kv_dtype)
        self.sel_pos = _alloc_view((c,), torch.int64)
        self.sel_score = _alloc_view((c,), torch.float32)
        self.gram_or_r = _alloc_view((c, c), torch.float64)
        self.rhs_v = _alloc_view((c, D), torch.float64)
        self.solver_vecs = _alloc_view((8, c), torch.float64)

        if off != total_bytes:
            raise RuntimeError(f"Arena layout mismatch: consumed {off} B != expected {total_bytes} B")

    def nbytes(self) -> int:
        return int(self.slab.numel())

    def storage_objects(self) -> list[torch.Tensor]:
        return [self.slab]


def reference_query_schedule(
    ref_len: int,
    gqa_group: int,
    capacity: int,
) -> list[tuple[int, list[int]]]:
    """Deterministic per-GQA-head reference positions: r = min(ref_len*G, 2*C), floor((i+0.5)*ref_len/n)."""
    T = int(ref_len)
    G = int(gqa_group)
    C = int(capacity)
    if T <= 0 or G <= 0 or C <= 0:
        return []
    r = min(T * G, 2 * C)
    base = r // G
    rem = r % G
    schedule: list[tuple[int, list[int]]] = []
    for g in range(G):
        n_g = base + (1 if g < rem else 0)
        if n_g <= 0:
            continue
        positions = [min(T - 1, int(math.floor((i + 0.5) * T / float(n_g)))) for i in range(n_g)]
        schedule.append((g, positions))
    return schedule


def _solve_spd_or_minnorm(G_sub: torch.Tensor, g_sub: torch.Tensor, rcond: float = 1e-12) -> torch.Tensor:
    """Solve symmetric positive semidefinite system G_sub @ x = g_sub with Cholesky fast path + SVD fallback."""
    k = int(G_sub.shape[0])
    if k == 0:
        return torch.empty((0,), dtype=G_sub.dtype, device=G_sub.device)
    G_sym = 0.5 * (G_sub + G_sub.transpose(0, 1))
    L, info = torch.linalg.cholesky_ex(G_sym)
    if int(info.item()) == 0:
        sol = torch.cholesky_solve(g_sub.unsqueeze(-1), L).squeeze(-1)
        if torch.isfinite(sol).all():
            return sol
    U, S, Vh = torch.linalg.svd(G_sym, full_matrices=False)
    s_max = S[0] if S.numel() > 0 else torch.zeros((), dtype=G_sym.dtype, device=G_sym.device)
    thresh = float(rcond) * s_max
    s_inv = torch.where(S > thresh, 1.0 / S.clamp(min=1e-300), torch.zeros_like(S))
    return Vh.transpose(0, 1) @ (s_inv * (U.transpose(0, 1) @ g_sub))


def _normalize_gram_fp64(G_sym: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Normalize `(G_sym, g)` in FP64 BEFORE any precision reduction so small scales (e.g. 1e-32) never vanish."""
    G64 = 0.5 * (G_sym.to(torch.float64) + G_sym.to(torch.float64).transpose(0, 1))
    g64 = g.to(torch.float64)
    scale64 = float(G64.abs().max().item()) if G64.numel() > 0 else 0.0
    if not math.isfinite(scale64):
        raise RuntimeError("Nonfinite Gram matrix in Attention Matching solver")
    if scale64 <= 1e-300:
        return G64, g64, 0.0
    return G64 / scale64, g64 / scale64, scale64


def _solve_nnls_fista_gpu(
    G_sym: torch.Tensor,
    g: torch.Tensor,
    *,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> tuple[torch.Tensor, bool]:
    """Zero-host-sync adaptive-restart FISTA for `min_{w >= 0} 0.5 w^T G w - g^T w`.

    Normalizes `(G, g)` in FP64 BEFORE reducing to FP32 so small positive scales
    (such as `G = 1e-32 I, g = 1e-32 1`) are solved honestly instead of shortcutting to zero.
    """
    c = int(G_sym.shape[0])
    device = G_sym.device
    G64_n, g64_n, scale64 = _normalize_gram_fp64(G_sym, g)
    if scale64 == 0.0:
        g_abs_max = float(g64_n.abs().max().item()) if g64_n.numel() > 0 else 0.0
        # Only converged if g <= 0 (so w=0 actually satisfies KKT); positive g with G=0 is unbounded!
        return torch.zeros((c,), dtype=torch.float64, device=device), bool(g_abs_max == 0.0 or float(g64_n.max().item()) <= 0.0)

    G32 = G64_n.to(torch.float32)
    g32 = g64_n.to(torch.float32)
    if not (torch.isfinite(G32).all() and torch.isfinite(g32).all()):
        raise RuntimeError("Nonfinite normalized Gram system in FISTA")
    g32_norm = float(torch.linalg.vector_norm(g32).item())
    if g32_norm == 0.0 or float(g32.max().item()) <= 0.0:
        return torch.zeros((c,), dtype=torch.float64, device=device), True

    # Power iteration for L = ||G32||_2
    v = torch.ones((c,), dtype=torch.float32, device=device)
    v = v / v.norm().clamp(min=1e-30)
    for _ in range(10):
        Gv = G32 @ v
        v = Gv / Gv.norm().clamp(min=1e-30)
    L_est = float((G32 @ v).norm().item())
    if L_est <= 1e-30 or not math.isfinite(L_est):
        return torch.zeros((c,), dtype=torch.float64, device=device), False
    step = 1.0 / (1.05 * L_est)

    w = torch.zeros((c,), dtype=torch.float32, device=device)
    y = w.clone()
    t_val = torch.ones((), dtype=torch.float32, device=device)
    n_blocks = max(1, (int(max_iter) + 199) // 200)
    eff_tol = max(float(tol), 1e-4 * g32_norm)
    converged = False
    for _blk in range(n_blocks):
        iters = min(200, int(max_iter) - _blk * 200)
        for _ in range(iters):
            grad = G32 @ y - g32
            w_new = (y - step * grad).clamp(min=0.0)
            restart = torch.dot(y - w_new, w_new - w) > 0.0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t_val * t_val))
            mom = (t_val - 1.0) / t_next
            y = torch.where(restart, w_new, w_new + mom * (w_new - w))
            t_val = torch.where(restart, torch.ones_like(t_val), t_next)
            w = w_new
        dual = G32 @ w - g32
        kkt = float(torch.maximum((-dual).clamp(min=0.0), (w * dual).abs()).max().item())
        if kkt <= eff_tol:
            converged = True
            break
    w_f64 = w.to(torch.float64)
    if not torch.isfinite(w_f64).all():
        raise RuntimeError("Nonfinite NNLS solution in GPU FISTA")
    return w_f64, converged


def solve_nnls_gram(
    G: torch.Tensor,
    g: torch.Tensor,
    *,
    solver_vecs: Optional[torch.Tensor] = None,
    max_iter: int = 500,
    tol: float = 1e-11,
) -> tuple[torch.Tensor, bool]:
    """Solve exact positive NNLS `min_{w >= 0} 0.5 w^T G w - g^T w` in FP64.

    Normalizes `(G, g)` in FP64 before any solver dispatch so arbitrarily scaled
    systems (including `1e-32 I`) are solved honestly on both CPU and CUDA.
    """
    c = int(G.shape[0])
    device = G.device
    G_n, g_n, scale64 = _normalize_gram_fp64(G, g)
    if scale64 == 0.0:
        w_zero = torch.zeros((c,), dtype=torch.float64, device=device)
        if solver_vecs is not None:
            solver_vecs[1, :c].zero_()
        is_opt = bool(c == 0 or float(g_n.max().item()) <= 0.0)
        return w_zero, is_opt

    g_norm = float(torch.linalg.vector_norm(g_n).item())
    if g_norm == 0.0 or float(g_n.max().item()) <= 0.0:
        w_zero = torch.zeros((c,), dtype=torch.float64, device=device)
        if solver_vecs is not None:
            solver_vecs[1, :c].zero_()
        return w_zero, True

    eff_tol = max(float(tol), 1e-12 * g_norm)

    # Large CUDA fast path: FP32 Cholesky-only BPP (on FP64-normalized system) + FISTA fallback
    if device.type == "cuda" and c > 64:
        G32 = G_n.to(torch.float32)
        g32 = g_n.to(torch.float32)
        g32_norm = float(torch.linalg.vector_norm(g32).item())
        eff32_tol = max(1e-6, 1e-6 * g32_norm)
        passive = torch.ones((c,), dtype=torch.bool, device=device)
        for _ in range(6):
            p_idx = torch.nonzero(passive, as_tuple=False).squeeze(-1)
            if p_idx.numel() == 0:
                break
            G_sub = G32.index_select(0, p_idx).index_select(1, p_idx)
            L, info = torch.linalg.cholesky_ex(G_sub)
            if int(info.item()) != 0:
                break
            s_p = torch.cholesky_solve(g32.index_select(0, p_idx).unsqueeze(-1), L).squeeze(-1)
            if not torch.isfinite(s_p).all():
                break
            s = torch.zeros((c,), dtype=torch.float32, device=device)
            s.index_copy_(0, p_idx, s_p)
            dual = G32 @ s - g32
            infeas = (passive & (s < -eff32_tol)) | ((~passive) & (dual < -eff32_tol))
            if not bool(infeas.any().item()):
                w = s.clamp(min=0.0).to(torch.float64)
                if solver_vecs is not None:
                    solver_vecs[1, :c].copy_(w)
                return w, True
            passive = passive ^ infeas

        w, conv = _solve_nnls_fista_gpu(G_n, g_n, max_iter=min(150, int(max_iter)))
        if solver_vecs is not None:
            solver_vecs[1, :c].copy_(w)
        return w, conv

    # Phase A: Block Principal Pivoting on FP64-normalized system
    passive = torch.ones((c,), dtype=torch.bool, device=device)
    best_infeas = c + 1
    no_improve = 0
    bpp_max = min(20, max(8, c))

    for _ in range(bpp_max):
        s = torch.zeros((c,), dtype=torch.float64, device=device)
        p_idx = torch.nonzero(passive, as_tuple=False).squeeze(-1)
        if p_idx.numel() > 0:
            s_p = _solve_spd_or_minnorm(G_n.index_select(0, p_idx).index_select(1, p_idx), g_n.index_select(0, p_idx))
            s.index_copy_(0, p_idx, s_p)
        dual = G_n @ s - g_n
        infeas_p = passive & (s < -eff_tol)
        infeas_d = (~passive) & (dual < -eff_tol)
        infeas_mask = infeas_p | infeas_d
        n_infeas = int(infeas_mask.sum().item())
        if n_infeas == 0:
            w = s.clamp(min=0.0)
            if not torch.isfinite(w).all():
                raise RuntimeError("Nonfinite NNLS solution in BPP")
            if solver_vecs is not None:
                solver_vecs[1, :c].copy_(w)
            return w, True
        if n_infeas < best_infeas:
            best_infeas = n_infeas
            no_improve = 0
            passive = passive ^ infeas_mask
        else:
            no_improve += 1
            if no_improve <= 2:
                bad_idx = torch.nonzero(infeas_mask, as_tuple=False).squeeze(-1)
                flip_i = int(bad_idx[-1].item())
                passive[flip_i] = ~passive[flip_i]
            else:
                break

    # Phase B: Guaranteed monotone Lawson-Hanson active-set fallback
    w = torch.zeros((c,), dtype=torch.float64, device=device)
    passive = torch.zeros((c,), dtype=torch.bool, device=device)
    lh_max = max(int(max_iter), 5 * c)
    converged = False

    for _ in range(lh_max):
        grad = g_n - G_n @ w
        grad_active = torch.where(passive, torch.full_like(grad, float("-inf")), grad)
        best_val, best_idx = torch.max(grad_active, dim=0)
        if float(best_val.item()) <= eff_tol:
            converged = True
            break
        passive[int(best_idx.item())] = True

        for _inner in range(c + 2):
            p_idx = torch.nonzero(passive, as_tuple=False).squeeze(-1)
            if p_idx.numel() == 0:
                break
            s_p = _solve_spd_or_minnorm(G_n.index_select(0, p_idx).index_select(1, p_idx), g_n.index_select(0, p_idx))
            if float(s_p.min().item()) > 0.0:
                w.zero_()
                w.index_copy_(0, p_idx, s_p)
                break
            w_p = w.index_select(0, p_idx)
            neg_mask = s_p <= 0.0
            denom = (w_p - s_p).clamp(min=1e-30)
            ratios = torch.where(neg_mask, w_p / denom, torch.full_like(w_p, float("inf")))
            alpha = float(ratios.min().item())
            alpha = max(0.0, min(1.0, alpha))
            s_full = torch.zeros((c,), dtype=torch.float64, device=device)
            s_full.index_copy_(0, p_idx, s_p)
            w = (w + alpha * (s_full - w)).clamp(min=0.0)
            zeroed = passive & (w <= 1e-14)
            if not bool(zeroed.any().item()):
                block_local = int(torch.argmin(ratios).item())
                block_global = int(p_idx[block_local].item())
                passive[block_global] = False
                w[block_global] = 0.0
            else:
                passive = passive & (~zeroed)
                w = torch.where(passive, w, torch.zeros_like(w))

    if not torch.isfinite(w).all():
        raise RuntimeError("Nonfinite NNLS solution in Lawson-Hanson")
    if solver_vecs is not None:
        solver_vecs[1, :c].copy_(w)
    return w, converged


def solve_bounded_ls_gram(
    G: torch.Tensor,
    g: torch.Tensor,
    *,
    w_min: float,
    w_max: float,
    pg_iters: int = 2,
    use_f64: bool = False,
    rcond: Optional[float] = None,
    kkt_tol: float = 1e-5,
    solver_vecs: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Authors' HighestAttnKeys bounded mass LS (arXiv:2602.16284v2 Appendix C.2, Algorithm 3).

    Procedure on `min_{w_min <= w <= w_max} 0.5 w^T G w - g^T w`:
      1. Normalize `(G, g)` in FP64 BEFORE any precision reduction.
      2. Rank-aware unconstrained minimum-norm LS warm start `w^(0)` via symmetric eigendecomposition
         of `G_n` (comparing eigenvalues against `rcond^2 * lam_max`, since `G_n = A_n^T A_n`).
      3. Project `w^(0)` onto `[w_min, w_max]`.
      4. Run `pg_iters` (default 2) projected-gradient updates with step `1 / L`, `L = lam_max(G_n)`.
      5. Compute honest box-KKT / projected-gradient residual and return distinct status:
         - `"converged_kkt"` when box-KKT violation <= `kkt_tol * max(1, ||g_n||)`
         - `"finite_pg_budget"` when finite after `pg_iters` without meeting KKT tolerance.
    """
    c = int(G.shape[0])
    device = G.device
    lo = float(w_min)
    hi = float(w_max)
    if lo <= 0.0 or lo > hi:
        raise ValueError(f"Invalid box bounds: w_min={lo}, w_max={hi}")

    G_n64, g_n64, scale64 = _normalize_gram_fp64(G, g)
    if scale64 == 0.0:
        g_abs_max = float(g_n64.abs().max().item()) if c > 0 else 0.0
        w_def = torch.ones((c,), dtype=torch.float64, device=device).clamp(min=lo, max=hi)
        if solver_vecs is not None:
            solver_vecs[1, :c].copy_(w_def)
        is_triv = bool(g_abs_max <= 1e-300)
        return w_def, {
            "status": "converged_kkt" if is_triv else "degenerate_zero_gram",
            "converged": is_triv,
            "pg_iters": 0,
            "pg_residual": 0.0 if is_triv else float(torch.linalg.vector_norm(g_n64).item()),
            "kkt_violation": 0.0 if is_triv else g_abs_max,
        }

    op_dtype = torch.float64 if use_f64 else torch.float32
    G_op = G_n64.to(op_dtype)
    g_op = g_n64.to(op_dtype)
    if not (torch.isfinite(G_op).all() and torch.isfinite(g_op).all()):
        raise RuntimeError("Nonfinite normalized Gram system in bounded LS")

    eff_rcond = float(rcond) if rcond is not None else (1e-12 if use_f64 else 1e-4)

    # Symmetric eigendecomposition of PSD Gram G_op = V diag(lam) V^T gives BOTH
    # the rank-aware warm start w^(0) (eigenvalue cutoff rcond^2 * lam_max) AND exact L = lam_max!
    try:
        evals, evecs = torch.linalg.eigh(G_op)
    except Exception:
        ev_cpu, ec_cpu = torch.linalg.eigh(G_op.cpu())
        evals, evecs = ev_cpu.to(device), ec_cpu.to(device)
        del ev_cpu, ec_cpu

    lam_max = float(evals[-1].item()) if evals.numel() > 0 else 0.0
    if not math.isfinite(lam_max) or lam_max <= 0.0:
        w_def = torch.ones((c,), dtype=torch.float64, device=device).clamp(min=lo, max=hi)
        if solver_vecs is not None:
            solver_vecs[1, :c].copy_(w_def)
        return w_def, {
            "status": "degenerate_zero_gram",
            "converged": False,
            "pg_iters": 0,
            "pg_residual": float(torch.linalg.vector_norm(g_op).item()),
            "kkt_violation": float(g_op.abs().max().item()) if c > 0 else 0.0,
        }

    thresh = (eff_rcond * eff_rcond) * lam_max
    lam_inv = torch.where(evals > thresh, 1.0 / evals.clamp(min=1e-300), torch.zeros_like(evals))
    w0 = torch.matmul(evecs, lam_inv * torch.matmul(evecs.transpose(0, 1), g_op))
    del evals, evecs, lam_inv

    if not torch.isfinite(w0).all():
        raise RuntimeError("Nonfinite unconstrained warm start in bounded LS")

    w = w0.clamp(min=lo, max=hi)
    eta = 1.0 / lam_max

    n_iters = int(pg_iters)
    for _ in range(n_iters):
        grad = torch.matmul(G_op, w) - g_op
        w = (w - eta * grad).clamp(min=lo, max=hi)

    # Honest projected-gradient / box-KKT residual on the normalized system
    grad_final = torch.matmul(G_op, w) - g_op
    pg_map = w - (w - eta * grad_final).clamp(min=lo, max=hi)
    pg_residual = float(torch.linalg.vector_norm(pg_map).item())

    # Exact box KKT: for lo < w_j < hi -> grad_j == 0; w_j == lo -> grad_j >= 0; w_j == hi -> grad_j <= 0
    eps_bnd = 1e-12 if use_f64 else 1e-6
    viol_pos = torch.where(w > (lo + eps_bnd), grad_final.clamp(min=0.0), torch.zeros_like(grad_final))
    viol_neg = torch.where(w < (hi - eps_bnd), (-grad_final).clamp(min=0.0), torch.zeros_like(grad_final))
    kkt_viol = float(torch.maximum(viol_pos, viol_neg).max().item()) if c > 0 else 0.0
    g_op_norm = float(torch.linalg.vector_norm(g_op).item())
    eff_kkt_tol = float(kkt_tol) * max(1.0, g_op_norm)
    is_kkt = bool(kkt_viol <= eff_kkt_tol)

    w_f64 = w.to(torch.float64)
    if not torch.isfinite(w_f64).all():
        raise RuntimeError("Nonfinite bounded LS mass weights")
    if solver_vecs is not None:
        solver_vecs[1, :c].copy_(w_f64)

    return w_f64, {
        "status": "converged_kkt" if is_kkt else "finite_pg_budget",
        "converged": is_kkt,
        "pg_iters": n_iters,
        "pg_residual": pg_residual,
        "kkt_violation": kkt_viol,
    }


def _solve_value_ls_from_qr(
    r_mat: torch.Tensor,
    rhs_mat: torch.Tensor,
    *,
    kv_dtype: torch.dtype,
    use_f64_ops: bool,
    rcond_override: Optional[float] = None,
) -> tuple[torch.Tensor, int, float]:
    """Rank-revealing minimum-norm solve on reduced triangular factor `R @ V_c = rhs`.

    Returns `(v_sol, effective_rank, rcond_used)`.
    """
    device = r_mat.device
    r_rows, c_cap = int(r_mat.shape[0]), int(r_mat.shape[1])
    if rcond_override is not None:
        rcond_val = float(rcond_override)
    elif kv_dtype == torch.float64:
        rcond_val = 1e-12
    elif kv_dtype == torch.float32:
        rcond_val = 1e-6 if (device.type == "cpu" and c_cap <= 64) else 1e-4
    else:
        # Preregistered BF16/FP16 relative singular-value cutoff
        rcond_val = 1e-2

    qr_dtype = torch.float64 if use_f64_ops else torch.float32
    v_sol: Optional[torch.Tensor] = None
    eff_rank = 0

    if (not use_f64_ops) and kv_dtype in (torch.bfloat16, torch.float16) and r_rows == c_cap:
        # Fast GPU rank-revealing minimum-norm solve via symmetric eigendecomposition of R^T R:
        # Eigenvalues are sigma_i^2, so cutoff MUST compare against rcond^2 * lam_max.
        r32 = r_mat.to(torch.float32)
        rhs32 = rhs_mat.to(torch.float32)
        try:
            rtr = torch.matmul(r32.transpose(0, 1), r32)
            rtr = 0.5 * (rtr + rtr.transpose(0, 1))
            evals, evecs = torch.linalg.eigh(rtr)
            lam_max = evals[-1] if evals.numel() > 0 else torch.zeros((), dtype=torch.float32, device=device)
            thresh = (rcond_val * rcond_val) * lam_max.clamp(min=0.0)
            keep = evals > thresh
            lam_inv = torch.where(keep, 1.0 / evals.clamp(min=1e-30), torch.zeros_like(evals))
            rt_rhs = torch.matmul(r32.transpose(0, 1), rhs32)
            cand_v = torch.matmul(evecs, lam_inv.unsqueeze(-1) * torch.matmul(evecs.transpose(0, 1), rt_rhs))
            if torch.isfinite(cand_v).all():
                v_sol = cand_v
                eff_rank = int(keep.sum().item())
            del rtr, evals, evecs, lam_max, thresh, keep, lam_inv, rt_rhs, cand_v
        except Exception:
            v_sol = None
        del r32, rhs32

    if v_sol is None:
        rm = r_mat.to(qr_dtype)
        rh = rhs_mat.to(qr_dtype)
        try:
            u_mat, s_vals, vh_mat = torch.linalg.svd(rm, full_matrices=False)
        except Exception:
            u_cpu, s_cpu, vh_cpu = torch.linalg.svd(rm.cpu(), full_matrices=False)
            u_mat, s_vals, vh_mat = u_cpu.to(device), s_cpu.to(device), vh_cpu.to(device)
            del u_cpu, s_cpu, vh_cpu
        s_max = s_vals[0] if s_vals.numel() > 0 else torch.zeros((), dtype=qr_dtype, device=device)
        keep = s_vals > (rcond_val * s_max)
        eff_rank = int(keep.sum().item())
        s_inv = torch.where(keep, 1.0 / s_vals.clamp(min=1e-300), torch.zeros_like(s_vals))
        v_sol = torch.matmul(
            vh_mat.transpose(0, 1),
            s_inv.unsqueeze(-1) * torch.matmul(u_mat.transpose(0, 1), rh),
        )
        del rm, rh, u_mat, s_vals, vh_mat, s_max, keep, s_inv

    if not torch.isfinite(v_sol).all():
        raise RuntimeError("Attention Matching produced nonfinite fitted values V_c")
    return v_sol, eff_rank, rcond_val


def fit_attention_matching_head(
    q_group: Optional[torch.Tensor] = None,   # [G, T_ref, D] model dtype (optional if sample_q_fn provided)
    k_head: Optional[torch.Tensor] = None,    # [T_body, D] model dtype (optional if kv_tile_fn provided)
    v_head: Optional[torch.Tensor] = None,    # [T_body, D] model dtype (optional if kv_tile_fn provided)
    *,
    capacity: int,
    scaling: float,
    arena: AttentionMatchingArena,
    tile_size: int = 512,
    nnls_eps: float = 1e-12,
    mass_shift: str = "per_row",
    beta_min: Optional[float] = -3.0,
    beta_max: Optional[float] = 3.0,
    pg_iters: int = 2,
    rcond_override: Optional[float] = None,
    checkpoint_fn: Optional[Callable[[str], None]] = None,
    # Tiled zero-allocation callbacks (used by ContextFoldingRunner to eliminate cross-tile projections)
    sample_q_fn: Optional[Callable[[int, list[int]], torch.Tensor]] = None,
    kv_tile_fn: Optional[Callable[[int, int], tuple[torch.Tensor, torch.Tensor]]] = None,
    ref_len: Optional[int] = None,
    doc_len: Optional[int] = None,
    gqa_group: Optional[int] = None,
    # Optional preallocated destination views in layer state (avoids list accumulation & stack duplicates)
    out_k: Optional[torch.Tensor] = None,
    out_v: Optional[torch.Tensor] = None,
    out_beta: Optional[torch.Tensor] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], dict[str, Any]]:
    """Fit compact `(k_doc, v_doc, beta_doc)` for one KV head using the shared `arena`.

    Supports both direct dense tensors (`q_group, k_head, v_head`) for unit tests and
    zero-cross-tile-projection callbacks (`sample_q_fn, kv_tile_fn`) with direct writes
    into preallocated destination views (`out_k, out_v, out_beta`).
    """
    if kv_tile_fn is not None:
        if doc_len is None or gqa_group is None:
            raise ValueError("kv_tile_fn requires explicit doc_len and gqa_group")
        T = int(doc_len)
        G = int(gqa_group)
        T_ref = int(ref_len) if ref_len is not None else T
        D = arena.head_dim
        device = arena.device
        kv_dtype = arena.kv_dtype
    else:
        if q_group is None or k_head is None or v_head is None:
            raise ValueError("Provide either (q_group, k_head, v_head) or (sample_q_fn, kv_tile_fn)")
        G, T_ref, D = int(q_group.shape[0]), int(q_group.shape[1]), int(q_group.shape[2])
        T = int(k_head.shape[0])
        device = k_head.device
        kv_dtype = k_head.dtype

    c_cap = int(capacity)
    t_sz = max(1, int(tile_size))
    if mass_shift not in ("per_row", "global"):
        raise ValueError(f"mass_shift must be 'per_row' or 'global', got {mass_shift!r}")
    if mass_shift == "per_row" and arena.row_max is None:
        raise RuntimeError("Per-row mass shift requires AttentionMatchingArena(..., include_row_max=True)")

    # Uncompressed exact-body path when T <= capacity
    if T <= c_cap:
        if out_k is not None and out_v is not None and out_beta is not None:
            if kv_tile_fn is not None:
                for j0 in range(0, T, t_sz):
                    j1 = min(T, j0 + t_sz)
                    kt, vt = kv_tile_fn(j0, j1)
                    out_k[j0:j1].copy_(kt)
                    out_v[j0:j1].copy_(vt)
                    del kt, vt
            else:
                assert k_head is not None and v_head is not None
                out_k[:T].copy_(k_head)
                out_v[:T].copy_(v_head)
            out_beta[:T].zero_()
            if checkpoint_fn is not None:
                checkpoint_fn("fit_short_doc")
            return None, None, None, {
                "compressed": False,
                "doc_len": T,
                "fitted_slots": T,
                "num_ref_queries": 0,
                "nnls_converged": True,
                "mass_fit_status": "exact_uncompressed",
                "mass_pg_iters": 0,
                "mass_pg_residual": 0.0,
                "effective_rank": T,
                "rcond": 0.0,
            }
        assert k_head is not None and v_head is not None
        k_out = k_head.contiguous().clone()
        v_out = v_head.contiguous().clone()
        beta_out = torch.zeros((T,), dtype=torch.float32, device=device)
        if checkpoint_fn is not None:
            checkpoint_fn("fit_short_doc")
        return k_out, v_out, beta_out, {
            "compressed": False,
            "doc_len": T,
            "fitted_slots": T,
            "num_ref_queries": 0,
            "nnls_converged": True,
            "mass_fit_status": "exact_uncompressed",
            "mass_pg_iters": 0,
            "mass_pg_residual": 0.0,
            "effective_rank": T,
            "rcond": 0.0,
        }

    # 1) Reference query sampling directly into arena.q_ref[:r]
    schedule = reference_query_schedule(T_ref, G, c_cap)
    r = sum(len(pos_list) for _, pos_list in schedule)
    if r > arena.max_ref_queries:
        raise RuntimeError(f"Reference query count r={r} exceeds arena max_ref_queries={arena.max_ref_queries}")

    row_cursor = 0
    for g, pos_list in schedule:
        n_g = len(pos_list)
        if sample_q_fn is not None:
            for b0 in range(0, n_g, t_sz):
                b1 = min(n_g, b0 + t_sz)
                blk = sample_q_fn(g, pos_list[b0:b1])
                arena.q_ref[row_cursor : row_cursor + (b1 - b0)].copy_(blk)
                del blk
                row_cursor += b1 - b0
        else:
            assert q_group is not None
            pos_t = torch.tensor(pos_list, dtype=torch.long, device=device)
            for b0 in range(0, n_g, t_sz):
                b1 = min(n_g, b0 + t_sz)
                blk = q_group[g].index_select(0, pos_t[b0:b1])
                arena.q_ref[row_cursor : row_cursor + (b1 - b0)].copy_(blk)
                del blk
                row_cursor += b1 - b0
            del pos_t
    if checkpoint_fn is not None:
        checkpoint_fn("fit_sample_q")

    # 2) Pass 1: Stream body K/V tiles -> exact full-body row_max (FP32), logZ (FP64), and Y (FP32)
    use_f64_ops = (kv_dtype == torch.float64) or (device.type == "cpu" and c_cap <= 64)
    mm_dtype = torch.float64 if use_f64_ops else torch.float32

    arena.log_z[:r].fill_(float("-inf"))
    arena.y_target[:r].zero_()
    if arena.row_max is not None:
        arena.row_max[:r].fill_(float("-inf"))

    for j0 in range(0, T, t_sz):
        j1 = min(T, j0 + t_sz)
        if kv_tile_fn is not None:
            k_tile, v_tile = kv_tile_fn(j0, j1)
        else:
            assert k_head is not None and v_head is not None
            k_tile, v_tile = k_head[j0:j1], v_head[j0:j1]

        q_mm = arena.q_ref[:r].to(mm_dtype)
        k_mm = k_tile.to(mm_dtype)
        logits = (torch.matmul(q_mm, k_mm.transpose(0, 1)) * float(scaling)).to(torch.float64)  # [r, kt] FP64
        tile_rmax = logits.max(dim=-1).values  # [r] FP64
        tile_lz = torch.logsumexp(logits, dim=-1)  # [r] FP64
        tile_probs = torch.exp(logits - tile_lz.unsqueeze(-1)).to(torch.float32)  # [r, kt] FP32
        tile_y = torch.matmul(tile_probs, v_tile.to(torch.float32))  # [r, D] FP32

        if j0 == 0:
            arena.log_z[:r].copy_(tile_lz)
            arena.y_target[:r].copy_(tile_y)
            if arena.row_max is not None:
                arena.row_max[:r].copy_(tile_rmax.to(torch.float32))
        else:
            new_lz = torch.logaddexp(arena.log_z[:r], tile_lz)
            w_old = torch.exp(arena.log_z[:r] - new_lz).to(torch.float32)
            w_new = torch.exp(tile_lz - new_lz).to(torch.float32)
            arena.y_target[:r].mul_(w_old.unsqueeze(-1)).add_(tile_y * w_new.unsqueeze(-1))
            arena.log_z[:r].copy_(new_lz)
            if arena.row_max is not None:
                torch.maximum(arena.row_max[:r], tile_rmax.to(torch.float32), out=arena.row_max[:r])
            del new_lz, w_old, w_new
        del k_tile, v_tile, q_mm, k_mm, logits, tile_rmax, tile_lz, tile_probs, tile_y
        if checkpoint_fn is not None:
            checkpoint_fn("fit_teacher_tile")

    # 3) Pass 2: Rescan body K tiles -> top-C by RMS sum_i exp(2*(l_ij - logZ_i)), tie-break earliest pos
    n_kept = 0
    for j0 in range(0, T, t_sz):
        j1 = min(T, j0 + t_sz)
        if kv_tile_fn is not None:
            k_tile, _v_unused = kv_tile_fn(j0, j1)
            del _v_unused
        else:
            assert k_head is not None
            k_tile = k_head[j0:j1]

        q_mm = arena.q_ref[:r].to(mm_dtype)
        logits = (torch.matmul(q_mm, k_tile.to(mm_dtype).transpose(0, 1)) * float(scaling)).to(torch.float64)
        tile_scores = torch.exp(2.0 * (logits - arena.log_z[:r].unsqueeze(-1))).sum(dim=0).to(torch.float32)
        tile_pos = torch.arange(j0, j1, dtype=torch.int64, device=device)

        if n_kept == 0:
            cand_scores = tile_scores
            cand_pos = tile_pos
            cand_k = k_tile
        else:
            cand_scores = torch.cat([arena.sel_score[:n_kept], tile_scores], dim=0)
            cand_pos = torch.cat([arena.sel_pos[:n_kept], tile_pos], dim=0)
            cand_k = torch.cat([arena.k_sel[:n_kept], k_tile], dim=0)

        # Exact lexicographic sort: highest score first, earliest original position on ties
        by_pos = torch.argsort(cand_pos, descending=False, stable=True)
        scores_p = cand_scores.index_select(0, by_pos)
        by_score = torch.argsort(scores_p, descending=True, stable=True)
        k_new = min(c_cap, int(cand_pos.shape[0]))
        top_idx = by_pos.index_select(0, by_score[:k_new])

        new_k = cand_k.index_select(0, top_idx).contiguous()
        new_pos = cand_pos.index_select(0, top_idx).contiguous()
        new_sc = cand_scores.index_select(0, top_idx).contiguous()
        arena.k_sel[:k_new].copy_(new_k)
        arena.sel_pos[:k_new].copy_(new_pos)
        arena.sel_score[:k_new].copy_(new_sc)
        n_kept = k_new

        del q_mm, k_tile, logits, tile_scores, tile_pos, cand_scores, cand_pos, cand_k
        del by_pos, scores_p, by_score, top_idx, new_k, new_pos, new_sc
        if checkpoint_fn is not None:
            checkpoint_fn("fit_rms_tile")

    # Restore chronological order of selected keys in arena
    chrono = torch.argsort(arena.sel_pos[:c_cap], descending=False, stable=True)
    k_chrono = arena.k_sel[:c_cap].index_select(0, chrono).contiguous()
    pos_chrono = arena.sel_pos[:c_cap].index_select(0, chrono).contiguous()
    sc_chrono = arena.sel_score[:c_cap].index_select(0, chrono).contiguous()
    arena.k_sel[:c_cap].copy_(k_chrono)
    arena.sel_pos[:c_cap].copy_(pos_chrono)
    arena.sel_score[:c_cap].copy_(sc_chrono)
    del chrono, k_chrono, pos_chrono, sc_chrono

    # 4) Pass 3: Mass-fit Gram accumulation over Q row tiles -> beta
    #   - per_row (authors' HighestAttnKeys): shift row i by its own max body logit s_i ->
    #       A_ij = exp(l_{i,S_j} - s_i) in (0, 1], target b_i = exp(logZ_i - s_i) in [1, T].
    #   - global (R2 ablation): shift every row by one common m = max_i logZ_i.
    m_scale = float(arena.log_z[:r].max().item()) if mass_shift == "global" else 0.0
    arena.gram_or_r[:c_cap, :c_cap].zero_()
    arena.solver_vecs[0, :c_cap].zero_()

    for i0 in range(0, r, t_sz):
        i1 = min(r, i0 + t_sz)
        q_tile_mm = arena.q_ref[i0:i1].to(mm_dtype)
        k_sel_mm = arena.k_sel[:c_cap].to(mm_dtype)
        l_sel = (torch.matmul(q_tile_mm, k_sel_mm.transpose(0, 1)) * float(scaling)).to(torch.float64)
        lz_tile = arena.log_z[i0:i1]
        if mass_shift == "per_row":
            assert arena.row_max is not None
            s_tile = arena.row_max[i0:i1].to(torch.float64)
            # Clamp exponent only against rare FP32 rounding overshoot above 0
            a_tile = torch.exp((l_sel - s_tile.unsqueeze(-1)).clamp(max=60.0))
            b_tile = torch.exp((lz_tile - s_tile).clamp(max=60.0))
            del s_tile
        else:
            b_tile = torch.exp(lz_tile - m_scale)
            a_tile = torch.exp(l_sel - lz_tile.unsqueeze(-1)) * b_tile.unsqueeze(-1)
        a_mm = a_tile.to(mm_dtype)
        b_mm = b_tile.to(mm_dtype)
        arena.gram_or_r[:c_cap, :c_cap].add_(torch.matmul(a_mm.transpose(0, 1), a_mm).to(torch.float64))
        arena.solver_vecs[0, :c_cap].add_(torch.matmul(a_mm.transpose(0, 1), b_mm).to(torch.float64))
        del q_tile_mm, k_sel_mm, l_sel, lz_tile, b_tile, a_tile, a_mm, b_mm
        if checkpoint_fn is not None:
            checkpoint_fn("fit_nnls_tile")

    if beta_min is not None or beta_max is not None:
        w_lo = math.exp(float(beta_min)) if beta_min is not None else float(nnls_eps)
        w_hi = math.exp(float(beta_max)) if beta_max is not None else 1e30
        w_sol, mass_info = solve_bounded_ls_gram(
            arena.gram_or_r[:c_cap, :c_cap],
            arena.solver_vecs[0, :c_cap],
            w_min=w_lo,
            w_max=w_hi,
            pg_iters=int(pg_iters),
            use_f64=use_f64_ops,
            solver_vecs=arena.solver_vecs[:, :c_cap],
        )
        beta_f64 = torch.log(w_sol.clamp(min=w_lo, max=w_hi))
        mass_status = str(mass_info["status"])
        nnls_converged = bool(mass_info["converged"])
        mass_pg_iters = int(mass_info["pg_iters"])
        mass_pg_res = float(mass_info["pg_residual"])
    else:
        w_sol, nnls_converged = solve_nnls_gram(
            arena.gram_or_r[:c_cap, :c_cap],
            arena.solver_vecs[0, :c_cap],
            solver_vecs=arena.solver_vecs[:, :c_cap],
        )
        if not torch.isfinite(w_sol).all():
            raise RuntimeError("Attention Matching produced nonfinite NNLS weights")
        beta_f64 = torch.log(w_sol.clamp(min=float(nnls_eps)))
        mass_status = "converged_kkt" if nnls_converged else "unconverged_nnls"
        mass_pg_iters = 0
        mass_pg_res = 0.0

    if not torch.isfinite(beta_f64).all():
        raise RuntimeError("Attention Matching produced nonfinite log-mass bias beta")
    arena.solver_vecs[2, :c_cap].copy_(beta_f64)
    del w_sol, beta_f64

    # 5) Pass 4: Streaming thin-QR value least squares min ||X V_c - Y||_F
    qr_dtype = torch.float64 if use_f64_ops else torch.float32
    arena.gram_or_r[:c_cap, :c_cap].zero_()
    arena.rhs_v[:c_cap, :D].zero_()
    r_rows = 0

    for i0 in range(0, r, t_sz):
        i1 = min(r, i0 + t_sz)
        q_tile_mm = arena.q_ref[i0:i1].to(mm_dtype)
        k_sel_mm = arena.k_sel[:c_cap].to(mm_dtype)
        l_sel = (torch.matmul(q_tile_mm, k_sel_mm.transpose(0, 1)) * float(scaling)).to(torch.float64)
        l_biased = l_sel + arena.solver_vecs[2, :c_cap].unsqueeze(0)
        x_tile = torch.softmax(l_biased, dim=-1).to(qr_dtype)
        y_tile = arena.y_target[i0:i1].to(qr_dtype)

        if r_rows == 0:
            m_aug = x_tile
            y_aug = y_tile
        else:
            m_aug = torch.cat([arena.gram_or_r[:r_rows, :c_cap].to(qr_dtype), x_tile], dim=0)
            y_aug = torch.cat([arena.rhs_v[:r_rows, :D].to(qr_dtype), y_tile], dim=0)

        q_aug, r_new = torch.linalg.qr(m_aug, mode="reduced")
        rhs_new = torch.matmul(q_aug.transpose(0, 1), y_aug)
        r_rows = int(r_new.shape[0])
        arena.gram_or_r[:r_rows, :c_cap].copy_(r_new.to(torch.float64))
        arena.rhs_v[:r_rows, :D].copy_(rhs_new.to(torch.float64))

        del q_tile_mm, k_sel_mm, l_sel, l_biased, x_tile, y_tile, m_aug, y_aug, q_aug, r_new, rhs_new
        if checkpoint_fn is not None:
            checkpoint_fn("fit_qr_tile")

    v_sol, eff_rank, rcond_used = _solve_value_ls_from_qr(
        arena.gram_or_r[:r_rows, :c_cap],
        arena.rhs_v[:r_rows, :D],
        kv_dtype=kv_dtype,
        use_f64_ops=use_f64_ops,
        rcond_override=rcond_override,
    )

    fit_info = {
        "compressed": True,
        "doc_len": T,
        "fitted_slots": c_cap,
        "num_ref_queries": r,
        "nnls_converged": bool(nnls_converged),
        "mass_fit_status": mass_status,
        "mass_pg_iters": int(mass_pg_iters),
        "mass_pg_residual": float(mass_pg_res),
        "effective_rank": int(eff_rank),
        "rcond": float(rcond_used),
    }

    if out_k is not None and out_v is not None and out_beta is not None:
        out_k[:c_cap].copy_(arena.k_sel[:c_cap])
        out_v[:c_cap].copy_(v_sol.to(kv_dtype))
        out_beta[:c_cap].copy_(arena.solver_vecs[2, :c_cap].to(torch.float32))
        del v_sol
        if checkpoint_fn is not None:
            checkpoint_fn("fit_head_commit")
        return None, None, None, fit_info

    k_out = arena.k_sel[:c_cap].contiguous().clone()
    v_out = v_sol.to(kv_dtype).contiguous().clone()
    beta_out = arena.solver_vecs[2, :c_cap].to(torch.float32).contiguous().clone()
    del v_sol
    return k_out, v_out, beta_out, fit_info


def fit_attention_matching_from_queries(
    q_ref: torch.Tensor,   # [r, D_k]
    k_head: torch.Tensor,  # [T, D_k]
    v_head: torch.Tensor,  # [T, D_v]
    *,
    capacity: int,
    scaling: float,
    tile_size: int = 128,
    nnls_eps: float = 1e-12,
    mass_shift: str = "per_row",
    beta_min: Optional[float] = None,
    beta_max: Optional[float] = None,
    pg_iters: int = 2,
    selected_indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Pure-FP64 streaming Attention Matching solver for explicit reference queries (supports D_k != D_v).

    Returns `(k_sel [C, D_k], v_fit [C, D_v], beta [C], sel_pos [C], stats)` all in FP64.
    """
    r, D_k = int(q_ref.shape[0]), int(q_ref.shape[1])
    T, D_v = int(k_head.shape[0]), int(v_head.shape[1])
    device = k_head.device
    c_cap = int(capacity)
    t_sz = max(1, int(tile_size))
    if mass_shift not in ("per_row", "global"):
        raise ValueError(f"mass_shift must be 'per_row' or 'global', got {mass_shift!r}")

    q_f = q_ref.to(torch.float64)
    k_f = k_head.to(torch.float64)
    v_f = v_head.to(torch.float64)

    if T <= c_cap and selected_indices is None:
        pos = torch.arange(T, dtype=torch.int64, device=device)
        return k_f.clone(), v_f.clone(), torch.zeros((T,), dtype=torch.float64, device=device), pos, {
            "compressed": False,
            "nnls_converged": True,
            "mass_fit_status": "exact_uncompressed",
            "mass_pg_iters": 0,
            "mass_pg_residual": 0.0,
            "effective_rank": T,
            "weights": torch.ones((T,), dtype=torch.float64, device=device),
        }

    # Pass 1: streaming online softmax -> FP64 row_max, logZ, Y
    row_max = torch.full((r,), float("-inf"), dtype=torch.float64, device=device)
    log_z = torch.full((r,), float("-inf"), dtype=torch.float64, device=device)
    y_target = torch.zeros((r, D_v), dtype=torch.float64, device=device)
    for j0 in range(0, T, t_sz):
        j1 = min(T, j0 + t_sz)
        logits = torch.matmul(q_f, k_f[j0:j1].transpose(0, 1)) * float(scaling)
        tile_rmax = logits.max(dim=-1).values
        tile_lz = torch.logsumexp(logits, dim=-1)
        tile_probs = torch.exp(logits - tile_lz.unsqueeze(-1))
        tile_y = torch.matmul(tile_probs, v_f[j0:j1])
        if j0 == 0:
            row_max.copy_(tile_rmax)
            log_z.copy_(tile_lz)
            y_target.copy_(tile_y)
        else:
            torch.maximum(row_max, tile_rmax, out=row_max)
            new_lz = torch.logaddexp(log_z, tile_lz)
            w_old = torch.exp(log_z - new_lz)
            w_new = torch.exp(tile_lz - new_lz)
            y_target.mul_(w_old.unsqueeze(-1)).add_(tile_y * w_new.unsqueeze(-1))
            log_z.copy_(new_lz)

    # Pass 2: RMS selection (or explicit indices)
    if selected_indices is not None:
        sel_pos = torch.sort(selected_indices.to(device=device, dtype=torch.int64)).values
        k_sel = k_f.index_select(0, sel_pos)
        c_eff = int(sel_pos.shape[0])
    else:
        scores_all = torch.zeros((T,), dtype=torch.float64, device=device)
        for j0 in range(0, T, t_sz):
            j1 = min(T, j0 + t_sz)
            logits = torch.matmul(q_f, k_f[j0:j1].transpose(0, 1)) * float(scaling)
            scores_all[j0:j1] = torch.exp(2.0 * (logits - log_z.unsqueeze(-1))).sum(dim=0)
        pos_all = torch.arange(T, dtype=torch.int64, device=device)
        by_pos = torch.argsort(pos_all, descending=False, stable=True)
        by_score = torch.argsort(scores_all.index_select(0, by_pos), descending=True, stable=True)
        top_idx = by_pos.index_select(0, by_score[:c_cap])
        sel_pos = torch.sort(top_idx).values
        k_sel = k_f.index_select(0, sel_pos)
        c_eff = c_cap

    # Pass 3: Mass-fit Gram -> weights & beta
    m_scale = float(log_z.max().item()) if mass_shift == "global" else 0.0
    G_mat = torch.zeros((c_eff, c_eff), dtype=torch.float64, device=device)
    g_vec = torch.zeros((c_eff,), dtype=torch.float64, device=device)
    for i0 in range(0, r, t_sz):
        i1 = min(r, i0 + t_sz)
        l_sel = torch.matmul(q_f[i0:i1], k_sel.transpose(0, 1)) * float(scaling)
        if mass_shift == "per_row":
            s_t = row_max[i0:i1]
            a_tile = torch.exp(l_sel - s_t.unsqueeze(-1))
            b_tile = torch.exp(log_z[i0:i1] - s_t)
        else:
            b_tile = torch.exp(log_z[i0:i1] - m_scale)
            a_tile = torch.exp(l_sel - log_z[i0:i1].unsqueeze(-1)) * b_tile.unsqueeze(-1)
        G_mat.add_(torch.matmul(a_tile.transpose(0, 1), a_tile))
        g_vec.add_(torch.matmul(a_tile.transpose(0, 1), b_tile))

    if beta_min is not None or beta_max is not None:
        w_lo = math.exp(float(beta_min)) if beta_min is not None else float(nnls_eps)
        w_hi = math.exp(float(beta_max)) if beta_max is not None else 1e30
        w_sol, mass_info = solve_bounded_ls_gram(
            G_mat, g_vec, w_min=w_lo, w_max=w_hi, pg_iters=int(pg_iters), use_f64=True
        )
        beta = torch.log(w_sol.clamp(min=w_lo, max=w_hi))
        nnls_converged = bool(mass_info["converged"])
        mass_status = str(mass_info["status"])
        mass_pg_iters = int(mass_info["pg_iters"])
        mass_pg_res = float(mass_info["pg_residual"])
    else:
        w_sol, nnls_converged = solve_nnls_gram(G_mat, g_vec)
        beta = torch.log(w_sol.clamp(min=float(nnls_eps)))
        mass_status = "converged_kkt" if nnls_converged else "unconverged_nnls"
        mass_pg_iters = 0
        mass_pg_res = 0.0

    # Pass 4: Streaming thin-QR value least squares
    r_mat = torch.zeros((0, c_eff), dtype=torch.float64, device=device)
    rhs_v = torch.zeros((0, D_v), dtype=torch.float64, device=device)
    for i0 in range(0, r, t_sz):
        i1 = min(r, i0 + t_sz)
        l_sel = torch.matmul(q_f[i0:i1], k_sel.transpose(0, 1)) * float(scaling) + beta.unsqueeze(0)
        x_tile = torch.softmax(l_sel, dim=-1)
        y_tile = y_target[i0:i1]
        m_aug = x_tile if r_mat.shape[0] == 0 else torch.cat([r_mat, x_tile], dim=0)
        y_aug = y_tile if rhs_v.shape[0] == 0 else torch.cat([rhs_v, y_tile], dim=0)
        q_aug, r_mat = torch.linalg.qr(m_aug, mode="reduced")
        rhs_v = torch.matmul(q_aug.transpose(0, 1), y_aug)

    v_fit, eff_rank, _ = _solve_value_ls_from_qr(r_mat, rhs_v, kv_dtype=torch.float64, use_f64_ops=True)

    return k_sel, v_fit, beta, sel_pos, {
        "compressed": True,
        "nnls_converged": bool(nnls_converged),
        "mass_fit_status": mass_status,
        "mass_pg_iters": int(mass_pg_iters),
        "mass_pg_residual": float(mass_pg_res),
        "effective_rank": int(eff_rank),
        "weights": w_sol,
        "row_max": row_max,
        "log_z": log_z,
        "y_target": y_target,
    }
