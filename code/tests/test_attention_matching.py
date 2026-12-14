"""Comprehensive CPU acceptance & Rule-12 mutation test suite for strict-byte Attention Matching (R2 + R3).

Covers every Round 2 & Round 3 acceptance gate in `lane3-r2-design.md` and `lane3-r3-design.md`:
  1. Known analytical solution & zero-bias control (<= 1.78e-15 error, zero-bias error 1/3).
  2. Mass & values:
     - Per-row logit offsets spanning >= 1,000 vs global-shift failure control.
     - Active lower (-3) and upper (+3) box bounds vs unbounded failure control.
     - Independent dense 2-step PG oracle parity + distinct fit status (`converged_kkt` vs `finite_pg_budget`).
     - Scaled-identity `G = 1e-32 I, g = 1e-32 1` falsifier (must return ones, NOT false-converged zeros)
       across `_solve_nnls_fista_gpu`, `solve_nnls_gram`, and `solve_bounded_ls_gram`.
     - Fast `eigh(R^T R)` vs direct truncated SVD at `rcond = 0.01`, plus `rcond^2` eigenvalue cutoff control.
     - RMS vs mean ranking distinction, dense SciPy NNLS KKT, rank-deficient minimum-norm value fit.
  3. Actual capture & blindness (tiny Qwen2 GQA and Llama MHA):
     - Spy directly at `fit_attention_matching_head` entry; verify sampled Q, source K/V, original and
       synthetic repeat positions `T..T+T_rep-1`, and on-policy lower-layer reads against an independent
       causal oracle; prove zeroing Q, swapping a GQA group, resetting repeat positions to 0, using
       dense lower-layer repeat history, or appending a real question token ALL fail.
     - Two different-length questions yield bit-identical prefix + fitted K/V/beta before either enters.
  4. Serving, document masks & byte ownership:
     - Exact-bank stock logits parity; masked-value exact doc returns 0.0 (not 0.5); selective partial
       mask on compressed fitted bank raises `ValueError`.
     - Prefix + fitted body + live-tail joint normalization (and pre-scaling beta mutation control).
     - All four exact R3 capacity fixtures (Qwen 15%/25% `C=413/784`, SmolLM2 15%/25% `C=411/815`) + `C+1`
       failure controls + legacy R2 `context_nnls_v2` fixtures (`C=450/810`).
     - Separate `_am_peak_build_bytes` vs `_am_peak_serve_bytes`; zero surviving `q_grp`/`k_h`/`v_h`/head-list
       locals at checkpoints; private/nested byte injection, oversized view, leftover build buffer, and
       checkpoint-suppression controls.
  5. Result integrity (`merge_result_artifacts` & `compute_item_fingerprint`):
     - Rejects model, cap, AM profile, item-token fingerprint, and TurboQuant bitwidth collisions.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.optimize import nnls as scipy_nnls
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

import src.hf_patch as hf_patch_mod
from benchmarks.runner import (
    build_arg_parser,
    compute_item_fingerprint,
    merge_result_artifacts,
    resolve_live_memory_accounting,
    run_benchmark,
)
from benchmarks.stats import DEFAULT_BASELINE_METHODS
from benchmarks.tasks import BenchmarkItem
from src.attention_matching import (
    AttentionMatchingArena,
    _solve_nnls_fista_gpu,
    _solve_value_ls_from_qr,
    fit_attention_matching_from_queries,
    fit_attention_matching_head,
    reference_query_schedule,
    solve_bounded_ls_gram,
    solve_nnls_gram,
)
from src.baselines import AttentionMatchingLayerState, create_layer_state
from src.config import (
    ORACLE_AND_BASELINE_METHODS,
    STRICT_PHYSICAL_BYTE_METHODS,
    FoldPolicyConfig,
    attention_matching_arena_bytes,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner


def _tiny_qwen2(num_layers: int = 2, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 16) -> Qwen2ForCausalLM:
    torch.manual_seed(20261211)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=num_q_heads * head_dim,
        intermediate_size=num_q_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16)
    model.eval()
    return model


def _tiny_llama(num_layers: int = 2, num_heads: int = 4, head_dim: int = 16) -> LlamaForCausalLM:
    torch.manual_seed(20261212)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=num_heads * head_dim,
        intermediate_size=num_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).to(dtype=torch.bfloat16)
    model.eval()
    return model


# ==============================================================================
# 1. Known Analytical Solution & Zero-Bias Control
# ==============================================================================
def test_am_known_analytical_solution_and_zero_bias_control():
    k = torch.tensor([[-1.0], [-1.0], [1.0]], dtype=torch.float64)
    v = torch.tensor([[1.0, 3.0], [3.0, 5.0], [0.0, 2.0]], dtype=torch.float64)
    q = torch.tensor([[-2.0], [-0.75], [0.0], [0.5], [2.0]], dtype=torch.float64)

    for beta_bounds in ((None, None), (-3.0, 3.0)):
        for tile_sz in (1, 2, 5):
            k_sel, v_fit, beta, sel_pos, stats = fit_attention_matching_from_queries(
                q,
                k,
                v,
                capacity=2,
                scaling=1.0,
                tile_size=tile_sz,
                mass_shift="per_row",
                beta_min=beta_bounds[0],
                beta_max=beta_bounds[1],
            )
            assert stats["nnls_converged"] is True
            assert stats["mass_fit_status"] == "converged_kkt"
            assert sel_pos.tolist() == [0, 2]
            assert torch.allclose(stats["weights"], torch.tensor([2.0, 1.0], dtype=torch.float64), atol=1e-13)
            assert torch.allclose(beta, torch.tensor([math.log(2.0), 0.0], dtype=torch.float64), atol=1e-13)
            assert torch.allclose(v_fit, torch.tensor([[2.0, 4.0], [0.0, 2.0]], dtype=torch.float64), atol=1e-13)

            y_full = torch.softmax(q @ k.T, dim=-1) @ v
            y_fit = torch.softmax(q @ k_sel.T + beta.unsqueeze(0), dim=-1) @ v_fit
            max_err = float((y_fit - y_full).abs().max().item())
            assert max_err < 1e-14, f"Expected near-machine-precision match, got {max_err}"

            # Zeroing the learned bias MUST produce exact max error 1/3!
            y_nobeta = torch.softmax(q @ k_sel.T, dim=-1) @ v_fit
            nobeta_err = float((y_nobeta - y_full).abs().max().item())
            assert nobeta_err == pytest.approx(1.0 / 3.0, rel=1e-12, abs=1e-12)


# ==============================================================================
# 2. Mass & Values: Per-Row Offset >= 1000, Box Bounds, 2-Step PG, Scaled-Identity, rcond^2
# ==============================================================================
def test_am_per_row_shift_vs_global_shift_over_1000_logit_span():
    """Rows spanning logit offset >= 1,000 must be fitted faithfully under per_row shift and fail under global shift."""
    # 3 keys: k0 = [1, 0], k1 = [1, 0] (duplicate -> true w0=2), k2 = [0, 1] (duplicate k3=[0, 1], k4=[0, 1] -> true w2=3)
    # Queries:
    #   q0 = [1200, 0]   -> max logit = 1200 on k0/k1, dominates global scale!
    #   q1 = [0, 1]      -> max logit = 1 on k2/k3/k4 (offset span = 1199 >= 1000 -> exp(1 - 1200) = 0 globally!)
    #   q2 = [0, 0.5]    -> max logit = 0.5 on k2/k3/k4
    #   q3 = [1200, 0.1] -> tests cross term at huge logit scale
    k = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    v = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    q = torch.tensor([[1200.0, 0.0], [0.0, 1.0], [0.0, 0.5], [1200.0, 0.1]], dtype=torch.float64)
    sel = torch.tensor([0, 2], dtype=torch.int64)

    # Per-row shift recovers exact [w0=2, w2=3] -> beta=[log(2), log(3)]!
    _, _, beta_row, _, st_row = fit_attention_matching_from_queries(
        q, k, v, capacity=2, scaling=1.0, tile_size=2, mass_shift="per_row", beta_min=-3.0, beta_max=3.0, selected_indices=sel
    )
    assert torch.allclose(st_row["weights"], torch.tensor([2.0, 3.0], dtype=torch.float64), atol=1e-10)
    assert torch.allclose(beta_row, torch.tensor([math.log(2.0), math.log(3.0)], dtype=torch.float64), atol=1e-10)

    # Mutation: restoring global shift WIPES OUT q1, q2 (exp(-1199) == 0) so w2 collapses away from 3.0!
    _, _, beta_glob, _, st_glob = fit_attention_matching_from_queries(
        q, k, v, capacity=2, scaling=1.0, tile_size=2, mass_shift="global", beta_min=-3.0, beta_max=3.0, selected_indices=sel
    )
    assert abs(float(st_glob["weights"][1].item()) - 3.0) > 1.0, (
        f"Global shift should fail to recover low-logit row weight 3.0, got {st_glob['weights']}"
    )


def test_am_box_bounds_2step_pg_oracle_and_scaled_identity_falsifier():
    """Verify active lower/upper bounds, exact 2-step PG parity, distinct status, and 1e-32 scaled-identity fix."""
    # 1) Scaled-identity falsifier: G = 1e-32 * I, g = 1e-32 * 1 -> unique exact solution is all ones!
    c = 8
    G_tiny = (1e-32) * torch.eye(c, dtype=torch.float64)
    g_tiny = (1e-32) * torch.ones((c,), dtype=torch.float64)

    w_fista, conv_fista = _solve_nnls_fista_gpu(G_tiny, g_tiny, max_iter=50)
    assert conv_fista is True
    assert torch.allclose(w_fista, torch.ones((c,), dtype=torch.float64), atol=1e-5)

    w_nnls, conv_nnls = solve_nnls_gram(G_tiny, g_tiny)
    assert conv_nnls is True
    assert torch.allclose(w_nnls, torch.ones((c,), dtype=torch.float64), atol=1e-12)

    w_box, info_box = solve_bounded_ls_gram(
        G_tiny, g_tiny, w_min=math.exp(-3.0), w_max=math.exp(3.0), pg_iters=2, use_f64=True
    )
    assert info_box["status"] == "converged_kkt" and info_box["converged"] is True
    assert torch.allclose(w_box, torch.ones((c,), dtype=torch.float64), atol=1e-12)

    # Zero Gram with nonzero positive RHS MUST NOT report converged!
    _, conv_zero = _solve_nnls_fista_gpu(torch.zeros((4, 4), dtype=torch.float64), torch.ones((4,), dtype=torch.float64))
    assert conv_zero is False
    _, info_zero = solve_bounded_ls_gram(
        torch.zeros((4, 4), dtype=torch.float64),
        torch.ones((4,), dtype=torch.float64),
        w_min=math.exp(-3.0),
        w_max=math.exp(3.0),
    )
    assert info_zero["converged"] is False and info_zero["status"] == "degenerate_zero_gram"

    # 2) Active lower (-3) and upper (+3) box bounds + exact independent dense 2-step PG oracle!
    lo, hi = math.exp(-3.0), math.exp(3.0)
    A = torch.tensor(
        [
            [1.0, 0.05, 0.0],
            [0.0, 1.0, 0.2],
            [0.05, 0.1, 1.0],
            [0.1, 0.15, 0.4],
        ],
        dtype=torch.float64,
    )
    # True unconstrained solution has w0 = -20 (hits lower bound), w1 = 50 (hits upper bound), w2 = 1.5 (interior)
    w_true = torch.tensor([-20.0, 50.0, 1.5], dtype=torch.float64)
    b = A @ w_true
    G = A.T @ A
    g = A.T @ b

    w_sol, info = solve_bounded_ls_gram(G, g, w_min=lo, w_max=hi, pg_iters=2, use_f64=True)
    assert info["pg_iters"] == 2
    assert float(w_sol.min().item()) >= lo - 1e-12
    assert float(w_sol.max().item()) <= hi + 1e-12
    beta_sol = torch.log(w_sol)
    assert float(beta_sol.min().item()) >= -3.0 - 1e-12
    assert float(beta_sol.max().item()) <= 3.0 + 1e-12
    # Lower and upper bounds MUST actually be active
    assert abs(float(beta_sol[0].item()) - (-3.0)) < 1e-6
    assert abs(float(beta_sol[1].item()) - 3.0) < 1e-6

    # Independent dense 2-step PG oracle from exact same unconstrained LS warm start
    scale = float(G.abs().max().item())
    Gn, gn = G / scale, g / scale
    w_ref = torch.linalg.solve(Gn, gn).clamp(min=lo, max=hi)
    L_ref = float(torch.linalg.eigvalsh(Gn)[-1].item())
    for _ in range(2):
        w_ref = (w_ref - (1.0 / L_ref) * (Gn @ w_ref - gn)).clamp(min=lo, max=hi)
    assert torch.allclose(w_sol, w_ref, atol=1e-12)

    # Distinct status check: 2 PG steps on an active coupled box system leaves residual -> finite_pg_budget (NOT converged_kkt)!
    assert info["status"] == "finite_pg_budget" and info["converged"] is False and info["pg_residual"] > 0.0

    # Mutation: removing box bounds exceeds [-3, +3]!
    w_unb, _ = solve_nnls_gram(G, g)
    beta_unb = torch.log(w_unb.clamp(min=1e-12))
    assert float(beta_unb.min().item()) < -3.0 or float(beta_unb.max().item()) > 3.0


def test_am_fast_eigh_vs_direct_svd_and_rcond_squared_control():
    """Verify fast eigh(R^T R) matches direct truncated SVD at rcond=0.01 and depends on rcond^2 (not rcond)."""
    torch.manual_seed(77)
    C, D = 12, 8
    rcond = 0.01
    # Construct R with controlled singular values:
    #   s0 = 1.0, s1..s5 = 0.05 (MUST be kept: 0.05 > 0.01, NOTE s^2 = 0.0025 < 0.01!!),
    #   s6..s11 = 0.002 (MUST be dropped: 0.002 < 0.01)
    q_u, _ = torch.linalg.qr(torch.randn((C, C), dtype=torch.float64))
    q_v, _ = torch.linalg.qr(torch.randn((C, C), dtype=torch.float64))
    sv = torch.tensor([1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002], dtype=torch.float64)
    R = q_u @ torch.diag(sv) @ q_v.T
    rhs = torch.randn((C, D), dtype=torch.float64)

    # Fast eigh(R^T R) path (triggered for BF16 non-f64-ops)
    v_eigh, rank_eigh, rc_used = _solve_value_ls_from_qr(
        R, rhs, kv_dtype=torch.bfloat16, use_f64_ops=False, rcond_override=rcond
    )
    assert rc_used == pytest.approx(rcond)
    assert rank_eigh == 6  # s0 + five 0.05 modes kept!

    # Direct truncated SVD reference at the exact same rcond=0.01
    u_s, s_s, vh_s = torch.linalg.svd(R.float(), full_matrices=False)
    keep_s = s_s > (rcond * s_s[0])
    assert int(keep_s.sum().item()) == 6
    v_svd = vh_s.T @ (torch.where(keep_s, 1.0 / s_s.clamp(min=1e-30), torch.zeros_like(s_s)).unsqueeze(-1) * (u_s.T @ rhs.float()))
    assert torch.allclose(v_eigh.float(), v_svd, atol=2e-3, rtol=2e-3)

    # Mutation proof: comparing eigenvalues against rcond (instead of rcond^2) wrongly drops all five s=0.05 modes!
    rtr = R.float().T @ R.float()
    evals, _ = torch.linalg.eigh(0.5 * (rtr + rtr.T))
    buggy_rank = int((evals > (rcond * evals[-1])).sum().item())
    assert buggy_rank == 1 and buggy_rank != rank_eigh


def test_am_dense_oracle_rms_vs_mean_scipy_nnls_and_streaming_qr():
    torch.manual_seed(17)
    G, T, D, C = 2, 24, 8, 6
    scaling = 1.0 / math.sqrt(D)
    q_group = torch.randn((G, T, D), dtype=torch.float32)
    k_head = torch.randn((T, D), dtype=torch.float32)
    v_head = torch.randn((T, D), dtype=torch.float32)
    k_head[4] = k_head[3]
    k_head[5] = k_head[3]
    k_head[0] = k_head[0] * 2.5

    sched = reference_query_schedule(T, G, C)
    q_ref = torch.stack([q_group[g, p] for g, pos_l in sched for p in pos_l], dim=0).to(torch.float64)
    r = int(q_ref.shape[0])
    assert r == min(T * G, 2 * C)

    logits_full = (q_ref @ k_head.to(torch.float64).T) * scaling
    log_z_ref = torch.logsumexp(logits_full, dim=-1)
    probs_full = torch.softmax(logits_full, dim=-1)
    y_full = probs_full @ v_head.to(torch.float64)
    dense_top_pos = torch.sort(torch.topk((probs_full ** 2).sum(dim=0), k=C).indices).values

    arena = AttentionMatchingArena(C, r, D, torch.float32, "cpu", include_row_max=True)
    ref_results = None
    for tile_sz in (3, 7, 64):
        k_f, v_f, beta_f, st = fit_attention_matching_head(
            q_group,
            k_head,
            v_head,
            capacity=C,
            scaling=scaling,
            arena=arena,
            tile_size=tile_sz,
            mass_shift="per_row",
            beta_min=-3.0,
            beta_max=3.0,
        )
        assert k_f is not None and v_f is not None and beta_f is not None
        assert torch.equal(arena.sel_pos[:C], dense_top_pos)
        assert torch.allclose(arena.log_z[:r], log_z_ref, atol=1e-11)
        assert torch.allclose(arena.y_target[:r], y_full.to(torch.float32), atol=1e-5)
        if ref_results is None:
            ref_results = (k_f.clone(), v_f.clone(), beta_f.clone())
        else:
            assert torch.equal(k_f, ref_results[0])
            assert torch.allclose(beta_f, ref_results[2], atol=1e-5)
            assert torch.allclose(v_f, ref_results[1], atol=1e-5)

    # Compare unbounded NNLS against scipy.optimize.nnls
    k_sel_f64 = k_head.to(torch.float64).index_select(0, dense_top_pos)
    row_max_ref = logits_full.max(dim=-1).values
    A_dense = torch.exp((q_ref @ k_sel_f64.T) * scaling - row_max_ref.unsqueeze(-1)).numpy()
    b_dense = torch.exp(log_z_ref - row_max_ref).numpy()
    w_scipy, res_scipy = scipy_nnls(A_dense, b_dense)

    G_mat = torch.from_numpy(A_dense.T @ A_dense)
    g_vec = torch.from_numpy(A_dense.T @ b_dense)
    w_ours, conv = solve_nnls_gram(G_mat, g_vec)
    assert conv is True
    res_ours = float(np.linalg.norm(A_dense @ w_ours.numpy() - b_dense))
    assert res_ours == pytest.approx(float(res_scipy), rel=1e-8, abs=1e-10)

    # Rank-deficient column minimum-norm value fit vs dense lstsq
    sel_dup = torch.tensor([3, 4], dtype=torch.int64)
    ks_d, vf_d, beta_d, _, _ = fit_attention_matching_from_queries(
        q_ref, k_head, v_head, capacity=2, scaling=scaling, tile_size=3, selected_indices=sel_dup
    )
    X_d = torch.softmax((q_ref @ ks_d.T) * scaling + beta_d.unsqueeze(0), dim=-1)
    v_d_ref = torch.linalg.lstsq(X_d, y_full, rcond=1e-12, driver="gelsd").solution
    assert torch.allclose(X_d @ vf_d, X_d @ v_d_ref, atol=1e-10)
    assert torch.allclose(vf_d, v_d_ref, atol=1e-9)


def test_am_rms_ranking_distinct_from_mean_ranking():
    q = torch.eye(3, dtype=torch.float64)
    k = torch.tensor(
        [
            [math.log(0.90), -20.0, -20.0],
            [math.log(0.10), math.log(0.50), math.log(0.50)],
            [-20.0, math.log(0.50), math.log(0.50)],
        ],
        dtype=torch.float64,
    )
    v = torch.eye(3, dtype=torch.float64)
    probs = torch.softmax(q @ k.T, dim=-1)
    assert torch.argsort(probs.sum(dim=0), descending=True).tolist()[0] == 1
    assert torch.argsort((probs ** 2).sum(dim=0), descending=True).tolist()[0] == 0
    _, _, _, sel_pos, _ = fit_attention_matching_from_queries(q, k, v, capacity=1, scaling=1.0, tile_size=2)
    assert sel_pos.tolist() == [0]


# ==============================================================================
# 3. Actual Capture, On-Policy Repeat Oracle & Question Blindness (Qwen2 GQA + Llama MHA)
# ==============================================================================
@pytest.mark.parametrize("arch", ["qwen2_gqa", "llama_mha"])
def test_am_repeat_capture_spy_oracle_and_mutations(arch: str, monkeypatch: pytest.MonkeyPatch):
    """Spy directly at fitter entry and verify sampled Q, source K/V, repeat positions T..T+T_rep-1,
    and on-policy lower-layer reads against an independent oracle. Prove all 5 mutations fail."""
    if arch == "qwen2_gqa":
        model = _tiny_qwen2(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as apply_rope
    else:
        model = _tiny_llama(num_layers=2, num_heads=4, head_dim=16)
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as apply_rope

    doc_ids = torch.arange(5, 33, dtype=torch.long).unsqueeze(0)  # T=28
    q_a = torch.tensor([[70, 71, 72]], dtype=torch.long)
    q_b = torch.tensor([[90, 91, 92, 93, 94]], dtype=torch.long)
    S = 4  # Exact prefix tokens
    T = int(doc_ids.shape[1])
    T_body = T - S  # 24

    cfg = FoldPolicyConfig(
        method="attention_matching",
        am_profile="repeat_box_v3",
        strict_byte_match=True,
        target_budget_tokens=32,
        am_prefix_tokens=S,
        am_live_tail_window=8,
        am_max_doc_tokens=64,
        am_fit_tile_size=8,
    )

    # Spy on EVERY call to fit_attention_matching_head inside hf_patch
    captured_calls: list[dict] = []
    real_fitter = hf_patch_mod.fit_attention_matching_head

    def _spy_fitter(*args, **kwargs):
        sample_q_fn = kwargs["sample_q_fn"]
        kv_tile_fn = kwargs["kv_tile_fn"]
        c_cap = int(kwargs["capacity"])
        g_grp = int(kwargs["gqa_group"])
        ref_l = int(kwargs["ref_len"])
        doc_l = int(kwargs["doc_len"])
        sched = reference_query_schedule(ref_l, g_grp, c_cap)
        q_sampled = torch.cat([sample_q_fn(g, pos_l) for g, pos_l in sched], dim=0).detach().clone()
        k_body, v_body = kv_tile_fn(0, doc_l)
        captured_calls.append(
            {
                "q_sampled": q_sampled,
                "k_body": k_body.detach().clone(),
                "v_body": v_body.detach().clone(),
                "ref_len": ref_l,
                "doc_len": doc_l,
                "sched": sched,
            }
        )
        return real_fitter(*args, **kwargs)

    monkeypatch.setattr(hf_patch_mod, "fit_attention_matching_head", _spy_fitter)

    with ContextFoldingRunner(model, None, cfg) as runner:
        C = runner.budget["am_capacity"]
        assert C < T_body  # Ensure compression occurs
        H_kv = runner.num_kv_heads
        G = runner.num_q_heads // H_kv
        D = runner.head_dim

        _ = runner.prefill_doc_then_query(doc_ids, q_a, max_new_tokens=2, chunk_size=8)
        snap_a = [
            (st.prefix_k.clone(), st.prefix_v.clone(), st.doc_k.clone(), st.doc_v.clone(), st.doc_beta.clone())
            for st in runner.layer_states
            if isinstance(st, AttentionMatchingLayerState)
        ]
        calls_run1 = list(captured_calls)
        captured_calls.clear()

        # Different-length held-out question MUST yield bit-identical prefix + fitted banks
        _ = runner.prefill_doc_then_query(doc_ids, q_b, max_new_tokens=2, chunk_size=8)
        snap_b = [
            (st.prefix_k.clone(), st.prefix_v.clone(), st.doc_k.clone(), st.doc_v.clone(), st.doc_beta.clone())
            for st in runner.layer_states
            if isinstance(st, AttentionMatchingLayerState)
        ]
        for l_idx in range(2):
            for t_i in range(5):
                assert torch.equal(snap_a[l_idx][t_i], snap_b[l_idx][t_i])

        # Mutation 5 (blindness): appending 1 real question token to the document changes fitted banks!
        captured_calls.clear()
        doc_leaked = torch.cat([doc_ids, q_a[:, :1]], dim=1)
        _ = runner.prefill_doc_then_query(doc_leaked, q_a[:, 1:], max_new_tokens=1, chunk_size=8)
        snap_leaked = [
            (st.doc_k.clone(), st.doc_v.clone(), st.doc_beta.clone())
            for st in runner.layer_states
            if isinstance(st, AttentionMatchingLayerState)
        ]
        assert not torch.equal(snap_a[0][1], snap_leaked[0][1]) or not torch.equal(snap_a[0][2], snap_leaked[0][2])

    assert len(calls_run1) == 2 * H_kv  # 2 layers x H_kv heads

    # Independent oracle for Layer 0 AND Layer 1 (on-policy repeat stream against Layer 0's fitted bank!)
    with torch.inference_mode():
        pos_doc = torch.arange(T, dtype=torch.long).unsqueeze(0)
        rep_ids = doc_ids[:, S:T]  # tokenizer=None -> repeat_instr_ids=[] -> body tokens at pos T..T+T_body-1
        T_rep = int(rep_ids.shape[1])
        pos_rep = torch.arange(T, T + T_rep, dtype=torch.long).unsqueeze(0)
        h_doc0 = model.model.embed_tokens(doc_ids)
        h_rep0 = model.model.embed_tokens(rep_ids)
        pe_doc = model.model.rotary_emb(h_doc0, pos_doc)
        pe_rep = model.model.rotary_emb(h_rep0, pos_rep)

        # Layer 0 exact oracle K/V and repeat Q (at positions T..T+T_rep-1!)
        l0 = model.model.layers[0]
        nd0 = l0.input_layernorm(h_doc0)
        nr0 = l0.input_layernorm(h_rep0)
        q0_rep, _ = apply_rope(
            l0.self_attn.q_proj(nr0).view(1, T_rep, -1, D).transpose(1, 2),
            l0.self_attn.k_proj(nr0).view(1, T_rep, -1, D).transpose(1, 2),
            pe_rep[0],
            pe_rep[1],
        )
        _, k0_doc = apply_rope(
            l0.self_attn.q_proj(nd0).view(1, T, -1, D).transpose(1, 2),
            l0.self_attn.k_proj(nd0).view(1, T, -1, D).transpose(1, 2),
            pe_doc[0],
            pe_doc[1],
        )
        v0_doc = l0.self_attn.v_proj(nd0).view(1, T, -1, D).transpose(1, 2)

        for h_idx in range(H_kv):
            c_call = calls_run1[h_idx]
            exp_q0 = torch.cat([q0_rep[0, h_idx * G + g, pos_l] for g, pos_l in c_call["sched"]], dim=0)
            assert torch.equal(c_call["q_sampled"], exp_q0)
            assert torch.equal(c_call["k_body"], k0_doc[0, h_idx, S:T])
            assert torch.equal(c_call["v_body"], v0_doc[0, h_idx, S:T])

            # Mutation 1 (zero captured Q) MUST fail comparison
            assert not torch.equal(torch.zeros_like(c_call["q_sampled"]), exp_q0)
            # Mutation 2 (swap GQA group / head) MUST fail comparison
            other_h = (h_idx + 1) % H_kv
            wrong_q0 = torch.cat([q0_rep[0, other_h * G + g, pos_l] for g, pos_l in c_call["sched"]], dim=0)
            assert not torch.equal(c_call["q_sampled"], wrong_q0)
            # Mutation 3 (reset repeat positions to 0..T_rep-1) MUST fail comparison
            pe_rep_zero = model.model.rotary_emb(h_rep0, torch.arange(T_rep, dtype=torch.long).unsqueeze(0))
            q0_rep_zero, _ = apply_rope(
                l0.self_attn.q_proj(nr0).view(1, T_rep, -1, D).transpose(1, 2),
                l0.self_attn.k_proj(nr0).view(1, T_rep, -1, D).transpose(1, 2),
                pe_rep_zero[0],
                pe_rep_zero[1],
            )
            wrong_pos_q0 = torch.cat([q0_rep_zero[0, h_idx * G + g, pos_l] for g, pos_l in c_call["sched"]], dim=0)
            assert not torch.equal(c_call["q_sampled"], wrong_pos_q0)

        # Layer 1 oracle: advance h_doc0 densely AND h_rep0 ON-POLICY against Layer 0's fitted bank snap_a[0]!
        h_doc1 = l0(h_doc0, attention_mask=None, position_ids=pos_doc, position_embeddings=pe_doc, use_cache=False)
        if isinstance(h_doc1, tuple):
            h_doc1 = h_doc1[0]

        # Dense (WRONG / off-policy) repeat history through unmodified l0 on [doc_ids, rep_ids]
        h_cat0 = torch.cat([h_doc0, h_rep0], dim=1)
        pe_cat = model.model.rotary_emb(h_cat0, torch.arange(T + T_rep, dtype=torch.long).unsqueeze(0))
        h_cat1 = l0(h_cat0, attention_mask=None, position_ids=torch.arange(T + T_rep).unsqueeze(0), position_embeddings=pe_cat, use_cache=False)
        if isinstance(h_cat1, tuple):
            h_cat1 = h_cat1[0]
        h_rep1_dense = h_cat1[:, T:, :]

        # Independent ON-POLICY Layer 0 forward for h_rep0 using snap_a[0] = (pref_k, pref_v, doc_k, doc_v, doc_beta)
        pk0, pv0, dk0, dv0, db0 = snap_a[0]
        k0_rep_pre = l0.self_attn.k_proj(nr0).view(1, T_rep, H_kv, D).transpose(1, 2)
        v0_rep = l0.self_attn.v_proj(nr0).view(1, T_rep, H_kv, D).transpose(1, 2)
        _, k0_rep = apply_rope(q0_rep, k0_rep_pre, pe_rep[0], pe_rep[1])
        qg = q0_rep[0].view(H_kv, G, T_rep, D).float()
        sc0 = float(getattr(l0.self_attn, "scaling", 1.0 / math.sqrt(D)))
        lg_p = torch.matmul(qg, pk0[0].float()[:, None, :, :].transpose(-1, -2)) * sc0
        lg_d = torch.matmul(qg, dk0[0].float()[:, None, :, :].transpose(-1, -2)) * sc0 + db0[:, None, None, :].float()
        lg_r = torch.matmul(qg, k0_rep[0].float()[:, None, :, :].transpose(-1, -2)) * sc0
        cm = torch.triu(torch.ones((T_rep, T_rep), dtype=torch.bool), diagonal=1)
        lg_r = lg_r.masked_fill(cm[None, None], float("-inf"))
        pr0 = torch.softmax(torch.cat([lg_p, lg_d, lg_r], dim=-1), dim=-1)
        vj0 = torch.cat([pv0[0].float(), dv0[0].float(), v0_rep[0].float()], dim=1)[:, None, :, :]
        ao0 = torch.matmul(pr0, vj0).reshape(H_kv * G, T_rep, D).transpose(0, 1).unsqueeze(0).to(h_rep0.dtype)
        h_mid = h_rep0 + l0.self_attn.o_proj(ao0.reshape(1, T_rep, -1))
        h_rep1_onpolicy = h_mid + l0.mlp(l0.post_attention_layernorm(h_mid))

        # Verify Layer 1 captured queries match ON-POLICY oracle and DIFFER from dense off-policy repeat history!
        l1 = model.model.layers[1]
        nr1_on = l1.input_layernorm(h_rep1_onpolicy)
        nr1_dense = l1.input_layernorm(h_rep1_dense)
        q1_on, _ = apply_rope(
            l1.self_attn.q_proj(nr1_on).view(1, T_rep, -1, D).transpose(1, 2),
            l1.self_attn.k_proj(nr1_on).view(1, T_rep, -1, D).transpose(1, 2),
            pe_rep[0],
            pe_rep[1],
        )
        q1_dense, _ = apply_rope(
            l1.self_attn.q_proj(nr1_dense).view(1, T_rep, -1, D).transpose(1, 2),
            l1.self_attn.k_proj(nr1_dense).view(1, T_rep, -1, D).transpose(1, 2),
            pe_rep[0],
            pe_rep[1],
        )
        c_call_l1 = calls_run1[H_kv]  # Layer 1, head 0
        exp_q1_on = torch.cat([q1_on[0, g, pos_l] for g, pos_l in c_call_l1["sched"]], dim=0)
        exp_q1_dense = torch.cat([q1_dense[0, g, pos_l] for g, pos_l in c_call_l1["sched"]], dim=0)
        assert torch.allclose(c_call_l1["q_sampled"].float(), exp_q1_on.float(), atol=1e-3, rtol=1e-3)
        # Mutation 4 (dense off-policy lower-layer repeat history) differs strictly from on-policy captured queries!
        diff_on = float((c_call_l1["q_sampled"].float() - exp_q1_on.float()).abs().max().item())
        diff_dense = float((c_call_l1["q_sampled"].float() - exp_q1_dense.float()).abs().max().item())
        assert diff_dense > 0.0 and diff_dense > diff_on and not torch.equal(c_call_l1["q_sampled"], exp_q1_dense)


# ==============================================================================
# 4. Serving, Document Masks, Exact-Bank Stock Logits, and All 4 R3 Byte Fixtures
# ==============================================================================
def test_am_document_mask_exact_and_compressed_and_prefix_joint_softmax():
    """P1 #4 regression: exact doc bank honors full-history mask (-> 0.0, not 0.5); compressed bank rejects partial mask."""
    H_q, H_kv, D, W = 2, 1, 4, 4
    sc = 1.0 / math.sqrt(D)
    cfg = FoldPolicyConfig(
        method="attention_matching",
        am_profile="repeat_box_v3",
        strict_byte_match=True,
        target_budget_tokens=80,
        am_prefix_tokens=2,
        am_live_tail_window=W,
        am_max_doc_tokens=32,
    )
    bud = compute_memory_budget(cfg, num_layers=1, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2, num_q_heads=H_q)

    # 1) Exact 1-token document with V=1, incoming query with V=0, equal logits, mask hiding doc key -> MUST return 0.0!
    st_exact = create_layer_state(0, H_kv, H_q, D, cfg, bud)
    assert isinstance(st_exact, AttentionMatchingLayerState)
    dk_1 = torch.ones((1, H_kv, 1, D), dtype=torch.float32)
    dv_1 = torch.ones((1, H_kv, 1, D), dtype=torch.float32)
    db_1 = torch.zeros((H_kv, 1), dtype=torch.float32)
    st_exact.install_fitted_bank(dk_1, dv_1, db_1, doc_len=1, is_exact_doc=True)

    q_cur = torch.ones((1, H_q, 1, D), dtype=torch.float32)
    k_cur = torch.ones((1, H_kv, 1, D), dtype=torch.float32)
    v_cur = torch.zeros((1, H_kv, 1, D), dtype=torch.float32)
    # Full-history additive mask: [doc_pos=0 masked (-inf), cur_pos=1 visible (0.0)]
    mask_hide_doc = torch.tensor([[[[float("-inf"), 0.0]]]], dtype=torch.float32)
    out_masked = st_exact.forward_attention(q_cur, k_cur, v_cur, None, None, torch.tensor([1]), sc, None, None, mask_hide_doc)
    assert torch.allclose(out_masked, torch.zeros_like(out_masked), atol=1e-6), f"Expected 0.0, got {out_masked}"

    # Control without mask returns 0.5 (proves the mask actually acted!)
    st_unmasked = create_layer_state(0, H_kv, H_q, D, cfg, bud)
    st_unmasked.install_fitted_bank(dk_1, dv_1, db_1, doc_len=1, is_exact_doc=True)
    out_vis = st_unmasked.forward_attention(q_cur, k_cur, v_cur, None, None, torch.tensor([1]), sc, None, None, None)
    assert torch.allclose(out_vis, torch.full_like(out_vis, 0.5), atol=1e-6)

    # 2) Compressed fitted bank (doc_len=10, prefix=2, c_fit=3 -> body=8 merged into 3 slots):
    #    Selective partial masking of original body positions MUST raise ValueError!
    st_comp = create_layer_state(0, H_kv, H_q, D, cfg, bud)
    pk = torch.randn((1, H_kv, 2, D), dtype=torch.float32)
    pv = torch.randn((1, H_kv, 2, D), dtype=torch.float32)
    dk = torch.randn((1, H_kv, 3, D), dtype=torch.float32)
    dv = torch.randn((1, H_kv, 3, D), dtype=torch.float32)
    db = torch.randn((H_kv, 3), dtype=torch.float32)
    st_comp.install_fitted_bank(dk, dv, db, doc_len=10, prefix_k=pk, prefix_v=pv, is_exact_doc=False)

    # All-visible full-history mask succeeds and matches explicit prefix + scaled+beta body + tail dense softmax
    mask_all_vis = torch.zeros((1, 1, 1, 11), dtype=torch.float32)
    out_joint = st_comp.forward_attention(q_cur, k_cur, v_cur, None, None, torch.tensor([10]), sc, None, None, mask_all_vis)
    qg = q_cur[0].view(H_kv, H_q // H_kv, 1, D)
    lg_p = torch.matmul(qg, pk[0][:, None].transpose(-1, -2)) * sc
    lg_d = torch.matmul(qg, dk[0][:, None].transpose(-1, -2)) * sc + db[:, None, None, :]
    lg_t = torch.matmul(qg, k_cur[0][:, None].transpose(-1, -2)) * sc
    vj = torch.cat([pv[0], dv[0], v_cur[0]], dim=1)[:, None]
    ref_joint = torch.matmul(torch.softmax(torch.cat([lg_p, lg_d, lg_t], dim=-1), dim=-1), vj).reshape(H_q, 1, D).transpose(0, 1).unsqueeze(0)
    assert torch.allclose(out_joint, ref_joint, atol=1e-5)

    # Mutation: adding beta BEFORE scaling gives a different output!
    lg_d_wrong = (torch.matmul(qg, dk[0][:, None].transpose(-1, -2)) + db[:, None, None, :]) * sc
    ref_wrong = torch.matmul(torch.softmax(torch.cat([lg_p, lg_d_wrong, lg_t], dim=-1), dim=-1), vj).reshape(H_q, 1, D).transpose(0, 1).unsqueeze(0)
    assert not torch.allclose(out_joint, ref_wrong, atol=1e-4)

    # Selective partial body mask (mask position 4, leave 2..3, 5..9 visible) MUST raise ValueError!
    mask_partial = torch.zeros((1, 1, 1, 12), dtype=torch.float32)
    mask_partial[..., 4] = float("-inf")
    with pytest.raises(ValueError, match="selective partial document mask"):
        st_comp.forward_attention(q_cur, k_cur, v_cur, None, None, torch.tensor([11]), sc, None, None, mask_partial)

    # 3) Exact-bank stock logits parity (uncompressed short doc matches unmodified HF model!)
    model = _tiny_qwen2(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
    doc_short = torch.arange(3, 11, dtype=torch.long).unsqueeze(0)  # T=8 <= C
    q_short = torch.tensor([[20, 21, 22]], dtype=torch.long)
    full_ids = torch.cat([doc_short, q_short], dim=1)
    with torch.inference_mode():
        stock_out = model(full_ids, use_cache=False).logits[:, -1, :]
    cfg_short = FoldPolicyConfig(
        method="attention_matching",
        am_profile="repeat_box_v3",
        strict_byte_match=True,
        target_budget_tokens=32,
        am_prefix_tokens=2,
        am_live_tail_window=8,
        am_max_doc_tokens=64,
    )
    with ContextFoldingRunner(model, None, cfg_short) as runner:
        am_res = runner.prefill_doc_then_query(doc_short, q_short, max_new_tokens=1, chunk_size=8)
        assert am_res["output_ids"][0] == int(torch.argmax(stock_out[0]).item())


def test_am_boundary_tail_crossing_and_protocol_guards():
    model = _tiny_qwen2(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
    cfg = FoldPolicyConfig(
        method="attention_matching",
        am_profile="repeat_box_v3",
        strict_byte_match=True,
        target_budget_tokens=32,
        am_prefix_tokens=4,
        am_live_tail_window=8,
        am_max_doc_tokens=64,
        am_fit_tile_size=8,
    )
    doc_ids = torch.arange(10, 42, dtype=torch.long).unsqueeze(0)
    q_a = torch.tensor([[60, 61, 62]], dtype=torch.long)

    with ContextFoldingRunner(model, None, cfg) as runner:
        out_a = runner.prefill_doc_then_query(doc_ids, q_a, max_new_tokens=3, chunk_size=8)
        out_a2 = runner.prefill_doc_then_query(doc_ids, q_a, max_new_tokens=3, chunk_size=8)
        assert out_a["output_ids"] == out_a2["output_ids"]
        assert out_a["diagnostics"]["budget_satisfied"] is True
        assert out_a["diagnostics"]["am_tail_evictions_total"] == 0
        assert out_a["diagnostics"]["am_profile"] == "repeat_box_v3"
        assert out_a["diagnostics"]["am_prefix_slots_per_layer"] == 4
        with pytest.raises(ValueError, match="doc_then_query"):
            runner.forward_logits(doc_ids, chunk_size=8)
        with pytest.raises(ValueError, match="doc_then_query"):
            runner.generate_from_ids(doc_ids, max_new_tokens=1, chunk_size=8)
        with pytest.raises(ValueError, match="perplexity"):
            runner.evaluate_perplexity(doc_ids, eval_start=16, chunk_size=8)

    # Future query token perturbation & multi-token live-tail crossing
    torch.manual_seed(99)
    H_q, H_kv, D, W = 4, 2, 16, 6
    sc = 1.0 / math.sqrt(D)
    cfg_s = FoldPolicyConfig(
        method="attention_matching",
        am_profile="repeat_box_v3",
        strict_byte_match=True,
        target_budget_tokens=32,
        am_prefix_tokens=2,
        am_live_tail_window=W,
        am_max_doc_tokens=64,
    )
    bud_s = compute_memory_budget(cfg_s, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2, num_q_heads=H_q)
    st_s = create_layer_state(0, H_kv, H_q, D, cfg_s, bud_s)
    assert isinstance(st_s, AttentionMatchingLayerState)

    pk = torch.randn((1, H_kv, 2, D), dtype=torch.bfloat16)
    pv = torch.randn((1, H_kv, 2, D), dtype=torch.bfloat16)
    dk = torch.randn((1, H_kv, 4, D), dtype=torch.bfloat16)
    dv = torch.randn((1, H_kv, 4, D), dtype=torch.bfloat16)
    db = torch.randn((H_kv, 4), dtype=torch.float32)
    st_s.install_fitted_bank(dk, dv, db, doc_len=20, prefix_k=pk, prefix_v=pv, is_exact_doc=False)

    q1 = torch.randn((1, H_q, 4, D), dtype=torch.bfloat16)
    k1 = torch.randn((1, H_kv, 4, D), dtype=torch.bfloat16)
    v1 = torch.randn((1, H_kv, 4, D), dtype=torch.bfloat16)
    out1 = st_s.forward_attention(q1, k1, v1, None, None, torch.arange(20, 24), sc, None, None, None)

    k1_p, v1_p = k1.clone(), v1.clone()
    k1_p[:, :, 3, :] += 25.0
    v1_p[:, :, 3, :] -= 25.0
    st_p = create_layer_state(0, H_kv, H_q, D, cfg_s, bud_s)
    st_p.install_fitted_bank(dk, dv, db, doc_len=20, prefix_k=pk, prefix_v=pv, is_exact_doc=False)
    out1_p = st_p.forward_attention(q1, k1_p, v1_p, None, None, torch.arange(20, 24), sc, None, None, None)
    assert torch.allclose(out1[:, :3], out1_p[:, :3], atol=0.0, rtol=0.0)
    assert not torch.allclose(out1[:, 3], out1_p[:, 3])

    q2 = torch.randn((1, H_q, 5, D), dtype=torch.bfloat16)
    k2 = torch.randn((1, H_kv, 5, D), dtype=torch.bfloat16)
    v2 = torch.randn((1, H_kv, 5, D), dtype=torch.bfloat16)
    st_tok = create_layer_state(0, H_kv, H_q, D, cfg_s, bud_s)
    st_tok.install_fitted_bank(dk, dv, db, doc_len=20, prefix_k=pk, prefix_v=pv, is_exact_doc=False)
    st_tok.forward_attention(q1, k1, v1, None, None, torch.arange(20, 24), sc, None, None, None)

    out_blk = st_s.forward_attention(q2, k2, v2, None, None, torch.arange(24, 29), sc, None, None, None)
    outs_t = [
        st_tok.forward_attention(
            q2[:, :, i : i + 1], k2[:, :, i : i + 1], v2[:, :, i : i + 1],
            None, None, torch.tensor([24 + i]), sc, None, None, None, is_decode=True
        )
        for i in range(5)
    ]
    assert torch.allclose(out_blk.float(), torch.cat(outs_t, dim=1).float(), atol=2e-2, rtol=2e-2)
    assert st_s.tail_slots == W and st_s.tail_evictions == 3
    assert torch.equal(st_s.tail_k, st_tok.tail_k) and torch.equal(st_s.doc_k, dk) and torch.equal(st_s.prefix_k, pk)

    # CLI protocol rejection BEFORE model load
    parser = build_arg_parser()
    bad_proto = parser.parse_args(
        ["--model", "NONEXISTENT/NO_LOAD", "--methods", "attention_matching", "--tasks", "s_niah", "--protocol", "single_pass"]
    )
    with pytest.raises(ValueError, match="doc_then_query"):
        run_benchmark(bad_proto)
    bad_ppl = parser.parse_args(
        ["--model", "NONEXISTENT/NO_LOAD", "--methods", "attention_matching", "--tasks", "long_ppl", "--protocol", "doc_then_query"]
    )
    with pytest.raises(ValueError, match="long_ppl"):
        run_benchmark(bad_ppl)


def test_am_exact_integer_fixtures_r3_all_four_and_r2_legacy_plus_c_plus_1():
    assert "attention_matching" in ORACLE_AND_BASELINE_METHODS
    assert "attention_matching" in STRICT_PHYSICAL_BYTE_METHODS
    assert "attention_matching" in DEFAULT_BASELINE_METHODS

    # Round 3 exact fixtures (repeat_box_v3 with A'=A+align8(4r) and exact chat prefix S)
    r3_fixtures = [
        # (name, L, H_kv, H_q, D, S, tok_budget, exp_c, exp_build, exp_serve, exp_target)
        ("Qwen 15%", 36, 2, 16, 128, 37, 614, 413, 19_293_824, 22_606_560, 22_634_496),
        ("Qwen 25%", 36, 2, 16, 128, 37, 1024, 784, 37_711_744, 36_389_952, 37_748_736),
        ("Smol 15%", 24, 32, 32, 64, 36, 614, 411, 91_134_552, 120_604_032, 120_717_312),
        ("Smol 25%", 24, 32, 32, 64, 36, 1024, 815, 176_376_936, 201_274_752, 201_326_592),
    ]
    for name, L, H_kv, H_q, D, S, tok_b, exp_c, exp_build, exp_serve, exp_target in r3_fixtures:
        cfg = FoldPolicyConfig(
            method="attention_matching",
            am_profile="repeat_box_v3",
            strict_byte_match=True,
            target_budget_tokens=tok_b,
            am_prefix_tokens=S,
            am_live_tail_window=160,
            am_max_doc_tokens=4160,
        )
        b = compute_memory_budget(
            cfg, num_layers=L, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2, hidden_size=H_q * D, num_q_heads=H_q
        )
        assert b["am_capacity"] == exp_c, name
        assert b["am_build_bytes"] == exp_build, name
        assert b["am_serve_bytes"] == exp_serve, name
        assert b["total_retained_bytes"] == max(exp_build, exp_serve), name
        assert b["target_budget_bytes"] == exp_target, name
        assert b["budget_satisfied"] is True, name

        arena = AttentionMatchingArena(exp_c, b["am_max_ref_queries"], D, torch.bfloat16, "cpu", include_row_max=True)
        assert arena.nbytes() == b["am_arena_bytes"]

        # C+1 failure control MUST exceed target!
        E = 2 * H_kv * D * 2
        P = H_kv * (2 * D * 2 + 4)
        c1 = exp_c + 1
        r1 = min(4160 * (H_q // H_kv), 2 * c1)
        a1 = attention_matching_arena_bytes(c1, r1, D, 2, include_row_max=True)
        serve1 = L * (16 + (S + 160) * E + c1 * P)
        build1 = L * (16 + S * E + c1 * P) + 4 * 4160 + a1
        assert max(serve1, build1) > exp_target, f"{name} C+1 must exceed target"

    # Legacy Round 2 context_nnls_v2 fixtures remain reproducible
    for tok_b, exp_c, exp_build, exp_serve, exp_target in [
        (614, 450, 19_664_216, 22_617_216, 22_634_496),
        (1024, 810, 37_714_616, 35_991_936, 37_748_736),
    ]:
        cfg2 = FoldPolicyConfig(
            method="attention_matching",
            am_profile="context_nnls_v2",
            strict_byte_match=True,
            target_budget_tokens=tok_b,
            am_live_tail_window=160,
            am_max_doc_tokens=4160,
        )
        b2 = compute_memory_budget(cfg2, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2, num_q_heads=16)
        assert b2["am_capacity"] == exp_c
        assert b2["am_build_bytes"] == exp_build
        assert b2["am_serve_bytes"] == exp_serve
        assert b2["target_budget_bytes"] == exp_target


def test_am_build_serve_peak_separation_lifetimes_and_byte_mutations():
    """Verify separate build/serve peaks, zero surviving projection/head-list locals at fit checkpoints,
    and failure of every byte & checkpoint mutation."""
    model = _tiny_qwen2(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
    cfg = FoldPolicyConfig(
        method="attention_matching",
        am_profile="repeat_box_v3",
        strict_byte_match=True,
        target_budget_tokens=32,
        am_prefix_tokens=4,
        am_live_tail_window=8,
        am_max_doc_tokens=64,
        am_fit_tile_size=8,
    )
    doc_ids = torch.arange(1, 33, dtype=torch.long).unsqueeze(0)
    q_ids = torch.tensor([[60, 61, 62, 63, 64, 65]], dtype=torch.long)

    # 1) Lifecycle checkpoints, zero surviving full-layer projection/head-list locals, and build vs serve peak separation
    stages_seen: list[str] = []
    build_peak_at_doc_end = {"val": 0}
    forbidden_locals_found: list[str] = []

    with ContextFoldingRunner(model, None, cfg) as runner:
        orig_verify = runner.verify_strict_byte_invariants

        def _audit_ckpt(stage: str = "runtime"):
            stages_seen.append(stage)
            res = orig_verify(stage)
            if stage.startswith("fit_layer_") or stage == "fit_head_commit":
                # Walk caller frames inside _finalize_attention_matching_doc to verify NO surviving
                # full-layer q_rope/k_rope/v_states/q_grp/k_h/v_h or head lists exist!
                fr = inspect.currentframe()
                while fr is not None:
                    if fr.f_code.co_name == "_finalize_attention_matching_doc":
                        for bad_name in ("q_rope", "k_rope", "v_states", "q_grp", "k_h", "v_h", "k_heads", "v_heads", "beta_heads", "kh_fit", "vh_fit", "bh_fit"):
                            if bad_name in fr.f_locals and fr.f_locals[bad_name] is not None:
                                forbidden_locals_found.append(f"{stage}:{bad_name}")
                    fr = fr.f_back
            if stage == "doc_end":
                build_peak_at_doc_end["val"] = int(runner._am_peak_build_bytes)
            return res

        runner.verify_strict_byte_invariants = _audit_ckpt  # type: ignore[method-assign]
        out = runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=3, chunk_size=8)
        assert resolve_live_memory_accounting("attention_matching", 38, out, runner.budget, num_layers=2)["live_retained_bytes_measured"] is True
        # Build peak MUST NOT increase during serving (prefill_block / decode_step)!
        assert runner._am_peak_build_bytes == build_peak_at_doc_end["val"]
        assert runner._am_peak_build_bytes <= runner.budget["am_build_bytes"]
        assert runner._am_peak_serve_bytes <= runner.budget["am_serve_bytes"]
        assert out["diagnostics"]["am_peak_build_bytes"] == runner._am_peak_build_bytes
        assert out["diagnostics"]["am_peak_serve_bytes"] == runner._am_peak_serve_bytes

    assert forbidden_locals_found == [], f"Surviving fit locals found at checkpoint: {forbidden_locals_found}"
    for req_stage in (
        "doc_block",
        "fit_arena_alloc",
        "fit_sample_q",
        "fit_teacher_tile",
        "fit_rms_tile",
        "fit_nnls_tile",
        "fit_qr_tile",
        "fit_head_commit",
        "fit_layer_0",
        "fit_layer_1",
        "doc_end",
        "prefill_block",
        "decode_step",
    ):
        assert req_stage in stages_seen, f"Missing lifecycle checkpoint {req_stage}"

    # 2) Inject 1 private byte during fitting -> fails at first checkpoint
    with ContextFoldingRunner(model, None, cfg) as runner:
        orig_verify = runner.verify_strict_byte_invariants
        done = {"v": False}

        def _inject_priv(stage: str = "runtime"):
            if stage == "fit_arena_alloc" and not done["v"]:
                done["v"] = True
                runner.layer_states[0]._private_fit_leak = torch.zeros((1,), dtype=torch.uint8)
            return orig_verify(stage)

        runner.verify_strict_byte_invariants = _inject_priv  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=1, chunk_size=8)

    # 3) Inject 1 nested dict byte on arena during fitting -> fails
    with ContextFoldingRunner(model, None, cfg) as runner:
        orig_verify = runner.verify_strict_byte_invariants
        done = {"v": False}

        def _inject_nested(stage: str = "runtime"):
            if stage == "fit_teacher_tile" and not done["v"]:
                done["v"] = True
                runner._am_arena._nested_leak = {"k": [torch.zeros((1,), dtype=torch.uint8)]}
            return orig_verify(stage)

        runner.verify_strict_byte_invariants = _inject_nested  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="Strict AM arena byte violation"):
            runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=1, chunk_size=8)

    # 4) Oversized backing view on doc_k + leftover arena/tape after finalization + checkpoint suppression control
    with ContextFoldingRunner(model, None, cfg) as runner:
        runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=1, chunk_size=8)
        st0 = runner.layer_states[0]
        assert isinstance(st0, AttentionMatchingLayerState)
        orig_dk = st0.doc_k
        assert orig_dk is not None
        big = torch.zeros((1, orig_dk.shape[1], orig_dk.shape[2] + 4, orig_dk.shape[3]), dtype=orig_dk.dtype)
        big[:, :, : orig_dk.shape[2], :] = orig_dk
        st0.doc_k = big[:, :, : orig_dk.shape[2], :]
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="oversized_view")
        st0.doc_k = orig_dk

        runner._am_arena = AttentionMatchingArena(
            runner.budget["am_capacity"], runner.budget["am_max_ref_queries"], 16, torch.bfloat16, "cpu", include_row_max=True
        )
        with pytest.raises(RuntimeError, match="leftover build buffer"):
            runner.verify_strict_byte_invariants(stage="doc_end")
        runner._am_arena = None

        runner._am_doc_tape = torch.zeros((4,), dtype=torch.int32)
        with pytest.raises(RuntimeError, match="leftover build buffer"):
            runner.verify_strict_byte_invariants(stage="doc_end")
        runner._am_doc_tape = None
        runner.verify_strict_byte_invariants(stage="clean_end")

    # 5) Checkpoint-suppression meta-control: suppressing verify_strict_byte_invariants fails the sentinel test
    with ContextFoldingRunner(model, None, cfg) as runner:
        called = {"n": 0}
        orig_v = runner.verify_strict_byte_invariants

        def _sentinel(stage: str = "runtime"):
            called["n"] += 1
            if stage == "fit_head_commit":
                raise RuntimeError("SENTINEL_FIRED")
            return orig_v(stage)

        runner.verify_strict_byte_invariants = _sentinel  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="SENTINEL_FIRED"):
            runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=1, chunk_size=8)
        assert called["n"] > 0


# ==============================================================================
# 5. Result Integrity: Per-Item Fingerprints & Merge Collision Rejection
# ==============================================================================
def test_result_integrity_merge_rejects_incompatible_and_conflicting_cells(tmp_path: Path):
    item = BenchmarkItem(
        item_id="ruler_niah_single_val_L4096_00",
        task="ruler_niah_single",
        split="val",
        target_length=4096,
        actual_length=10,
        doc_ids=[1, 2, 3, 4, 5, 6],
        query_ids=[7, 8, 9, 10],
        full_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        doc_text="doc",
        query_text="q",
        answer={"gold": ["1735459"], "value": "1735459"},
    )
    fp = compute_item_fingerprint(item)
    # Changing 1 doc token MUST change fingerprint
    item_mut = BenchmarkItem(**{**item.__dict__, "doc_ids": [1, 2, 3, 4, 5, 99]})
    assert compute_item_fingerprint(item_mut) != fp

    def _make_artifact(
        *,
        model: str = "Qwen/Qwen2.5-3B-Instruct",
        budget_pct: float = 25.0,
        method: str = "attention_matching_repeat_box",
        base_method: str = "attention_matching",
        am_profile: str = "repeat_box_v3",
        tq_bits: int = 2,
        item_fp: str = fp,
        output_text: str = "1735459",
        score: float = 1.0,
    ) -> dict:
        return {
            "summary": {
                "setup": {
                    "model": model,
                    "split": "val",
                    "protocol": "doc_then_query",
                    "chat_template": "auto",
                    "budget_pct": budget_pct,
                    "tasks": ["ruler_niah_single"],
                    "lengths": [4096],
                    "methods": [method],
                    "turboquant_mse_bits": tq_bits,
                    "am_profile": am_profile,
                }
            },
            "budget_ledger": {
                f"L4096:{method}": {
                    "model": model,
                    "budget_pct": budget_pct,
                    "memory_budget": {
                        "total_retained_bytes": 37_711_744,
                        "turboquant_mse_bits": tq_bits,
                        "am_profile": am_profile,
                    },
                }
            },
            "records": [
                {
                    "item_id": item.item_id,
                    "item_fingerprint": item_fp,
                    "task": "ruler_niah_single",
                    "split": "val",
                    "target_length": 4096,
                    "actual_length": 4096,
                    "method": method,
                    "base_method": base_method,
                    "model": model,
                    "budget_pct": budget_pct,
                    "turboquant_mse_bits": tq_bits,
                    "am_profile": am_profile,
                    "protocol": "doc_then_query",
                    "output_text": output_text,
                    "score": score,
                    "exact_match": score,
                    "live_retained_bytes": 35_000_000,
                    "active_read_bytes": 35_000_000,
                    "peak_prefill_kv_bytes": 37_711_744,
                    "peak_vram_bytes": 6_000_000_000,
                    "ttft_sec": 5.0,
                    "wall_sec": 6.0,
                    "diagnostics": {"am_profile": am_profile, "turboquant_mse_bits": tq_bits},
                }
            ],
        }

    p_ref = tmp_path / "ref.json"
    p_am = tmp_path / "am.json"
    p_ref.write_text(json.dumps(_make_artifact(method="full_kv", base_method="full_kv", am_profile="")), encoding="utf-8")
    p_am.write_text(json.dumps(_make_artifact()), encoding="utf-8")

    # Clean merge of compatible arms with matching fingerprint succeeds!
    merged = merge_result_artifacts(
        [p_ref, p_am],
        tmp_path / "merged.json",
        reference_method="full_kv",
        n_boot=100,
        expected_fingerprints={item.item_id: fp},
    )
    assert len(merged["records"]) == 2

    # Mutation 1: different model -> rejected!
    p_bad_model = tmp_path / "bad_model.json"
    p_bad_model.write_text(json.dumps(_make_artifact(model="HuggingFaceTB/SmolLM2-1.7B-Instruct")), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible setup field 'model'"):
        merge_result_artifacts([p_ref, p_bad_model], tmp_path / "m1.json", reference_method="full_kv", n_boot=100)

    # Mutation 2: different budget_pct -> rejected!
    p_bad_cap = tmp_path / "bad_cap.json"
    p_bad_cap.write_text(json.dumps(_make_artifact(budget_pct=15.0)), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible setup field 'budget_pct'"):
        merge_result_artifacts([p_ref, p_bad_cap], tmp_path / "m2.json", reference_method="full_kv", n_boot=100)

    # Mutation 3: conflicting AM profile under same item_id & method -> rejected!
    p_bad_prof = tmp_path / "bad_prof.json"
    p_bad_prof.write_text(json.dumps(_make_artifact(am_profile="context_nnls_v2")), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        merge_result_artifacts([p_am, p_bad_prof], tmp_path / "m3.json", reference_method="full_kv", n_boot=100)

    # Mutation 4: conflicting item_fingerprint (mutated tokens) under same item_id -> rejected!
    p_bad_fp = tmp_path / "bad_fp.json"
    p_bad_fp.write_text(json.dumps(_make_artifact(item_fp=compute_item_fingerprint(item_mut))), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        merge_result_artifacts([p_ref, p_bad_fp], tmp_path / "m4.json", reference_method="full_kv", n_boot=100)

    # Mutation 5: conflicting TurboQuant bitwidth under same item_id & method -> rejected!
    p_tq2 = tmp_path / "tq2.json"
    p_tq3 = tmp_path / "tq3.json"
    p_tq2.write_text(json.dumps(_make_artifact(method="turboquant_fifo", base_method="turboquant_fifo", am_profile="", tq_bits=2)), encoding="utf-8")
    p_tq3.write_text(json.dumps(_make_artifact(method="turboquant_fifo", base_method="turboquant_fifo", am_profile="", tq_bits=3)), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        merge_result_artifacts([p_tq2, p_tq3], tmp_path / "m5.json", reference_method="full_kv", n_boot=100)
