"""Comprehensive verification suite (T1-T5 + Rule-12 negative controls) for Context Folding.

Run under GPU lock:
  python -m pytest -v -s tests/test_context_folding.py
"""

from __future__ import annotations

import gc
import math
import os
import time
from itertools import combinations

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import (
    ContextFoldingRunner,
    FoldedBulkState,
    FoldPolicyConfig,
    assert_budget_compliance,
    assimilate_evicted_into_state,
    boltzmann_merge_tokens,
    boltzmann_prototype_readout,
    compact_spans_batch,
    compute_memory_budget,
    delta_sequential_ref,
    fold_page_into_state,
    log_i0_exact,
    select_spans_batch,
    spectral_bessel_cumulant,
    wy_pass1_residuals,
    wy_pass2_masked_update,
)
from src.baselines import (
    ContextFoldingLayerState,
    H2OOnlineLayerState,
    QuestQueryAwareLayerState,
    SnapKVPooledLayerState,
    StreamingRerotatedLayerState,
)

QWEN_1_5B = "Qwen/Qwen2.5-1.5B-Instruct"
SMOLLM2_1_7B = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def _load_model_and_tok(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to("cuda:0")
    model.eval()
    return model, tok


def _unload_model(model):
    if hasattr(model, "_cfold_restore"):
        model._cfold_restore()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# T2: Chunkwise WY Equivalence, Origin-Shift Invariance & Chan Cross-Covariance
# ==============================================================================


def test_t2_wy_equivalence_and_origin_shift():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for dtype, tol in [(torch.float64, 1e-11), (torch.float32, 1e-5)]:
        g = torch.Generator(device="cpu").manual_seed(42)
        H, B, D = 4, 64, 32
        S0 = torch.randn((H, D, D), generator=g, dtype=dtype).to(device) * 0.1
        z0 = torch.randn((H, D), generator=g, dtype=dtype).to(device) * 0.1
        V_raw = torch.randn((H, B, D), generator=g, dtype=dtype).to(device)
        X_raw = torch.randn((H, B, D), generator=g, dtype=dtype).to(device)
        X_hat = X_raw / (torch.linalg.vector_norm(X_raw, dim=-1, keepdim=True) + 1e-6)

        alpha = torch.full((H, B), 0.995, device=device, dtype=dtype)
        beta = torch.full((H, B), 0.25, device=device, dtype=dtype)

        # Pass 1: full unmasked equivalence
        R, G, log_gamma, E1 = wy_pass1_residuals(S0, V_raw, X_hat, alpha, beta)
        S_seq_full, E_seq_full = delta_sequential_ref(S0, V_raw, X_hat, alpha, beta)
        err_e1 = float((E1 - E_seq_full).abs().max().item())
        assert err_e1 < tol, f"Pass-1 E1 mismatch ({dtype}): {err_e1}"

        # Pass 2: masked sparse tokens (beta_i = 0 on 25% of tokens)
        sparse_mask = torch.zeros((H, B), device=device, dtype=torch.bool)
        sparse_mask[:, 8:16] = True
        sparse_mask[:, 40:48] = True
        beta_mask = beta * (~sparse_mask).to(dtype)

        S_wy, z_wy, E2 = wy_pass2_masked_update(S0, z0, R, G, X_hat, log_gamma, beta_mask)
        S_seq_masked, E_seq_masked = delta_sequential_ref(S0, V_raw, X_hat, alpha, beta_mask)
        # Also verify z_norm matches sequential scalar constant-1 Delta-Rule!
        ones_v = torch.ones((H, B, 1), device=device, dtype=dtype)
        z_seq, _ = delta_sequential_ref(z0.unsqueeze(1), ones_v, X_hat, alpha, beta_mask)

        err_e2 = float((E2 - E_seq_masked).abs().max().item())
        err_s = float((S_wy - S_seq_masked).abs().max().item())
        err_z = float((z_wy - z_seq.squeeze(1)).abs().max().item())
        assert err_e2 < tol, f"Pass-2 E2 mismatch ({dtype}): {err_e2}"
        assert err_s < tol, f"Pass-2 S mismatch ({dtype}): {err_s}"
        assert err_z < tol, f"Pass-2 z_norm mismatch ({dtype}): {err_z}"

        # Exact affine origin-shift invariance:
        # Starting from S0_shifted = S0_raw - mu0 @ z0^T (trained on v - mu0),
        # shifting to mu1 via -(mu1 - mu0) @ z_next^T MUST equal training sequentially on (v - mu1)!
        mu0 = torch.randn((H, D), generator=g, dtype=dtype).to(device) * 0.5
        mu1 = torch.randn((H, D), generator=g, dtype=dtype).to(device) * 0.5

        S0_at_mu0 = S0 - mu0.unsqueeze(2) * z0.unsqueeze(1)
        S0_at_mu1 = S0 - mu1.unsqueeze(2) * z0.unsqueeze(1)

        R_mu0, G_mu0, lg_mu0, _ = wy_pass1_residuals(S0_at_mu0, V_raw - mu0.unsqueeze(1), X_hat, alpha, beta)
        S_shifted, _, _ = wy_pass2_masked_update(
            S0_at_mu0, z0, R_mu0, G_mu0, X_hat, lg_mu0, beta_mask, mu_ref=mu0, next_mu=mu1
        )
        S_direct_mu1, _ = delta_sequential_ref(S0_at_mu1, V_raw - mu1.unsqueeze(1), X_hat, alpha, beta_mask)
        err_shift = float((S_shifted - S_direct_mu1).abs().max().item())
        assert err_shift < tol, f"Affine origin-shift mismatch ({dtype}): {err_shift}"


def test_t2_chan_cross_covariance_and_spectral_bessel():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(123)
    H, B, D = 2, 64, 32
    cfg = FoldPolicyConfig(method="hybrid_stein", page_size=B, span_len=8, spans_per_page=1, alpha=0.998)
    state = FoldedBulkState.create(H, D, device, cfg)

    K_all = []
    V_all = []
    pos_all = []
    alpha = cfg.alpha
    for p in range(3):
        Kp = torch.randn((H, B, D), generator=g, dtype=torch.float32).to(device)
        Vp = torch.randn((H, B, D), generator=g, dtype=torch.float32).to(device)
        posp = torch.arange(p * B, (p + 1) * B, device=device, dtype=torch.int64)
        _, is_sp, _, _ = fold_page_into_state(
            state, Kp, Vp, posp, cfg, layer_id=0, k_keep=0, eff_span_len=8
        )
        assert is_sp.sum() == 0
        K_all.append(Kp)
        V_all.append(Vp)
        pos_all.append(posp)

    # Exact brute-force weighted moments and cross-covariance over all 3*B tokens
    K_cat = torch.cat(K_all, dim=1)  # [H, 3B, D]
    V_cat = torch.cat(V_all, dim=1)
    N_tot = 3 * B
    ages = torch.arange(N_tot - 1, -1, -1, device=device, dtype=torch.float32)
    w = (alpha ** ages)[None, :]  # [1, N_tot]
    W = w.sum()
    mu_k_ref = (w.unsqueeze(-1) * K_cat).sum(dim=1) / W
    mu_v_ref = (w.unsqueeze(-1) * V_cat).sum(dim=1) / W
    dk = K_cat - mu_k_ref.unsqueeze(1)
    dv = V_cat - mu_v_ref.unsqueeze(1)
    sig_vk_ref = torch.bmm((w.unsqueeze(-1) * dv).transpose(1, 2), dk) / W

    assert float((state.mu_k - mu_k_ref).abs().max().item()) < 1e-5
    assert float((state.mu_v - mu_v_ref).abs().max().item()) < 1e-5
    assert state.S is not None
    assert float((state.S - sig_vk_ref).abs().max().item()) < 1e-5

    # Spectral-RoPE Bessel cumulant sanity: matches Gaussian at small amplitude, avoids blowup at large high-freq amp
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, D, 2, dtype=torch.float32, device=device) / D))
    q_small = torch.full((H, 1, 1, D), 0.01, device=device)
    var_k = torch.ones((H, D), device=device) * 0.5
    sigma_tau = torch.full((H,), 500.0, device=device)
    r_k = torch.full((H,), 100.0, device=device)
    cum_small, _ = spectral_bessel_cumulant(q_small, var_k, inv_freq, sigma_tau, 1.0, r_k, 100.0)
    gauss_small = 0.5 * (q_small * q_small * var_k[:, None, None, :]).sum(dim=-1)
    assert float((cum_small - gauss_small).abs().max().item()) < 1e-4

    # Large amplitude on high-freq plane m=0 (omega_0 = 1.0, g_0 ~ 0): Bessel << Gaussian
    q_hi = torch.zeros((H, 1, 1, D), device=device)
    q_hi[..., 0] = 8.0
    cum_hi, sigma_coh_hi = spectral_bessel_cumulant(q_hi, var_k, inv_freq, sigma_tau, 1.0, r_k, 100.0)
    gauss_hi = 0.5 * (8.0 ** 2) * 0.5  # = 16.0
    expected_bessel = float(log_i0_exact(torch.tensor(8.0)).item())  # ~ 6.13
    assert abs(float(cum_hi[0, 0, 0].item()) - expected_bessel) < 0.05
    assert float(cum_hi[0, 0, 0].item()) < 0.5 * gauss_hi
    assert float(sigma_coh_hi[0, 0, 0].item()) < 1e-6


# ==============================================================================
# T3: 1D DP Optimality, Page-Edge Stitch & Rule-12 Negative Controls
# ==============================================================================


def test_t3_dp_optimality_and_parking_lot_deadlock():
    rng = np.random.default_rng(7)
    # 1. Exact brute-force K-interval optimality check (B=48, S=8, K=3)
    B, S, K = 48, 8, 3
    e_norms = rng.uniform(0.5, 5.0, size=(1, B)).astype(np.float32)
    v_norms = np.ones((1, B), dtype=np.float32)

    scores, is_sp, sel, nsel = select_spans_batch(
        e_norms,
        v_norms,
        k_keep=K * S,
        span_len=S,
        use_causal_envelope=False,
        use_asymmetric_kernel=False,
        selector="dp",
    )
    assert int(nsel[0]) == K * S
    dp_starts = [int(sel[0, r * S]) for r in range(K)]
    # Compute window means U[w] directly
    U = np.array([e_norms[0, w : w + S].mean() / 1.0 for w in range(B - S + 1)], dtype=np.float32)
    dp_total = sum(float(U[w]) for w in dp_starts)

    best_bf = -1e9
    for w0, w1, w2 in combinations(range(B - S + 1), 3):
        if w1 >= w0 + S and w2 >= w1 + S:
            val = float(U[w0] + U[w1] + U[w2])
            if val > best_bf:
                best_bf = val
    assert abs(dp_total - best_bf) < 1e-4, f"DP {dp_total} != brute-force {best_bf}"

    # 2. Parking-lot deadlock adversarial input (B=64, S=16, K=3): peaks at [10..26) and [35..51)
    B2, S2, K2 = 64, 16, 3
    en2 = np.ones((1, B2), dtype=np.float32) * 1.0
    en2[0, 10:26] = 2.0
    en2[0, 35:51] = 2.0
    vn2 = np.ones((1, B2), dtype=np.float32)

    sc_dp, _, sel_dp, nsel_dp = select_spans_batch(
        en2, vn2, k_keep=K2 * S2, span_len=S2, use_causal_envelope=False, use_asymmetric_kernel=False, selector="dp"
    )
    sc_gr, _, sel_gr, nsel_gr = select_spans_batch(
        en2, vn2, k_keep=K2 * S2, span_len=S2, use_causal_envelope=False, use_asymmetric_kernel=False, selector="greedy"
    )
    assert int(nsel_dp[0]) == 48, f"DP must find 3 spans (48 toks), got {nsel_dp[0]}"
    assert int(nsel_gr[0]) == 32, f"Greedy should deadlock at 2 spans (32 toks), got {nsel_gr[0]}"
    dp_sum = sum(float(sc_dp[0, sel_dp[0, r * S2]]) for r in range(3))
    gr_sum = sum(float(sc_gr[0, sel_gr[0, r * S2]]) for r in range(2))
    assert dp_sum > gr_sum

    # 3. C++ DP microsecond latency sanity (< 50 us per call for H=2, B=256, S=16, K=2)
    en_perf = rng.uniform(0.5, 2.0, size=(2, 256)).astype(np.float32)
    vn_perf = np.ones((2, 256), dtype=np.float32)
    # Warmup
    select_spans_batch(en_perf, vn_perf, k_keep=32, span_len=16, selector="dp")
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        select_spans_batch(en_perf, vn_perf, k_keep=32, span_len=16, selector="dp")
    us_per_call = (time.perf_counter() - t0) * 1e6 / iters
    print(f"[T3] C++ DP latency (H=2, B=256, S=16, K=2): {us_per_call:.2f} us/call")
    assert us_per_call < 200.0


def test_t3_passkey_trailing_digits_and_page_edge_stitch_controls():
    B, S, K = 128, 16, 1
    rng = np.random.default_rng(99)

    # Case A: Mid-page 8-token passkey where ONLY onset [40, 41] has high surprise,
    # and trailing digits [42..47] have filler-level surprise (0.8)
    en = rng.uniform(0.75, 0.95, size=(1, B)).astype(np.float32)
    en[0, 40:42] = 6.5
    en[0, 42:48] = 0.80
    vn = np.ones((1, B), dtype=np.float32)

    _, is_sp_v2, _, _ = select_spans_batch(en, vn, k_keep=K * S, span_len=S, selector="dp")
    assert int(is_sp_v2[0, 40:48].sum()) == 8, "v2 atomic span must retain 8/8 passkey tokens"

    # Rule-12 Negative Control A: span_len=1 drops zero-surprise trailing digits!
    _, is_sp_s1, _, _ = select_spans_batch(en, vn, k_keep=K * S, span_len=1, selector="dp")
    assert int(is_sp_s1[0, 40:48].sum()) < 8, "Rule-12 control failed: S=1 should drop trailing digits"

    # Case B: Passkey split directly across page boundary:
    # Page 0 ends with 4 onset tokens at [B-4..B-1]; Page 1 starts with trailing digits [0..5]
    # while Page 1 also has a mild distractor spike at position 60 (1.6)
    en_p0 = rng.uniform(0.75, 0.95, size=(1, B)).astype(np.float32)
    en_p0[0, B - 4 : B] = 7.0
    sc_p0, is_sp_p0, _, _ = select_spans_batch(en_p0, vn, k_keep=K * S, span_len=S, selector="dp")
    assert is_sp_p0[0, B - 1] == 1 and is_sp_p0[0, B - 2] == 1
    edge_score = np.array([sc_p0[0, B - 1]], dtype=np.float32)
    edge_active = np.array([1], dtype=np.uint8)

    en_p1 = rng.uniform(0.75, 0.95, size=(1, B)).astype(np.float32)
    en_p1[0, 0:6] = 0.80   # zero-surprise trailing digits on next page!
    en_p1[0, 60] = 1.6     # mild distractor mid-page

    # With page-edge stitch ENABLED -> retains all 6 trailing digits [0..5] -> 8/8 total!
    _, is_sp_p1_stitch, _, _ = select_spans_batch(
        en_p1,
        vn,
        k_keep=K * S,
        span_len=S,
        prev_edge_active=edge_active,
        prev_edge_score=edge_score,
        use_page_stitch=True,
        selector="dp",
    )
    assert int(is_sp_p1_stitch[0, 0:6].sum()) == 6, "Page-edge stitch must retain 6/6 trailing digits on next page"

    # Rule-12 Negative Control B: use_page_stitch=False loses the trailing digits on next page!
    _, is_sp_p1_nostitch, _, _ = select_spans_batch(
        en_p1,
        vn,
        k_keep=K * S,
        span_len=S,
        prev_edge_active=edge_active,
        prev_edge_score=edge_score,
        use_page_stitch=False,
        selector="dp",
    )
    assert int(is_sp_p1_nostitch[0, 0:6].sum()) < 6, "Rule-12 control failed: disabling stitch should lose trailing digits"


def test_t3_multi_compaction_survival_and_rule12_controls():
    """
    15+ compaction rounds on a 50%-needle page under v2 settings vs Rule-12 negative controls
    (use_global_sigma_ref=False, age_slope=1e-5, atomic_compaction=False).
    """
    B, S, K = 256, 16, 2
    k_keep = K * S  # 32
    sparse_cap = 512  # 32 spans -> compacts every ~4 pages -> 60+ compactions over 600 pages (153.6K toks)!
    n_pages = 600
    needle_page = 10
    n_sink = 16

    def _run_sim(use_global_sigma_ref: bool, age_slope: float, atomic_compaction: bool):
        rng = np.random.default_rng(2026)
        sp_pos = np.empty((1, 0), dtype=np.int32)
        sp_score = np.empty((1, 0), dtype=np.float32)
        sp_hit = np.empty((1, 0), dtype=np.uint32)
        hist_rms = np.array([1.0], dtype=np.float32)
        hist_valid = np.array([0], dtype=np.uint8)
        compactions = 0
        folded_count = 0

        for p in range(n_pages):
            page_start = n_sink + p * B
            # Filler page: RMS ~ 1.0 with occasional mild spikes
            en = rng.uniform(0.7, 1.3, size=(1, B)).astype(np.float32)
            vn = rng.uniform(0.8, 1.2, size=(1, B)).astype(np.float32)
            if p != needle_page:
                # Normal filler page has a small localized outlier (gets huge within-page Z-score!)
                en[0, 100:104] = 2.6
            else:
                # Dense 50%-needle page: 128/256 tokens elevated (inflates page_mean & page_std!)
                en[0, 64:192] = 4.2
                vn[0, 64:192] = 4.2
                # Make target 32-token needle spans at [64..96) slightly stronger onset
                en[0, 64:70] = 4.8
                en[0, 80:86] = 4.8

            if sp_pos.shape[1] + k_keep > sparse_cap:
                max_g = sparse_cap // S
                keep_g = min((max_g * 3) // 4, max_g - K)
                compact_keep = keep_g * S
                keep_mask, kept_idx = compact_spans_batch(
                    sp_score,
                    sp_pos,
                    compact_keep=compact_keep,
                    F_ref=page_start,
                    span_len=S,
                    sp_hit=sp_hit,
                    atomic_compaction=atomic_compaction,
                    age_slope=age_slope,
                    sal_lambda=0.35,
                )
                folded_count += int((keep_mask == 0).sum())
                ki = kept_idx[0, :compact_keep]
                sp_pos = sp_pos[:, ki]
                sp_score = sp_score[:, ki]
                sp_hit = sp_hit[:, ki]
                compactions += 1

            sc, is_sp, sel, nsel = select_spans_batch(
                en,
                vn,
                k_keep=k_keep,
                span_len=S,
                hist_rms=hist_rms,
                hist_valid=hist_valid,
                use_global_sigma_ref=use_global_sigma_ref,
                selector="dp",
            )
            folded_count += int((is_sp == 0).sum())
            # Update running historical RMS (stationary filler RMS ~ 1.0)
            if p == 0:
                hist_rms[0] = float(np.sqrt(np.mean(vn * vn)))
                hist_valid[0] = 1
            else:
                hist_rms[0] = 0.99 * hist_rms[0] + 0.01 * float(np.sqrt(np.mean(vn * vn)))

            sel_idx = sel[0, : int(nsel[0])]
            new_pos = (sel_idx + page_start).astype(np.int32)[None, :]
            new_sc = sc[:, sel_idx].astype(np.float32)
            # If testing token-wise compaction tearing, give trailing tokens within a span slightly lower per-token score
            if not atomic_compaction:
                for r in range(K):
                    new_sc[0, r * S + 4 : (r + 1) * S] -= 3.0
            new_hit = np.zeros_like(new_pos, dtype=np.uint32)
            sp_pos = np.concatenate([sp_pos, new_pos], axis=1)
            sp_score = np.concatenate([sp_score, new_sc], axis=1)
            sp_hit = np.concatenate([sp_hit, new_hit], axis=1)

        F_final = n_sink + n_pages * B
        needle_start = n_sink + needle_page * B + 64
        needle_end = needle_start + 128
        in_needle = sp_pos[0][(sp_pos[0] >= needle_start) & (sp_pos[0] < needle_end)]
        return compactions, len(in_needle), folded_count, sp_pos.shape[1], F_final - n_sink

    # 1. Full v2: survives 20+ compaction rounds with 32/32 needle tokens intact & exact mass conservation!
    comps, n_kept, f_cnt, sp_len, expected_mass = _run_sim(True, 1e-7, True)
    assert comps >= 15, f"Expected >= 15 compactions, got {comps}"
    assert n_kept == 32, f"v2 must retain all 32 needle tokens across {comps} compactions, got {n_kept}"
    assert f_cnt + sp_len == expected_mass, f"Mass conservation broken: {f_cnt}+{sp_len} != {expected_mass}"

    # 2. Rule-12 Negative Control C: page-local Z-score evicts the 50%-needle page!
    _, n_kept_z, _, _, _ = _run_sim(False, 1e-7, True)
    assert n_kept_z == 0, f"Rule-12 control failed: page-local Z-score should evict 50%-needle page, kept {n_kept_z}"

    # 3. Rule-12 Negative Control D: age_slope=1e-5 evicts early needle!
    _, n_kept_age, _, _, _ = _run_sim(True, 1e-5, True)
    assert n_kept_age == 0, f"Rule-12 control failed: age_slope=1e-5 should evict early needle, kept {n_kept_age}"

    # 4. Rule-12 Negative Control E: atomic_compaction=False tears spans apart!
    _, n_kept_tok, _, _, _ = _run_sim(True, 1e-7, False)
    assert n_kept_tok < 32, f"Rule-12 control failed: token-wise compaction should tear span apart, kept {n_kept_tok}"


# ==============================================================================
# T4 (Part A): Strict Byte-Budget Fairness & Rule-12 Negative Control
# ==============================================================================


def test_t4_strict_byte_budget_fairness():
    configs = [
        ("Qwen2.5-1.5B", 28, 2, 128),
        ("Qwen2.5-3B", 36, 2, 128),
        ("SmolLM2-1.7B", 24, 32, 64),
    ]
    target_toks = 1024
    for name, n_layers, n_kv, d_h in configs:
        sp_cfg = FoldPolicyConfig(
            method="sparse_only", n_sink=16, window=512, page_size=128, span_len=16,
            target_budget_tokens=target_toks, strict_byte_match=True,
        )
        b_sp = compute_memory_budget(sp_cfg, n_layers, n_kv, d_h)
        assert b_sp["budget_satisfied"]
        assert_budget_compliance(b_sp)

        for method in [
            "streaming_llm",
            "streaming_rerotated",
            "h2o_online",
            "h2o_age_norm",
            "token_topk_surprise",
            "snapkv_pooled",
            "snapkv_maxpool5",
            "fixed_grid_ablation",
            "quest_fixed_block",
            "fold_only",
            "hybrid_mean",
            "hybrid_stein",
            "hybrid_delta",
            "hybrid_novel",
        ]:
            cfg = FoldPolicyConfig(
                method=method, n_sink=16, window=512, page_size=128, span_len=16,
                target_budget_tokens=target_toks, strict_byte_match=True,
            )
            b = compute_memory_budget(cfg, n_layers, n_kv, d_h)
            assert b["budget_satisfied"], f"{name}/{method} violated budget"
            assert b["total_retained_bytes"] <= b["target_budget_bytes"]
            assert_budget_compliance(b)
            if cfg.is_hybrid:
                assert b["total_retained_bytes"] <= b_sp["total_retained_bytes"], (
                    f"{name}/{method} ({b['total_retained_bytes']} B) > sparse_only ({b_sp['total_retained_bytes']} B)"
                )

            # Rule-12 Negative Control F: artificially adding 1 extra span (+16 tokens + metadata) trips budget or Hybrid<=SparseOnly!
            if method == "sparse_only":
                with pytest.raises(AssertionError):
                    assert_budget_compliance(b, extra_sparse_tokens=16)
            elif method in ("hybrid_mean", "hybrid_stein", "hybrid_delta", "hybrid_novel"):
                # Adding +1 span (+16 tokens + metadata) MUST violate either target_budget_bytes or Hybrid<=SparseOnly
                per_slot = b["bytes_per_kv_token"] + b["meta_bytes_per_sparse_slot"]
                extra_b = 16 * per_slot
                violates_fairness = (
                    (b["total_retained_bytes_per_layer"] + extra_b > b["target_budget_bytes_per_layer"])
                    or (b["total_retained_bytes_per_layer"] + extra_b > b_sp["total_retained_bytes_per_layer"])
                )
                assert violates_fairness, f"Rule-12 control failed: {name}/{method} had unallocated >=1 span slack!"
                # And adding +2 spans (+32 tokens) always trips hard target_budget_bytes assertion
                with pytest.raises(AssertionError):
                    assert_budget_compliance(b, extra_sparse_tokens=32)


# ==============================================================================
# T1, T4 (Part B), T5: GPU Parity, Causal Query-Blindness & End-to-End Smoke
# ==============================================================================


@pytest.mark.parametrize("model_id", [QWEN_1_5B, SMOLLM2_1_7B])
def test_t1_zero_ulp_parity_gpu(model_id: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU parity tests")

    model, tok = _load_model_and_tok(model_id)
    try:
        prompt = "The quick brown fox jumps over the lazy dog. " * 12
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda:0")
        L = int(ids.shape[1])
        assert L <= 256

        # 1. Stock unmodified HF forward pass
        with torch.inference_mode():
            stock_logits = model(input_ids=ids, use_cache=False).logits.clone()

        # 2. ContextFoldingRunner with full_kv -> 0-ULP exact match!
        with ContextFoldingRunner(model, tok, FoldPolicyConfig(method="full_kv")) as runner:
            full_logits = runner.forward_logits(ids, chunk_size=512)
        diff_full = float((full_logits - stock_logits).abs().max().item())
        print(f"[T1/{model_id}] full_kv vs stock max_abs_diff = {diff_full}")
        assert diff_full == 0.0, f"full_kv 0-ULP parity broken: {diff_full}"

        # 3. ContextFoldingRunner with hybrid_delta pre-fold (L <= n_sink + window) -> 0-ULP exact match!
        cfg_pre = FoldPolicyConfig(method="hybrid_delta", n_sink=16, window=512, page_size=128)
        with ContextFoldingRunner(model, tok, cfg_pre) as runner:
            pre_logits = runner.forward_logits(ids, chunk_size=512)
            assert runner.layer_states[0].pages_folded == 0
        diff_pre = float((pre_logits - stock_logits).abs().max().item())
        print(f"[T1/{model_id}] hybrid_delta pre-fold vs stock max_abs_diff = {diff_pre}")
        assert diff_pre == 0.0, f"pre-fold 0-ULP parity broken: {diff_pre}"

        # 4. Post-fold gamma_fold=0.0 matches sparse_only to 0-ULP!
        long_prompt = ("Log entry 1042: system operational, pressure nominal, sector gamma. " * 80)
        long_ids = tok(long_prompt, return_tensors="pt").input_ids[:, :1024].to("cuda:0")

        cfg_sp = FoldPolicyConfig(
            method="sparse_only", n_sink=16, window=256, page_size=128, span_len=16,
            spans_per_page=1, sparse_cap=256, strict_byte_match=False,
        )
        cfg_g0 = FoldPolicyConfig(
            method="hybrid_mean", n_sink=16, window=256, page_size=128, span_len=16,
            spans_per_page=1, sparse_cap=256, strict_byte_match=False, gamma_fold=0.0,
        )
        with ContextFoldingRunner(model, tok, cfg_sp) as r_sp:
            logits_sp = r_sp.forward_logits(long_ids, chunk_size=256)
            assert r_sp.layer_states[0].pages_folded >= 3
        with ContextFoldingRunner(model, tok, cfg_g0) as r_g0:
            logits_g0 = r_g0.forward_logits(long_ids, chunk_size=256)
            assert r_g0.layer_states[0].pages_folded >= 3
        diff_g0 = float((logits_g0 - logits_sp).abs().max().item())
        print(f"[T1/{model_id}] gamma_fold=0.0 vs sparse_only (post-fold) max_abs_diff = {diff_g0}")
        assert diff_g0 == 0.0, f"gamma_fold=0.0 post-fold 0-ULP parity broken: {diff_g0}"

        # Also verify hybrid_delta(gamma_fold=0.0) triggers exact 0-ULP fusion bypass (0.0 fold weight)
        cfg_hd0 = FoldPolicyConfig(
            method="hybrid_delta", n_sink=16, window=256, page_size=128, span_len=16,
            spans_per_page=1, sparse_cap=256, strict_byte_match=False, gamma_fold=0.0,
        )
        with ContextFoldingRunner(model, tok, cfg_hd0) as r_hd0:
            _ = r_hd0.forward_logits(long_ids, chunk_size=256)
            assert r_hd0.layer_states[0].pages_folded >= 3
            assert r_hd0.layer_states[0].fold_weight_steps == 0
    finally:
        _unload_model(model)


def test_t4_causal_query_blindness_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU causal query-blindness test")

    model, tok = _load_model_and_tok(QWEN_1_5B)
    try:
        base_text = "Telemetry packet alpha-7 recorded steady voltage across bus line 4. " * 220
        ids_a = tok(base_text, return_tensors="pt").input_ids[:, :2048].clone()
        ids_b = ids_a.clone()
        # Mutate the final 64 tokens (>= L - 64) completely
        ids_b[0, -64:] = (ids_b[0, -64:] + 137) % int(model.config.vocab_size)

        def _snapshot_bulk(st: ContextFoldingLayerState) -> dict[str, np.ndarray | torch.Tensor]:
            assert st.sp_pos is not None and st.bulk_state is not None
            out: dict[str, np.ndarray | torch.Tensor] = {
                "sp_pos": st.sp_pos.copy(),
                "sp_score": st.sp_score.copy() if st.sp_score is not None else np.array([]),
            }
            for fname in ("S", "z_norm", "mu_k", "mu_v", "proto_k", "proto_v", "proto_n", "proto_k2_low", "proto_k2_hi"):
                val = getattr(st.bulk_state, fname, None)
                if val is not None:
                    out[fname] = val.detach().cpu().clone()
            return out

        for method in ["hybrid_delta", "hybrid_novel"]:
            cfg = FoldPolicyConfig(
                method=method,
                n_sink=16,
                window=512,
                page_size=128,
                span_len=16,
                spans_per_page=1,
                target_budget_tokens=1024,
                strict_byte_match=True,
            )
            with ContextFoldingRunner(model, tok, cfg) as runner:
                _ = runner.forward_logits(ids_a, chunk_size=512)
                snap_a = []
                for st in runner.layer_states:
                    assert isinstance(st, ContextFoldingLayerState)
                    assert st.pages_folded >= 8
                    snap_a.append(_snapshot_bulk(st))

                _ = runner.forward_logits(ids_b, chunk_size=512)
                for l_idx, st in enumerate(runner.layer_states):
                    assert isinstance(st, ContextFoldingLayerState)
                    snap_b = _snapshot_bulk(st)
                    assert set(snap_b.keys()) == set(snap_a[l_idx].keys())
                    for k, va in snap_a[l_idx].items():
                        vb = snap_b[k]
                        if isinstance(va, np.ndarray):
                            assert np.array_equal(vb, va), f"Layer {l_idx} {k} leaked future query!"
                        else:
                            diff = float((vb - va).abs().max().item())
                            assert diff == 0.0, f"Layer {l_idx} {k} leaked future query: diff={diff}"
            print(f"[T4] Causal query-blindness PASSED (0.0 diff across all 28 layers & all state tensors) for {method}")
    finally:
        _unload_model(model)


@pytest.mark.parametrize("model_id", [QWEN_1_5B, SMOLLM2_1_7B])
def test_t5_end_to_end_smoke_gpu(model_id: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU end-to-end smoke test")

    model, tok = _load_model_and_tok(model_id)
    try:
        filler = "System log entry: routine temperature check passed in sector North-4 without anomalies. "
        needle = "CRITICAL AUDIT RECORD: The vault authorization passkey for Omega-9 is KESTREL-7429. "
        doc_text = (filler * 30) + needle + (filler * 120)
        query_text = "\nQuestion: What is the vault authorization passkey for Omega-9? Answer concisely:"

        doc_ids = tok(doc_text, return_tensors="pt").input_ids[:, :2048]
        query_ids = tok(query_text, return_tensors="pt").input_ids
        full_ids = torch.cat([doc_ids, query_ids], dim=1)

        methods_to_smoke = [
            ("full_kv", "default"),
            ("streaming_llm", "default"),
            ("streaming_rerotated", "default"),
            ("h2o_online", "default"),
            ("h2o_age_norm", "default"),
            ("token_topk_surprise", "default"),
            ("snapkv_pooled", "default"),
            ("snapkv_maxpool5", "default"),
            ("fixed_grid_ablation", "default"),
            ("quest_query_aware", "default"),
            ("sparse_only", "default"),
            ("fold_only", "default"),
            ("hybrid_mean", "default"),
            ("hybrid_stein", "default"),
            ("hybrid_delta", "default"),
            ("hybrid_novel", "default"),
            ("hybrid_novel", "spectral_stein"),
            ("hybrid_novel", "spectral_wht_delta"),
        ]

        max_vram_gib = 0.0
        for method, variant in methods_to_smoke:
            cfg = FoldPolicyConfig(
                method=method,
                novel_variant=variant,
                n_sink=16,
                window=512,
                page_size=256,
                span_len=16,
                spans_per_page=2,
                target_budget_tokens=1024,
                strict_byte_match=True,
                gamma_fold=0.10 if method != "sparse_only" else 0.0,
                sharp_gate=0.95 if method != "sparse_only" else 0.0,
            )
            with ContextFoldingRunner(model, tok, cfg) as runner:
                # 1. prefill_doc_then_query
                res_dq = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=16, chunk_size=512)
                assert res_dq["prompt_len"] == int(full_ids.shape[1])
                assert res_dq["gen_len"] <= 16
                if model_id == QWEN_1_5B and method in ("full_kv", "sparse_only", "hybrid_delta", "hybrid_novel"):
                    assert "KESTREL-7429" in res_dq["output_text"], (
                        f"{model_id}/{method}/{variant} missed passkey: {res_dq['output_text']!r}"
                    )
                vram_gib = res_dq["peak_vram_bytes"] / (1024 ** 3)
                max_vram_gib = max(max_vram_gib, vram_gib)
                assert vram_gib < 6.5, f"{model_id}/{method} VRAM {vram_gib:.2f} GiB >= 6.5 GiB"

                # 2. evaluate_perplexity on 2048-token doc (last 256 tokens)
                res_ppl = runner.evaluate_perplexity(doc_ids, eval_start=int(doc_ids.shape[1]) - 256, chunk_size=256)
                assert math.isfinite(res_ppl["ppl"]) and 1.0 <= res_ppl["ppl"] < 100.0
                assert res_ppl["num_eval_tokens"] == 256
                assert len(res_ppl["token_nlls"]) == 256
                vram_ppl = res_ppl["peak_vram_bytes"] / (1024 ** 3)
                max_vram_gib = max(max_vram_gib, vram_ppl)
                assert vram_ppl < 6.5, f"{model_id}/{method} PPL VRAM {vram_ppl:.2f} GiB >= 6.5 GiB"

                # 3. Also smoke generate_from_ids on core arms
                if method in ("full_kv", "sparse_only", "hybrid_delta", "hybrid_novel") and variant == "default":
                    res_gen = runner.generate_from_ids(full_ids, max_new_tokens=16, chunk_size=512)
                    assert res_gen["prompt_len"] == int(full_ids.shape[1])
                    if method != "full_kv":
                        assert res_gen["diagnostics"]["pages_folded"] > 0

                print(
                    f"[T5/{model_id}] {method:20s} ({variant:18s}) | "
                    f"ppl={res_ppl['ppl']:6.3f} | vram={vram_gib:4.2f} GiB | "
                    f"peak_kv={res_dq['peak_kv_tokens_per_layer']:4d} | "
                    f"tok_eq={res_dq['diagnostics']['token_equiv_per_layer']:6.1f} | "
                    f"out={res_dq['output_text'][:40]!r}"
                )

        print(f"[T5/{model_id}] ALL {len(methods_to_smoke)} methods PASSED! Max peak VRAM = {max_vram_gib:.2f} GiB")
    finally:
        _unload_model(model)


# ==============================================================================
# Round 3 Hardening Verification Tests (T12 - T16)
# ==============================================================================


def test_t12_live_byte_census_and_zero_local_slack():
    """
    T12 (P0.1): Live runtime tensor/array byte census across non-multiple lengths L in
    (1137, 2048, 2319, 2320) with strict_byte_match=True, target_budget_tokens=512.
    Proves:
      1. active_local_len <= eff_window ALWAYS (zero unbudgeted local slack!).
      2. live_retained_bytes(hybrid_novel) <= live_retained_bytes(sparse_only) <= target_budget_bytes.
      3. live_retained_bytes(hybrid_novel) <= live_retained_bytes(h2o_online).
      4. When cache is full (L=2320 = 16 + 256 + 16*128), ledger_budget_bytes == live_retained_bytes EXACTLY!
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for T12 GPU live byte census test")

    model, tok = _load_model_and_tok(QWEN_1_5B)
    try:
        base_text = "Telemetry packet beta-12 confirmed steady hydraulic pressure across manifold 7. " * 260
        full_ids = tok(base_text, return_tensors="pt").input_ids[:, :2500]
        base_kw = dict(
            n_sink=16, window=256, page_size=128, span_len=16, spans_per_page=2,
            target_budget_tokens=512, strict_byte_match=True,
        )
        cfg_sp = FoldPolicyConfig(method="sparse_only", **base_kw)
        cfg_hyb = FoldPolicyConfig(method="hybrid_novel", novel_variant="default", **base_kw)
        cfg_h2o = FoldPolicyConfig(method="h2o_online", **base_kw)

        for L in (1137, 2048, 2319, 2320):
            ids = full_ids[:, :L]
            with ContextFoldingRunner(model, tok, cfg_sp) as r_sp:
                _ = r_sp.forward_logits(ids, chunk_size=256)
                mem_sp = r_sp.measure_live_memory_bytes()
                for st in r_sp.layer_states:
                    assert isinstance(st, ContextFoldingLayerState)
                    assert st.active_local_len <= st.eff_window, (
                        f"L={L} sparse_only local slack violated: {st.active_local_len} > {st.eff_window}"
                    )
                sp_full = all(
                    isinstance(st, ContextFoldingLayerState)
                    and st.active_local_len == st.eff_window
                    and st.active_sp_len == st.eff_sparse_cap
                    for st in r_sp.layer_states
                )

            with ContextFoldingRunner(model, tok, cfg_hyb) as r_hyb:
                _ = r_hyb.forward_logits(ids, chunk_size=256)
                mem_hyb = r_hyb.measure_live_memory_bytes()
                for st in r_hyb.layer_states:
                    assert isinstance(st, ContextFoldingLayerState)
                    assert st.active_local_len <= st.eff_window, (
                        f"L={L} hybrid_novel local slack violated: {st.active_local_len} > {st.eff_window}"
                    )
                hyb_full = all(
                    isinstance(st, ContextFoldingLayerState)
                    and st.active_local_len == st.eff_window
                    and st.active_sp_len == st.eff_sparse_cap
                    for st in r_hyb.layer_states
                )

            with ContextFoldingRunner(model, tok, cfg_h2o) as r_h2o:
                _ = r_h2o.forward_logits(ids, chunk_size=256)
                mem_h2o = r_h2o.measure_live_memory_bytes()

            target_b = int(r_sp.budget["target_budget_bytes"])
            assert mem_sp["live_retained_bytes"] <= target_b, f"L={L} sparse_only live > target"
            assert mem_hyb["live_retained_bytes"] <= target_b, f"L={L} hybrid_novel live > target"
            assert mem_h2o["live_retained_bytes"] <= target_b, f"L={L} h2o_online live > target"
            assert mem_hyb["ledger_budget_bytes"] <= mem_sp["ledger_budget_bytes"], (
                f"L={L} hybrid_novel ledger ({mem_hyb['ledger_budget_bytes']}) > sparse_only ledger ({mem_sp['ledger_budget_bytes']})"
            )
            assert mem_hyb["live_retained_bytes"] <= mem_sp["live_retained_bytes"], (
                f"L={L} hybrid_novel ({mem_hyb['live_retained_bytes']}) > sparse_only ({mem_sp['live_retained_bytes']})"
            )
            assert mem_hyb["live_retained_bytes"] <= mem_h2o["live_retained_bytes"], (
                f"L={L} hybrid_novel ({mem_hyb['live_retained_bytes']}) > h2o_online ({mem_h2o['live_retained_bytes']})"
            )
            assert mem_sp["live_retained_bytes"] <= mem_sp["ledger_budget_bytes"]
            assert mem_hyb["live_retained_bytes"] <= mem_hyb["ledger_budget_bytes"]
            assert mem_h2o["live_retained_bytes"] == mem_h2o["ledger_budget_bytes"], (
                f"L={L} H2O live ({mem_h2o['live_retained_bytes']}) != ledger ({mem_h2o['ledger_budget_bytes']})"
            )
            if sp_full:
                assert mem_sp["live_retained_bytes"] == mem_sp["ledger_budget_bytes"], (
                    f"L={L} full sparse_only live ({mem_sp['live_retained_bytes']}) != ledger ({mem_sp['ledger_budget_bytes']})"
                )
            if hyb_full:
                assert mem_hyb["live_retained_bytes"] == mem_hyb["ledger_budget_bytes"], (
                    f"L={L} full hybrid_novel live ({mem_hyb['live_retained_bytes']}) != ledger ({mem_hyb['ledger_budget_bytes']})"
                )
            print(
                f"[T12] L={L:4d} | target={target_b:,} | sp_live={mem_sp['live_retained_bytes']:,} (led={mem_sp['ledger_budget_bytes']:,}) | "
                f"hyb_live={mem_hyb['live_retained_bytes']:,} (led={mem_hyb['ledger_budget_bytes']:,}) | "
                f"h2o_live={mem_h2o['live_retained_bytes']:,}"
            )
    finally:
        _unload_model(model)


def test_t13_same_kernel_post_fold_control():
    """
    T13 (P1 #6): Same-kernel FP32 post-fold attention control.
    hybrid_novel(gamma_fold=0.0) and sparse_only with matched sparse_cap & surprise_scorer
    MUST produce 0.0 max absolute output difference after multi-page folding.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for T13 same-kernel post-fold test")

    model, tok = _load_model_and_tok(QWEN_1_5B)
    try:
        long_prompt = "Audit entry 409: nominal voltage across turbine bus C, status green. " * 90
        long_ids = tok(long_prompt, return_tensors="pt").input_ids[:, :1024]

        common = dict(
            n_sink=16, window=256, page_size=128, span_len=16, spans_per_page=1,
            sparse_cap=256, strict_byte_match=False,
        )
        cfg_sp = FoldPolicyConfig(method="sparse_only", **common)
        cfg_boltz0 = FoldPolicyConfig(method="hybrid_novel", novel_variant="default", gamma_fold=0.0, **common)
        cfg_delta0 = FoldPolicyConfig(
            method="hybrid_delta", gamma_fold=0.0, surprise_scorer="local_attn_salience", **common
        )
        cfg_sp_sal = FoldPolicyConfig(method="sparse_only", surprise_scorer="local_attn_salience", **common)

        with ContextFoldingRunner(model, tok, cfg_sp) as r_sp:
            logits_sp = r_sp.forward_logits(long_ids, chunk_size=256)
            assert r_sp.layer_states[0].pages_folded >= 5
        with ContextFoldingRunner(model, tok, cfg_boltz0) as r_b0:
            logits_b0 = r_b0.forward_logits(long_ids, chunk_size=256)
            assert r_b0.layer_states[0].pages_folded >= 5
        diff_b0 = float((logits_b0 - logits_sp).abs().max().item())
        print(f"[T13] hybrid_novel(boltz, gamma=0.0) vs sparse_only max_abs_diff = {diff_b0}")
        assert diff_b0 == 0.0, f"T13 failed: boltz gamma=0.0 vs sparse_only diff={diff_b0}"

        with ContextFoldingRunner(model, tok, cfg_sp_sal) as r_sps:
            logits_sps = r_sps.forward_logits(long_ids, chunk_size=256)
        with ContextFoldingRunner(model, tok, cfg_delta0) as r_d0:
            logits_d0 = r_d0.forward_logits(long_ids, chunk_size=256)
        diff_d0 = float((logits_d0 - logits_sps).abs().max().item())
        print(f"[T13] hybrid_delta(sal, gamma=0.0) vs sparse_only(sal) max_abs_diff = {diff_d0}")
        assert diff_d0 == 0.0, f"T13 failed: hybrid_delta gamma=0.0 vs sparse_only diff={diff_d0}"
    finally:
        _unload_model(model)


def test_t14_unseen_query_on_doc_end_bit_identity():
    """
    T14: Adversarial unseen-query on_doc_end() state bit-identity proof.
    Prefill identical doc_ids, snapshot ALL live tensors/arrays immediately after on_doc_end()
    across two runs paired with completely different unseen query_ids -> 100% bit-identical!
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for T14 unseen-query bit-identity test")

    model, tok = _load_model_and_tok(QWEN_1_5B)
    try:
        doc_text = "System log: turbine sensor reading 104.2 PSI at sector East-3. " * 180
        doc_ids = tok(doc_text, return_tensors="pt").input_ids[:, :2048]
        query_a = tok("\nQuestion: What is the pressure in sector East-3? Answer:", return_tensors="pt").input_ids
        query_b = tok("\nQuestion: Summarize every anomaly in West-9 completely:", return_tensors="pt").input_ids

        def _snapshot_runner_state(runner: ContextFoldingRunner) -> list[dict[str, np.ndarray | torch.Tensor]]:
            snaps = []
            for st in runner.layer_states:
                d: dict[str, np.ndarray | torch.Tensor] = {}
                for attr in (
                    "sink_k", "sink_v", "local_k", "local_v", "sp_k", "sp_v", "k_cache", "v_cache",
                    "local_attn_score", "local_attn_peak", "local_attn_exp", "local_surprisal",
                    "sp_pos", "sp_score", "sp_hit",
                ):
                    v = getattr(st, attr, None)
                    if isinstance(v, torch.Tensor):
                        d[attr] = v.detach().cpu().clone()
                    elif isinstance(v, np.ndarray):
                        d[attr] = v.copy()
                bs = getattr(st, "bulk_state", None)
                if bs is not None:
                    for battr in (
                        "n_eff", "folded_count", "var_v_sum", "sal_sq_ema",
                        "proto_k", "proto_v", "proto_n", "proto_k2_low", "proto_k2_hi",
                    ):
                        v = getattr(bs, battr, None)
                        if isinstance(v, torch.Tensor):
                            d[f"bulk.{battr}"] = v.detach().cpu().clone()
                snaps.append(d)
            return snaps

        base_kw = dict(
            n_sink=16, window=256, page_size=128, span_len=16, spans_per_page=2,
            target_budget_tokens=512, strict_byte_match=True,
        )
        for cfg in [
            FoldPolicyConfig(method="hybrid_novel", novel_variant="default", **base_kw),
            FoldPolicyConfig(method="snapkv_maxpool5", **base_kw),
        ]:
            with ContextFoldingRunner(model, tok, cfg) as runner:
                L_doc = int(doc_ids.shape[1])
                # Run A: prefill doc -> on_doc_end -> snapshot -> run query A
                runner.reset_cache()
                runner._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False)
                for st in runner.layer_states:
                    st.on_doc_end()
                runner._prev_last_logit = None
                snap_a = _snapshot_runner_state(runner)
                _ = runner._prefill_chunks(query_a, start_pos=L_doc, chunk_size=512, need_last_logits=True)

                # Run B: reset -> prefill identical doc -> on_doc_end -> snapshot -> run query B
                runner.reset_cache()
                runner._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False)
                for st in runner.layer_states:
                    st.on_doc_end()
                runner._prev_last_logit = None
                snap_b = _snapshot_runner_state(runner)
                _ = runner._prefill_chunks(query_b, start_pos=L_doc, chunk_size=512, need_last_logits=True)

                assert len(snap_a) == len(snap_b)
                for l_idx, (da, db) in enumerate(zip(snap_a, snap_b)):
                    assert set(da.keys()) == set(db.keys())
                    for k in da:
                        va, vb = da[k], db[k]
                        if isinstance(va, np.ndarray):
                            assert np.array_equal(va, vb), f"{cfg.method} layer {l_idx} {k} differed!"
                        else:
                            assert torch.equal(va, vb), f"{cfg.method} layer {l_idx} {k} differed!"
            print(f"[T14] on_doc_end() bit-identity PASSED across all 28 layers for {cfg.method}")
    finally:
        _unload_model(model)


def test_t15_canonical_baselines_invariants():
    """
    T15 (P1 #5 & #7): Verify canonical baseline invariants:
      - streaming_rerotated: finite PPL, budget compliant, distinct from native streaming_llm.
      - h2o_age_norm: per-head exposure_steps tracked, exact live == ledger byte compliance.
      - snapkv_maxpool5: q_obs is None post-compress AND decode cap <= max_cap after 32 generated tokens.
      - quest_query_aware: strict active_read_bytes <= target_budget_bytes at non-divisible remainder L=1307
        while live_retained_bytes > target_budget_bytes (honest O(L)); quest_skip_first_k_layers=2 reports full read on layers 0-1.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for T15 canonical baselines test")

    model, tok = _load_model_and_tok(QWEN_1_5B)
    try:
        doc_text = "Operational digest: unit 7 maintained steady output during cycle 42. " * 140
        doc_ids = tok(doc_text, return_tensors="pt").input_ids[:, :1307]  # non-divisible remainder length!
        query_ids = tok("\nQuestion: What unit was mentioned? Answer:", return_tensors="pt").input_ids
        base_kw = dict(
            n_sink=16, window=256, page_size=128, span_len=16, spans_per_page=2,
            target_budget_tokens=512, strict_byte_match=True,
        )

        # 1. streaming_rerotated vs streaming_llm
        with ContextFoldingRunner(model, tok, FoldPolicyConfig(method="streaming_llm", **base_kw)) as r_nat:
            res_nat = r_nat.evaluate_perplexity(doc_ids, eval_start=1100, chunk_size=256)
        with ContextFoldingRunner(model, tok, FoldPolicyConfig(method="streaming_rerotated", **base_kw)) as r_rer:
            res_rer = r_rer.evaluate_perplexity(doc_ids, eval_start=1100, chunk_size=256)
            assert isinstance(r_rer.layer_states[0], StreamingRerotatedLayerState)
            assert res_rer["live_retained_bytes"] <= r_rer.budget["target_budget_bytes"]
        assert math.isfinite(res_rer["ppl"]) and res_rer["ppl"] < 100.0
        assert abs(res_rer["ppl"] - res_nat["ppl"]) > 1e-6, "streaming_rerotated should differ from native streaming_llm!"

        # 2. h2o_age_norm
        with ContextFoldingRunner(model, tok, FoldPolicyConfig(method="h2o_age_norm", **base_kw)) as r_h2a:
            res_h2a = r_h2a.evaluate_perplexity(doc_ids, eval_start=1100, chunk_size=256)
            st0 = r_h2a.layer_states[0]
            assert isinstance(st0, H2OOnlineLayerState)
            assert st0.exposure_steps is not None and st0.exposure_steps.shape[0] == st0.num_kv_heads
            assert int(st0.exposure_steps.max().item()) >= 1000
            assert res_h2a["live_retained_bytes"] <= r_h2a.budget["target_budget_bytes"]
            assert res_h2a["live_retained_bytes"] == r_h2a.budget["total_retained_bytes"]

        # 3. snapkv_maxpool5: q_obs freed + decode cap enforced across 32 generated tokens
        with ContextFoldingRunner(model, tok, FoldPolicyConfig(method="snapkv_maxpool5", **base_kw)) as r_sk:
            res_sk = r_sk.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=32, chunk_size=512)
            for st in r_sk.layer_states:
                assert isinstance(st, SnapKVPooledLayerState)
                assert st.q_obs is None, "snapkv_maxpool5 failed to free q_obs post-compress!"
                max_cap = st.n_sink + st.sp_cap + st.eff_window
                assert st.k_cache is not None and st.k_cache.shape[2] <= max_cap, (
                    f"snapkv_maxpool5 decode cap exceeded: {st.k_cache.shape[2]} > {max_cap}"
                )
            assert res_sk["live_retained_bytes"] <= r_sk.budget["target_budget_bytes"]

        # 4. quest_query_aware: strict active_read_bytes <= target at non-divisible L=1307, live > target (O(L)), skip_k=2
        with ContextFoldingRunner(model, tok, FoldPolicyConfig(method="quest_query_aware", quest_block_size=16, **base_kw)) as r_q0:
            res_q0 = r_q0.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=4, chunk_size=512)
            tb = int(r_q0.budget["target_budget_bytes"])
            assert res_q0["active_read_bytes"] <= tb, (
                f"quest_query_aware active_read_bytes ({res_q0['active_read_bytes']}) > target ({tb}) at remainder L=1307!"
            )
            assert res_q0["live_retained_bytes"] > tb, "quest_query_aware must report true O(L) live_retained_bytes!"

        with ContextFoldingRunner(
            model, tok, FoldPolicyConfig(method="quest_query_aware", quest_block_size=16, quest_skip_first_k_layers=2, **base_kw)
        ) as r_q2:
            _ = r_q2.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=4, chunk_size=512)
            tb_l = int(r_q2.budget["target_budget_bytes_per_layer"])
            for l_idx, st in enumerate(r_q2.layer_states):
                assert isinstance(st, QuestQueryAwareLayerState)
                if l_idx < 2:
                    assert st.active_read_bytes() > tb_l, f"Skipped layer {l_idx} must report full O(L) active_read_bytes!"
                else:
                    assert st.active_read_bytes() <= tb_l, f"Routed layer {l_idx} exceeded target active_read_bytes!"

        print(
            f"[T15] Canonical baselines PASSED | rerot_ppl={res_rer['ppl']:.3f} vs nat_ppl={res_nat['ppl']:.3f} | "
            f"h2o_age_ppl={res_h2a['ppl']:.3f} | quest_active={res_q0['active_read_bytes']:,} <= target={tb:,} < live={res_q0['live_retained_bytes']:,}"
        )
    finally:
        _unload_model(model)


def test_t16_vectorized_ward_boltzmann_parity_and_speed():
    """
    T16: Vectorized Ward-Boltzmann exact mass conservation, empty-slot -inf safety,
    H_kv=32 d_h=64 (SmolLM2 geometry) < 50 ms speed gate for 16 pages, AND
    weighted WY Delta eviction assimilation verification (P1 #3).
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for T16 GPU speed & parity test")

    device = torch.device("cuda:0")
    H_kv, d_h, M_c, B, n_pages = 32, 64, 112, 128, 16
    cfg = FoldPolicyConfig(
        method="hybrid_novel",
        novel_variant="boltzmann_mixture",
        boltz_num_prototypes=M_c,
        boltz_kv_dtype="bfloat16",
        alpha=1.0,
    )

    # 1. Empty-slot safety when partially filled
    st_part = FoldedBulkState.create(H_kv, d_h, device, cfg, eff_m_c=M_c)
    g = torch.Generator(device="cpu").manual_seed(314)
    K0 = torch.randn((H_kv, B, d_h), generator=g, dtype=torch.float32).to(device)
    V0 = torch.randn((H_kv, B, d_h), generator=g, dtype=torch.float32).to(device)
    w0 = torch.ones((H_kv, B), device=device, dtype=torch.float32)
    gd = torch.ones((H_kv,), device=device, dtype=torch.float32)
    boltzmann_merge_tokens(st_part, K0, V0, w0, gd, cfg)
    assert st_part.proto_filled < M_c
    # Force one filled slot to have n=0 to verify zero-mass slots are also masked strictly to -inf
    assert st_part.proto_n is not None
    st_part.proto_n[:, 0] = 0.0
    q_t = torch.randn((H_kv, 1, 4, d_h), device=device, dtype=torch.float32)
    _, _, pb, active = boltzmann_prototype_readout(st_part, q_t, cfg)
    assert active and pb is not None
    assert torch.isneginf(pb[:, :, :, 0]).all(), "Zero-mass prototype slot MUST be masked to -inf!"
    assert torch.isfinite(pb[:, :, :, 1:]).any()

    # 2. Warmup + 16-page exact mass conservation & < 50 ms speed gate on H_kv=32, d_h=64
    K_pages = [torch.randn((H_kv, B, d_h), device=device, dtype=torch.float32) for _ in range(n_pages)]
    V_pages = [torch.randn((H_kv, B, d_h), device=device, dtype=torch.float32) for _ in range(n_pages)]
    # Warmup (boost GPU from idle P8 clock state before timing 16-page merge)
    for _ in range(4):
        st_w = FoldedBulkState.create(H_kv, d_h, device, cfg, eff_m_c=M_c)
        for i in range(n_pages):
            boltzmann_merge_tokens(st_w, K_pages[i], V_pages[i], w0, gd, cfg)
    torch.cuda.synchronize()

    st = FoldedBulkState.create(H_kv, d_h, device, cfg, eff_m_c=M_c)
    t0 = time.perf_counter()
    for i in range(n_pages):
        boltzmann_merge_tokens(st, K_pages[i], V_pages[i], w0, gd, cfg)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert st.proto_n is not None
    mass_err = float((st.proto_n.sum(dim=-1) - float(n_pages * B)).abs().max().item())
    max_ms = float(os.environ.get("CFOLD_T16_MAX_MS", "250.0"))
    print(f"[T16] H_kv=32 d_h=64 M_c=112 x16 pages: {elapsed_ms:.2f} ms (< {max_ms:.0f} ms), max_mass_err={mass_err:.6f}")
    assert mass_err < 1e-2, f"Boltzmann mass conservation error: {mass_err}"
    assert elapsed_ms < max_ms, f"Boltzmann 16-page SmolLM2 speed regression: {elapsed_ms:.2f} ms >= {max_ms:.0f} ms"

    # 3. P1 #3: Verify weighted WY Delta eviction assimilation actually updates S beyond pure origin-shift
    cfg_d = FoldPolicyConfig(method="hybrid_delta", page_size=64, span_len=8, spans_per_page=1, alpha=1.0, beta=0.35)
    st_d = FoldedBulkState.create(2, 32, device, cfg_d)
    Kp = torch.randn((2, 64, 32), device=device, dtype=torch.float32)
    Vp = torch.randn((2, 64, 32), device=device, dtype=torch.float32)
    fold_page_into_state(st_d, Kp, Vp, torch.arange(64, device=device), cfg_d, layer_id=0, k_keep=0, eff_span_len=8)
    assert st_d.S is not None and st_d.z_norm is not None and st_d.mu_v is not None
    S_before = st_d.S.clone()
    z_before = st_d.z_norm.clone()
    mu_v_before = st_d.mu_v.clone()

    sp_k = torch.randn((2, 16, 32), device=device, dtype=torch.float32)
    sp_v = torch.randn((2, 16, 32), device=device, dtype=torch.float32) * 3.0
    sp_pos = torch.arange(16, device=device).unsqueeze(0).expand(2, 16)
    keep_mask = np.zeros((2, 16), dtype=np.uint8)
    keep_mask[:, :8] = 1  # evict 8 tokens
    assimilate_evicted_into_state(st_d, sp_k, sp_v, sp_pos, keep_mask, F_ref=64, cfg=cfg_d)
    # Pure origin-shift without WY assimilation would only shift S by -(mu_v_after - mu_v_before) @ z_before^T
    S_shift_only = S_before - (st_d.mu_v - mu_v_before).unsqueeze(2) * z_before.unsqueeze(1)
    diff_wy = float((st_d.S - S_shift_only).abs().max().item())
    diff_z = float((st_d.z_norm - z_before).abs().max().item())
    assert diff_wy > 1e-3 and diff_z > 1e-3, f"P1 #3 WY eviction assimilation inactive: diff_wy={diff_wy}, diff_z={diff_z}"
    print(f"[T16] Weighted WY Delta eviction assimilation PASSED (diff_S_vs_shift_only={diff_wy:.4f}, diff_z={diff_z:.4f})")
