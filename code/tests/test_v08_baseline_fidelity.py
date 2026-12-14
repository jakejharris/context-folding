"""Source-vs-port numerical & algorithmic fidelity tests for Attention Matching, TurboQuant, and KeyDiff."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.attention_matching import (
    AttentionMatchingArena,
    fit_attention_matching_head,
    reference_query_schedule,
    solve_bounded_ls_gram,
)
from src.baselines import AttentionMatchingLayerState, KeyDiffLayerState, TurboQuantLayerState, _keydiff_keep_indices
from src.config import STRICT_PHYSICAL_BYTE_METHODS, FoldPolicyConfig
from src.hf_patch import ContextFoldingRunner
from src.turboquant import (
    decode_keys,
    decode_values,
    encode_keys,
    encode_values,
    make_turboquant_tables,
    pack_codes,
    turboquant_key_logits,
    unpack_codes,
)


def _make_tiny_qwen(num_layers: int = 3, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 64) -> Qwen2ForCausalLM:
    torch.manual_seed(20261214)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=num_q_heads * head_dim,
        intermediate_size=num_q_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=2048,
    )
    return Qwen2ForCausalLM(cfg).eval()


# ==============================================================================
# 1. Attention Matching (`repeat_box_v3`, arXiv:2602.16284v2) Source-vs-Port Parity
# ==============================================================================
def test_am_streaming_port_matches_naive_full_matrix_reference_and_box_bounds() -> None:
    """Verify streaming/tiled `fit_attention_matching_head` matches direct full-matrix reference & exact [-3, 3] box."""
    torch.manual_seed(8101)
    T_doc, C, D, G = 48, 12, 32, 2
    scaling = 1.0 / math.sqrt(D)
    K_doc = torch.randn((T_doc, D), dtype=torch.float32)
    V_doc = torch.randn((T_doc, D), dtype=torch.float32)
    Q_all = torch.randn((G, T_doc, D), dtype=torch.float32)

    sched = reference_query_schedule(T_doc, G, C)
    Q_ref_list = [Q_all[g, pos_list, :] for g, pos_list in sched]
    Q_ref = torch.cat(Q_ref_list, dim=0)  # [r, D]
    r = int(Q_ref.shape[0])
    assert r == min(T_doc * G, 2 * C)

    # --- Naive full-matrix source reference ---
    logits_ref = (Q_ref @ K_doc.T).to(torch.float64) * scaling  # [r, T_doc]
    row_max_ref = logits_ref.max(dim=-1).values                 # [r]
    logZ_ref = torch.logsumexp(logits_ref, dim=-1)              # [r]
    probs_ref = torch.exp(logits_ref - logZ_ref.unsqueeze(-1))  # [r, T_doc]
    Y_ref = probs_ref @ V_doc.to(torch.float64)                 # [r, D]

    # RMS top-C key selection (sum_i p_ij^2), sorted chronologically
    rms_scores = (probs_ref ** 2).sum(dim=0)
    top_idx = torch.topk(rms_scores, k=C, largest=True).indices.sort().values
    K_sel_ref = K_doc[top_idx]

    # Per-row logit-shifted bounded mass LS: A_ij = exp(l_{i,S_j} - row_max_i), b_i = exp(logZ_i - row_max_i)
    L_sel = (Q_ref.to(torch.float64) @ K_sel_ref.to(torch.float64).T) * scaling
    A_ref = torch.exp(L_sel - row_max_ref.unsqueeze(-1))
    b_ref = torch.exp(logZ_ref - row_max_ref)
    G_mat = A_ref.T @ A_ref
    g_vec = A_ref.T @ b_ref
    w_min, w_max = math.exp(-3.0), math.exp(3.0)
    w_ref, _ = solve_bounded_ls_gram(G_mat, g_vec, w_min=w_min, w_max=w_max, pg_iters=2)
    beta_ref = torch.log(w_ref).to(torch.float32)

    # Value LS: min ||X V_c - Y||_F where X = softmax(L_sel + beta_ref)
    X_ref = torch.softmax(L_sel + beta_ref.to(torch.float64).unsqueeze(0), dim=-1)
    V_ref = torch.linalg.lstsq(X_ref, Y_ref, rcond=1e-12).solution.to(torch.float32)

    # --- Streaming tiled port under test ---
    arena = AttentionMatchingArena(capacity=C, max_ref_queries=r, head_dim=D, kv_dtype=torch.float32, device="cpu", include_row_max=True)
    out_k = torch.empty((C, D), dtype=torch.float32)
    out_v = torch.empty((C, D), dtype=torch.float32)
    out_beta = torch.empty((C,), dtype=torch.float32)

    _, _, _, info = fit_attention_matching_head(
        capacity=C,
        scaling=scaling,
        arena=arena,
        tile_size=13,  # deliberately non-dividing tile size!
        nnls_eps=1e-12,
        mass_shift="per_row",
        beta_min=-3.0,
        beta_max=3.0,
        pg_iters=2,
        sample_q_fn=lambda g_loc, pos_l: Q_all[g_loc, pos_l, :],
        kv_tile_fn=lambda j0, j1: (K_doc[j0:j1], V_doc[j0:j1]),
        ref_len=T_doc,
        doc_len=T_doc,
        gqa_group=G,
        out_k=out_k,
        out_v=out_v,
        out_beta=out_beta,
    )

    assert torch.allclose(out_k, K_sel_ref, atol=1e-5)
    assert torch.allclose(out_beta, beta_ref, atol=1e-4)
    assert torch.allclose(out_v, V_ref, atol=1e-3)
    # Exact box bounds [-3, 3] strictly respected!
    assert float(out_beta.min().item()) >= -3.0 - 1e-6
    assert float(out_beta.max().item()) <= 3.0 + 1e-6
    assert info["mass_fit_status"] in ("converged_kkt", "finite_pg_budget")


def test_am_row_shift_reduces_log_mass_error_under_heterogeneous_logit_scales() -> None:
    """Verify per-row logit shift prevents large-logit rows from drowning small-logit rows vs global shift."""
    torch.manual_seed(8102)
    T_doc, C, D, G = 40, 10, 32, 2
    scaling = 1.0 / math.sqrt(D)
    K_doc = torch.randn((T_doc, D), dtype=torch.float32)
    V_doc = torch.randn((T_doc, D), dtype=torch.float32)
    # Head 0 queries have 8x larger magnitude than Head 1 queries (wide row logit spread!)
    Q_all = torch.randn((G, T_doc, D), dtype=torch.float32)
    Q_all[0] *= 8.0
    Q_all[1] *= 0.5

    sched = reference_query_schedule(T_doc, G, C)
    Q_ref = torch.cat([Q_all[g, pos_l, :] for g, pos_l in sched], dim=0)
    r = int(Q_ref.shape[0])
    true_logZ = torch.logsumexp((Q_ref @ K_doc.T).to(torch.float64) * scaling, dim=-1)

    def _fit_and_log_mass_mae(shift_mode: str) -> float:
        arena = AttentionMatchingArena(
            capacity=C, max_ref_queries=r, head_dim=D, kv_dtype=torch.float32, device="cpu", include_row_max=(shift_mode == "per_row")
        )
        ok = torch.empty((C, D), dtype=torch.float32)
        ov = torch.empty((C, D), dtype=torch.float32)
        ob = torch.empty((C,), dtype=torch.float32)
        fit_attention_matching_head(
            capacity=C,
            scaling=scaling,
            arena=arena,
            tile_size=16,
            mass_shift=shift_mode,
            beta_min=-3.0,
            beta_max=3.0,
            pg_iters=2,
            sample_q_fn=lambda g_loc, pos_l: Q_all[g_loc, pos_l, :],
            kv_tile_fn=lambda j0, j1: (K_doc[j0:j1], V_doc[j0:j1]),
            ref_len=T_doc,
            doc_len=T_doc,
            gqa_group=G,
            out_k=ok,
            out_v=ov,
            out_beta=ob,
        )
        assert float(ob.min().item()) >= -3.0 - 1e-6 and float(ob.max().item()) <= 3.0 + 1e-6
        pred_logZ = torch.logsumexp((Q_ref.to(torch.float64) @ ok.to(torch.float64).T) * scaling + ob.to(torch.float64).unsqueeze(0), dim=-1)
        return float((pred_logZ - true_logZ).abs().mean().item())

    mae_row = _fit_and_log_mass_mae("per_row")
    mae_global = _fit_and_log_mass_mae("global")
    assert mae_row < mae_global, f"Expected row_max shift MAE ({mae_row:.4f}) < global_max shift MAE ({mae_global:.4f})"


# ==============================================================================
# 2. TurboQuant (Algorithms 1-2, arXiv:2504.19874v1 + L0 BF16) Fidelity
# ==============================================================================
def test_turboquant_orthogonality_packing_qjl_unbiasedness_and_mse_bounds() -> None:
    D = 64
    tbl2 = make_turboquant_tables(head_dim=D, mse_bits=2, seed=20261210, device="cpu")
    tbl3 = make_turboquant_tables(head_dim=D, mse_bits=3, seed=20261210, device="cpu")

    # 1. Exact Haar orthogonality R^T R == I and symmetric Lloyd-Max centroids
    eye = torch.eye(D, dtype=torch.float32)
    assert torch.allclose(tbl2.R.T @ tbl2.R, eye, atol=1e-5)
    assert torch.allclose(tbl2.centroids, -tbl2.centroids.flip(0), atol=1e-6)
    assert torch.allclose(tbl3.centroids, -tbl3.centroids.flip(0), atol=1e-6)

    # 2. Exact whole-byte packing/unpacking roundtrip across odd & even dimensions for b in {1, 2, 3}
    torch.manual_seed(8201)
    for bits in (1, 2, 3):
        for dim in (7, 15, 64, 128):
            codes = torch.randint(0, 1 << bits, (3, 5, dim), dtype=torch.int64)
            packed = pack_codes(codes, bits)
            assert int(packed.shape[-1]) == (dim * bits + 7) // 8
            unpacked = unpack_codes(packed, bits, dim)
            assert torch.equal(unpacked, codes)

    # 3. Exact algebraic identity: turboquant_key_logits == <q, decode_keys(...)> + zero-vector safety
    torch.manual_seed(8202)
    q = torch.randn((2, 2, 8, D), dtype=torch.float32)
    k = torch.randn((2, 32, D), dtype=torch.float32)
    k[:, 0, :] = 0.0  # explicit zero vector
    kc, kz, kn, kg = encode_keys(k, tbl2)
    assert float(kn[:, 0].abs().max().item()) == 0.0
    assert float(kg[:, 0].abs().max().item()) == 0.0
    k_hat = decode_keys(kc, kz, kn, kg, tbl2)
    assert float(k_hat[:, 0, :].abs().max().item()) == 0.0

    fast_dots = turboquant_key_logits(q, kc, kz, kn, kg, tbl2)
    direct_dots = torch.matmul(q, k_hat.unsqueeze(1).transpose(-2, -1))
    assert torch.allclose(fast_dots, direct_dots, atol=1e-4)

    # 4. QJL inner-product unbiasedness: MSE-only Lloyd-Max shrinks <q, k> systematically (negative bias on <k, k>),
    # while QJL residual correction removes the shrinkage bias!
    torch.manual_seed(8203)
    N_mc = 400
    k_mc = torch.randn((N_mc, D), dtype=torch.float32)
    k_mc = k_mc / torch.linalg.vector_norm(k_mc, dim=-1, keepdim=True)
    # Query aligned with key exposes systematic shrinkage bias of MSE-only scalar quantization!
    true_ip = (k_mc * k_mc).sum(dim=-1)  # == 1.0
    mse_only_errs = []
    qjl_errs = []
    for seed_i in range(5):
        tbl_i = make_turboquant_tables(head_dim=D, mse_bits=2, seed=100 + seed_i, device="cpu")
        kc_i, kz_i, kn_i, kg_i = encode_keys(k_mc, tbl_i)
        k_idx = unpack_codes(kc_i, 2, D)
        k0 = torch.matmul(tbl_i.centroids[k_idx], tbl_i.R) * kn_i.unsqueeze(-1)
        k_qjl = decode_keys(kc_i, kz_i, kn_i, kg_i, tbl_i)
        mse_only_errs.append(((k_mc * k0).sum(dim=-1) - true_ip).mean().item())
        qjl_errs.append(((k_mc * k_qjl).sum(dim=-1) - true_ip).mean().item())
    mean_bias_mse_only = abs(float(np.mean(mse_only_errs)))
    mean_bias_qjl = abs(float(np.mean(qjl_errs)))
    assert mean_bias_mse_only > 0.05, f"Expected noticeable MSE-only shrinkage bias, got {mean_bias_mse_only}"
    assert mean_bias_qjl < mean_bias_mse_only * 0.25, (
        f"Expected QJL unbiased correction to slash bias: qjl={mean_bias_qjl:.4f} vs mse_only={mean_bias_mse_only:.4f}"
    )

    # 5. Value quantization MSE decreases strictly with bits and stays within rate-distortion bounds
    v = torch.randn((256, D), dtype=torch.float32)
    v = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    vc2, vn2 = encode_values(v, tbl2)
    vc3, vn3 = encode_values(v, tbl3)
    mse2 = float(((decode_values(vc2, vn2, tbl2) - v) ** 2).sum(dim=-1).mean().item())
    mse3 = float(((decode_values(vc3, vn3, tbl3) - v) ** 2).sum(dim=-1).mean().item())
    assert mse3 < mse2 < 0.15, f"Expected mse3 ({mse3:.4f}) < mse2 ({mse2:.4f}) < 0.15"


# ==============================================================================
# 3. KeyDiff (arXiv:2504.15364v4 §3.2) Cosine Anchor Eviction Fidelity
# ==============================================================================
def test_keydiff_cosine_anchor_selection_matches_source_definition() -> None:
    """Verify `_keydiff_keep_indices` keeps exact lowest cosine similarity to current-cache mean anchor."""
    torch.manual_seed(8301)
    H_kv, N, D, cap = 2, 24, 32, 10
    K = torch.randn((H_kv, N, D), dtype=torch.float32)
    # Inject a zero vector (cosine == 0.0) and duplicate vectors (high cosine to mean)
    K[:, 0, :] = 0.0
    K[:, 1:6, :] = 5.0

    got_idx = _keydiff_keep_indices(K, capacity=cap)
    assert got_idx.shape == (H_kv, cap)

    for h in range(H_kv):
        kh = K[h].numpy()
        anchor = kh.mean(axis=0)
        a_norm = float(np.linalg.norm(anchor))
        cos_vals = []
        for i in range(N):
            kn = float(np.linalg.norm(kh[i]))
            cos_vals.append(0.0 if (kn == 0.0 or a_norm == 0.0) else float(np.dot(kh[i], anchor) / (kn * a_norm)))
        # Lowest cosine similarity kept; earliest index breaks ties; output sorted chronologically
        ranked = sorted(range(N), key=lambda idx: (cos_vals[idx], idx))[:cap]
        expected = sorted(ranked)
        assert got_idx[h].tolist() == expected


# ==============================================================================
# 4. End-to-End Strict Physical Byte-Ledger Compliance Across All 3 Baselines
# ==============================================================================
@pytest.mark.parametrize(
    "method,extra_kw",
    [
        ("attention_matching", {"am_profile": "repeat_box_v3", "am_live_tail_window": 32, "am_max_doc_tokens": 256}),
        ("turboquant_l0_bf16_fifo", {"turboquant_mse_bits": 2, "turboquant_overflow": "fifo"}),
        ("keydiff", {}),
    ],
)
def test_all_three_contemporary_baselines_pass_strict_byte_ledger_e2e(method: str, extra_kw: dict) -> None:
    assert method in STRICT_PHYSICAL_BYTE_METHODS
    model = _make_tiny_qwen(num_layers=3, num_q_heads=4, num_kv_heads=2, head_dim=64)
    cfg = FoldPolicyConfig(
        method=method,
        target_budget_tokens=128,
        strict_byte_match=True,
        **extra_kw,
    )
    torch.manual_seed(8401)
    doc_ids = torch.randint(12, 240, (1, 192), dtype=torch.long)
    query_ids = torch.randint(12, 240, (1, 16), dtype=torch.long)

    with ContextFoldingRunner(model, None, cfg) as runner:
        out = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=8, chunk_size=64)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["live_retained_bytes"] == diag["live_unique_storage_bytes"]
        assert diag["live_unique_storage_bytes"] <= diag["ledger_budget_bytes"] <= runner.budget["target_budget_bytes"]

        if method == "turboquant_l0_bf16_fifo":
            st0 = runner.layer_states[0]
            st1 = runner.layer_states[1]
            assert isinstance(st0, TurboQuantLayerState) and st0.is_l0_bf16 is True
            assert isinstance(st1, TurboQuantLayerState) and st1.is_l0_bf16 is False
            assert st1._tables is runner._turboquant_tables
        elif method == "attention_matching":
            for st in runner.layer_states:
                assert isinstance(st, AttentionMatchingLayerState)
                assert st.doc_beta is not None
                assert float(st.doc_beta.min().item()) >= -3.0 - 1e-6
                assert float(st.doc_beta.max().item()) <= 3.0 + 1e-6
        elif method == "keydiff":
            for st in runner.layer_states:
                assert isinstance(st, KeyDiffLayerState)
                assert st.evicted_tokens > 0
