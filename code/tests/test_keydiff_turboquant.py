"""Comprehensive CPU unit, invariant, and mutation tests for KeyDiff & TurboQuant comparators.

Covers every Round 1 requirement in `lane3-r1-design.md`:
  - Registration in `ORACLE_AND_BASELINE_METHODS` and `DEFAULT_BASELINE_METHODS`, concrete
    factory classes (`KeyDiffLayerState`, `TurboQuantLayerState`), and bypass of replay /
    model consensus / local salience.
  - Exact integer budget fixtures for KeyDiff (`604` slots / `628,168` B/layer) and TurboQuant
    (`3397`/`2520` at 4K/15%; `5678`/`4213` at 4K/25%), plus rejection of sub-1-slot budgets.
  - KeyDiff: distinctive key amid duplicates, independent per-head selection, invariance to
    Q/V changes, matching V & position gather in chronological order, zero-norm cosine == 0,
    tie-breaking by earliest original position, raw-mean vs unit-normalized-mean norm test,
    first chunk, overflowing chunk, single-token decode, reset, and future-token causality.
  - TurboQuant: 1/2/3-bit pack/unpack round-trip across odd D (`D=13`), cross-byte codes,
    sign tails; `R^T R == I`; exact Lloyd-Max fixed-point verification; zero-vector path;
    QJL dot product vs independently reconstructed keys (`decode_keys`); Rule-12 mutation
    flipping one residual sign bit with known nonzero contribution and requiring failure;
    pure-capacity fail-closed without state mutation; labeled FIFO overflow preserving exact
    per-row history when a multi-token block crosses capacity.
  - Tiny CPU `Qwen2ForCausalLM` + `ContextFoldingRunner` integration: identical document state
    at `on_doc_end()` under two different questions, occupied & saturated byte audit, shared
    TurboQuant tables counted ONCE across all layers, reset/reuse, and Rule-12 failure controls
    injecting an oversized backing view AND injecting ONE unledgered byte.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import special as scipy_special
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.runner import resolve_live_memory_accounting
from benchmarks.stats import DEFAULT_BASELINE_METHODS
from src.baselines import (
    KeyDiffLayerState,
    TurboQuantLayerState,
    _keydiff_keep_indices,
    create_layer_state,
)
from src.config import (
    ORACLE_AND_BASELINE_METHODS,
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner
from src.turboquant import (
    TurboQuantCapacityError,
    compute_sphere_lloyd_max_centroids,
    decode_keys,
    decode_values,
    encode_keys,
    encode_values,
    make_turboquant_tables,
    pack_codes,
    turboquant_key_logits,
    turboquant_slot_bytes,
    turboquant_table_bytes,
    unpack_codes,
)


def _dummy_sdpa(attn_module, q, k, v, mask, dropout=0.0, scaling=None, is_causal=False):
    _, H_q, Q, d_h = q.shape
    _, H_kv, C, _ = k.shape
    G = H_q // H_kv
    k_rep = k.repeat_interleave(G, dim=1).to(torch.float32)
    v_rep = v.repeat_interleave(G, dim=1).to(torch.float32)
    sc = scaling if scaling is not None else 1.0 / math.sqrt(d_h)
    logits = torch.matmul(q.to(torch.float32), k_rep.transpose(-1, -2)) * sc
    if mask is not None:
        logits = logits + mask.to(torch.float32)
    probs = torch.softmax(logits, dim=-1)
    out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().to(q.dtype)
    return out, None


def _tiny_qwen2(num_layers: int = 3, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 16) -> Qwen2ForCausalLM:
    torch.manual_seed(1234)
    cfg = Qwen2Config(
        vocab_size=256,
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


# ==============================================================================
# 1. Registration, Factory, Bypass, and Exact Integer Budget Fixtures
# ==============================================================================
def test_registration_factory_bypass_and_exact_integer_fixtures():
    for name in ("keydiff", "turboquant", "turboquant_fifo"):
        assert name in ORACLE_AND_BASELINE_METHODS
        assert name in DEFAULT_BASELINE_METHODS

    # KeyDiff exact fixture: H=2, D=128, s=2, B=628736 (614 tok) -> 604 slots, 628,168 B/layer
    cfg_kd = FoldPolicyConfig(method="keydiff", strict_byte_match=True, target_budget_tokens=614)
    assert not cfg_kd.uses_tape_replay
    assert not cfg_kd.uses_uint24_tape
    assert not cfg_kd.uses_model_consensus()
    assert cfg_kd.resolved_surprise_scorer() == "none"
    b_kd = compute_memory_budget(cfg_kd, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
    assert b_kd["target_budget_bytes_per_layer"] == 628_736
    assert b_kd["keydiff_capacity"] == 604
    assert b_kd["total_retained_bytes_per_layer"] == 628_168
    assert_budget_compliance(b_kd)
    with pytest.raises(AssertionError):
        assert_budget_compliance(b_kd, extra_sparse_tokens=1)
    st_kd = create_layer_state(0, 2, 16, 128, cfg_kd, b_kd)
    assert isinstance(st_kd, KeyDiffLayerState)

    # KeyDiff rejects a budget that cannot hold one slot
    cfg_kd_tiny = FoldPolicyConfig(method="keydiff", strict_byte_match=True, target_budget_tokens=1)
    with pytest.raises(ValueError, match="cannot hold one slot"):
        compute_memory_budget(cfg_kd_tiny, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)

    # TurboQuant exact integer fixtures for Qwen2.5-3B (L=36, H=2, D=128, BF16):
    # 4K/15% (614 tok): 3,397 (b=2), 2,520 (b=3)
    # 4K/25% (1024 tok): 5,678 (b=2), 4,213 (b=3)
    expected_caps = {
        (614, 2): 3397,
        (614, 3): 2520,
        (1024, 2): 5678,
        (1024, 3): 4213,
    }
    for (tok_budget, b_bits), exp_cap in expected_caps.items():
        cfg_tq = FoldPolicyConfig(
            method="turboquant",
            turboquant_mse_bits=b_bits,
            strict_byte_match=True,
            target_budget_tokens=tok_budget,
        )
        assert not cfg_tq.uses_tape_replay
        assert not cfg_tq.uses_uint24_tape
        assert not cfg_tq.uses_model_consensus()
        assert cfg_tq.resolved_surprise_scorer() == "none"
        b_tq = compute_memory_budget(cfg_tq, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
        assert b_tq["turboquant_capacity"] == exp_cap
        F = turboquant_table_bytes(128, b_bits)
        P = turboquant_slot_bytes(2, 128, b_bits)
        assert b_tq["total_retained_bytes"] == F + 36 * (8 + exp_cap * P)
        assert_budget_compliance(b_tq)
        st_tq = create_layer_state(0, 2, 16, 128, cfg_tq, b_tq)
        assert isinstance(st_tq, TurboQuantLayerState)

    # TurboQuant rejects a budget that cannot hold one slot
    cfg_tq_tiny = FoldPolicyConfig(method="turboquant", turboquant_mse_bits=2, strict_byte_match=True, target_budget_tokens=3)
    with pytest.raises(ValueError, match="cannot hold one slot"):
        compute_memory_budget(cfg_tq_tiny, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)

    # turboquant_fifo forces fifo overflow and returns TurboQuantLayerState
    cfg_fifo = FoldPolicyConfig(method="turboquant_fifo", turboquant_mse_bits=2, strict_byte_match=True, target_budget_tokens=614)
    assert cfg_fifo.turboquant_overflow == "fifo"
    b_fifo = compute_memory_budget(cfg_fifo, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
    assert b_fifo["comparison_label"] == "turboquant_fifo"
    assert isinstance(create_layer_state(0, 2, 16, 128, cfg_fifo, b_fifo), TurboQuantLayerState)


# ==============================================================================
# 2. KeyDiff Algorithm & LayerState Invariants
# ==============================================================================
def test_keydiff_distinctive_per_head_qv_invariance_ties_and_zero_norm():
    H_kv, N, D = 2, 8, 4
    k = torch.zeros((H_kv, N, D), dtype=torch.float32)
    # Head 0: mostly [+1, 0, 0, 0], distinctive key at index 5 pointing [-1, 0, 0, 0]
    k[0, :, 0] = 1.0
    k[0, 5, :] = torch.tensor([-1.0, 0.0, 0.0, 0.0])
    # Head 1: mostly [0, +1, 0, 0], distinctive key at index 2 pointing [0, -1, 0, 0]
    k[1, :, 1] = 1.0
    k[1, 2, :] = torch.tensor([0.0, -1.0, 0.0, 0.0])

    # Keep capacity=3: head 0 must keep 5 + earliest ties [0, 1] -> [0, 1, 5];
    # head 1 must keep 2 + earliest ties [0, 1] -> [0, 1, 2]!
    keep = _keydiff_keep_indices(k, capacity=3)
    assert keep.tolist() == [[0, 1, 5], [0, 1, 2]]

    # Zero-norm cosine == 0.0: distinctive negative (-1) < zero-norm (0) < duplicates (+1)
    k_zero = k.clone()
    k_zero[0, 6, :] = 0.0  # cos_sim = 0.0 -> ranked strictly below +1 duplicates, above -1 distinctive!
    keep_z = _keydiff_keep_indices(k_zero, capacity=3)
    assert keep_z[0].tolist() == [0, 5, 6]

    # Verify KeyDiffLayerState gathers matching V and pos per head AND is invariant to Q/V changes!
    cfg = FoldPolicyConfig(method="keydiff", strict_byte_match=True, target_budget_tokens=4)
    # Use small head_dim=4, kv_dtype_bytes=4 (FP32) so capacity = floor((4*64 - 8) / (2*(32+8))) = floor(248/80) = 3!
    budget = compute_memory_budget(cfg, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=4)
    assert budget["keydiff_capacity"] == 3

    st1 = create_layer_state(0, H_kv, 4, D, cfg, budget)
    st2 = create_layer_state(0, H_kv, 4, D, cfg, budget)
    pos = torch.arange(100, 100 + N, dtype=torch.int64)
    q1 = torch.randn(1, 4, N, D)
    q2 = torch.randn(1, 4, N, D) * 5.0
    # Encode exact index in v[:, :, i, 0] so we verify right V gathered per head
    v1 = torch.arange(N, dtype=torch.float32)[None, None, :, None].expand(1, H_kv, N, D).clone()
    v2 = v1 * 3.0 + 7.0

    st1.forward_attention(q1, k.unsqueeze(0), v1, None, None, pos, 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    st2.forward_attention(q2, k.unsqueeze(0), v2, None, None, pos, 1.0 / math.sqrt(D), _dummy_sdpa, None, None)

    assert torch.equal(st1.pos_cache, st2.pos_cache)
    assert st1.pos_cache[0].tolist() == [100, 101, 105]
    assert st1.pos_cache[1].tolist() == [100, 101, 102]
    assert st1.v_cache[0, 0, :, 0].tolist() == [0.0, 1.0, 5.0]
    assert st1.v_cache[0, 1, :, 0].tolist() == [0.0, 1.0, 2.0]
    assert st1.live_retained_bytes() == st1.live_unique_storage_bytes() == st1.expected_live_bytes()


def test_keydiff_raw_mean_vs_unit_normalized_mean_differs():
    """Verify KeyDiff uses the FP32 arithmetic mean of RAW cached keys (not unit-normalized mean)."""
    # Construct 3 keys in R^2 with unequal norms:
    #   k0 = [100, 0]   (huge norm along +x)
    #   k1 = [0, 1]     (unit norm along +y)
    #   k2 = [0, 1]     (unit norm along +y)
    # Raw mean = [33.33, 0.67] -> points almost purely along +x!
    #   cos(k0, raw_mean) ≈ +0.9998 (HIGHEST -> evicted!)
    #   cos(k1, raw_mean) ≈ +0.0200 (LOWEST  -> kept!)
    #   cos(k2, raw_mean) ≈ +0.0200 (LOWEST  -> kept!)
    # Unit-normalized mean = ([1,0] + [0,1] + [0,1])/3 = [1/3, 2/3] -> points mostly along +y!
    #   cos(k0, norm_mean) = 1/sqrt(5) ≈ 0.4472 (LOWEST -> would keep k0!)
    #   cos(k1, norm_mean) = 2/sqrt(5) ≈ 0.8944
    #   cos(k2, norm_mean) = 2/sqrt(5) ≈ 0.8944
    k = torch.tensor([[[100.0, 0.0], [0.0, 1.0], [0.0, 1.0]]], dtype=torch.float32)  # [1, 3, 2]
    keep_raw = _keydiff_keep_indices(k, capacity=2)[0].tolist()
    assert keep_raw == [1, 2], f"Expected raw-mean selection [1, 2], got {keep_raw}"

    # Confirm normalized-mean WOULD have produced a different selection ([0, 1])!
    k_unit = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    keep_norm = _keydiff_keep_indices(k_unit, capacity=2)[0].tolist()
    assert keep_norm == [0, 1]
    assert keep_raw != keep_norm


def test_keydiff_chunks_decode_reset_and_future_causality():
    torch.manual_seed(31)
    H_q, H_kv, D = 4, 2, 16
    cfg = FoldPolicyConfig(method="keydiff", strict_byte_match=True, target_budget_tokens=10)
    budget = compute_memory_budget(cfg, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2)
    cap = budget["keydiff_capacity"]
    assert 5 <= cap < 10

    st = create_layer_state(0, H_kv, H_q, D, cfg, budget)
    # 1) First chunk strictly under capacity
    q1 = torch.randn(1, H_q, 3, D, dtype=torch.bfloat16)
    k1 = torch.randn(1, H_kv, 3, D, dtype=torch.bfloat16)
    v1 = torch.randn(1, H_kv, 3, D, dtype=torch.bfloat16)
    out1 = st.forward_attention(q1, k1, v1, None, None, torch.arange(0, 3), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    assert out1.shape == (1, 3, H_q, D)
    assert st.occupancy == 3 and st.compactions == 0
    assert st.live_retained_bytes() == st.live_unique_storage_bytes() == st.expected_live_bytes()

    # 2) Future-token causality check within a multi-token block
    k1_pert = k1.clone()
    v1_pert = v1.clone()
    k1_pert[:, :, 2, :] += 50.0
    v1_pert[:, :, 2, :] -= 50.0
    st_p = create_layer_state(0, H_kv, H_q, D, cfg, budget)
    out1_p = st_p.forward_attention(q1, k1_pert, v1_pert, None, None, torch.arange(0, 3), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    assert torch.allclose(out1[:, :2], out1_p[:, :2], atol=0.0, rtol=0.0)
    assert not torch.allclose(out1[:, 2], out1_p[:, 2])

    # 3) Overflowing chunk triggers compaction to exact capacity
    q2 = torch.randn(1, H_q, cap + 4, D, dtype=torch.bfloat16)
    k2 = torch.randn(1, H_kv, cap + 4, D, dtype=torch.bfloat16)
    v2 = torch.randn(1, H_kv, cap + 4, D, dtype=torch.bfloat16)
    st.forward_attention(q2, k2, v2, None, None, torch.arange(3, 3 + cap + 4), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    assert st.occupancy == cap and st.compactions == 1
    assert st.live_retained_bytes() == st.live_unique_storage_bytes() == st.expected_live_bytes()

    # 4) Single-token decode step keeps exact cap and advances next_pos
    qd = torch.randn(1, H_q, 1, D, dtype=torch.bfloat16)
    kd = torch.randn(1, H_kv, 1, D, dtype=torch.bfloat16)
    vd = torch.randn(1, H_kv, 1, D, dtype=torch.bfloat16)
    outd = st.forward_attention(qd, kd, vd, None, None, torch.tensor([3 + cap + 4]), 1.0 / math.sqrt(D), _dummy_sdpa, None, None, is_decode=True)
    assert outd.shape == (1, 1, H_q, D)
    assert st.occupancy == cap and int(st.next_pos.item()) == 4 + cap + 4
    assert st.live_retained_bytes() == st.live_unique_storage_bytes() == st.expected_live_bytes()

    # 5) Reset returns to exact 8-byte empty counter
    st.reset()
    assert st.occupancy == 0 and int(st.next_pos.item()) == 0
    assert st.live_retained_bytes() == st.live_unique_storage_bytes() == 8


# ==============================================================================
# 3. TurboQuant Codec, Math, Mutation Failure Control, Capacity & FIFO Overflow
# ==============================================================================
@pytest.mark.parametrize("bits", (1, 2, 3))
@pytest.mark.parametrize("D", (1, 7, 8, 13, 16, 17, 128))
def test_turboquant_pack_unpack_roundtrip_all_symbols_and_odd_dims(bits, D):
    n_syms = 1 << bits
    # Cover every symbol at every lane offset (catches cross-byte boundaries and tail padding!)
    rows = []
    for sym in range(n_syms):
        rows.append(torch.full((D,), sym, dtype=torch.int64))
    pattern = torch.arange(D, dtype=torch.int64) % n_syms
    rows.append(pattern)
    rows.append((pattern * 3 + 1) % n_syms)
    codes = torch.stack(rows, dim=0)  # [N, D]

    packed = pack_codes(codes, bits)
    assert packed.dtype == torch.uint8
    assert packed.shape == (codes.shape[0], (D * bits + 7) // 8)
    unpacked = unpack_codes(packed, bits, D)
    assert torch.equal(unpacked, codes)

    # Verify unused tail bits in the last byte are strictly 0
    rem_bits = (D * bits) % 8
    if rem_bits != 0:
        tail_mask = (~((1 << rem_bits) - 1)) & 0xFF
        assert int((packed[:, -1].to(torch.int32) & tail_mask).max().item()) == 0


def test_turboquant_haar_orthogonality_lloyd_max_fixed_points_and_zero_vectors():
    for D in (13, 128):
        for b in (2, 3):
            tbl = make_turboquant_tables(head_dim=D, mse_bits=b, seed=7)
            assert tbl.nbytes() == turboquant_table_bytes(D, b)
            # R^T R == I and R R^T == I
            eye = torch.eye(D, dtype=torch.float32)
            assert torch.allclose(tbl.R.T @ tbl.R, eye, atol=2e-6)
            assert torch.allclose(tbl.R @ tbl.R.T, eye, atol=2e-6)
            # S is independent from R
            assert not torch.allclose(tbl.S, tbl.R)

            # Verify Lloyd-Max centroid fixed points in FP64 against exact Beta density moments
            c = compute_sphere_lloyd_max_centroids(D, b)
            assert c.shape == (1 << b,)
            assert np.all(np.diff(c) > 0)
            assert np.allclose(c, -c[::-1], atol=1e-13)
            alpha = 0.5 * (D - 1)
            log_denom = math.log(D - 1) + (D - 2) * math.log(2.0) + float(scipy_special.betaln(alpha, alpha))
            edges = np.concatenate(([-1.0], 0.5 * (c[:-1] + c[1:]), [1.0]))
            F = scipy_special.betainc(alpha, alpha, np.clip(0.5 * (1.0 + edges), 0.0, 1.0))
            G = np.zeros_like(edges)
            interior = np.abs(edges) < 1.0
            G[interior] = np.exp(alpha * np.log1p(-(edges[interior] ** 2)) - log_denom)
            recomputed = (G[:-1] - G[1:]) / (F[1:] - F[:-1])
            assert np.allclose(c, recomputed, atol=1e-11)

            # Explicit zero-vector path (zero norm -> zero reconstruction, zero gamma, no NaNs)
            z = torch.zeros((2, 3, D), dtype=torch.float32)
            kc, ks, kn, kg = encode_keys(z, tbl)
            assert torch.all(kn == 0.0) and torch.all(kg == 0.0)
            k_hat = decode_keys(kc, ks, kn, kg, tbl)
            assert torch.all(k_hat == 0.0) and torch.isfinite(k_hat).all()
            vc, vn = encode_values(z, tbl)
            assert torch.all(vn == 0.0)
            v_hat = decode_values(vc, vn, tbl)
            assert torch.all(v_hat == 0.0) and torch.isfinite(v_hat).all()


def test_turboquant_qjl_dot_product_agreement_and_sign_flip_mutation_control():
    """Verify QJL dot product agrees with independently reconstructed keys, and flipping 1 sign fails!"""
    torch.manual_seed(7)
    D, b = 13, 3  # Odd D + 3-bit cross-byte codes + 5-bit sign tail!
    H_kv, G, Q, C = 2, 2, 3, 5
    tbl = make_turboquant_tables(head_dim=D, mse_bits=b, seed=7)

    q = torch.randn(H_kv, G, Q, D, dtype=torch.float32)
    k = torch.randn(H_kv, C, D, dtype=torch.float32)
    kc, ks, kn, kg = encode_keys(k, tbl)

    # 1) Direct rotated-query QJL dot product vs independently reconstructed keys
    dots_direct = turboquant_key_logits(q, kc, ks, kn, kg, tbl)
    k_hat = decode_keys(kc, ks, kn, kg, tbl)
    dots_ref = torch.matmul(q, k_hat.unsqueeze(1).transpose(-1, -2))
    assert torch.allclose(dots_direct, dots_ref, atol=1e-5, rtol=1e-5)

    # 2) Rule-12 failure control: flip ONE packed residual sign bit with known nonzero contribution!
    # Pick coordinate coord_i = 9 (byte 1, bit 1 -> exercises cross-byte sign packing!)
    h_idx, c_idx, coord_i = 0, 2, 9
    assert float(kg[h_idx, c_idx].item()) > 1e-4
    q_s_proj = float(torch.dot(q[h_idx, 0, 0], tbl.S[coord_i]).item())
    assert abs(q_s_proj) > 1e-3

    ks_mut = ks.clone()
    ks_mut[h_idx, c_idx, coord_i // 8] ^= (1 << (coord_i % 8))
    dots_mut = turboquant_key_logits(q, kc, ks_mut, kn, kg, tbl)

    # Exact analytical delta = +- 2 * sqrt(pi/2) / D * gamma * (q @ S^T)[coord_i]
    expected_abs_delta = 2.0 * math.sqrt(math.pi / 2.0) / float(D) * float(kg[h_idx, c_idx].item()) * abs(q_s_proj)
    observed_delta = abs(float(dots_mut[h_idx, 0, 0, c_idx].item()) - float(dots_ref[h_idx, 0, 0, c_idx].item()))
    assert observed_delta == pytest.approx(expected_abs_delta, rel=1e-4, abs=1e-5)
    assert not torch.allclose(dots_mut, dots_ref, atol=1e-5, rtol=1e-5)


def test_turboquant_pure_capacity_fail_closed_and_fifo_crossing_history():
    torch.manual_seed(41)
    H_q, H_kv, D = 4, 2, 16
    # Choose a tiny budget so capacity C is small (e.g., C ~ 10-20)
    # F = 4 * (2*256 + 4) = 2064, L=2 -> F/L = 1032; P = 2 * (2*4 + 2 + 12) = 44 B/tok.
    # bytes_per_kv_token (bf16) = 2*2*16*2 = 128 B/tok.
    # target_budget_tokens = 12 -> B = 1536 -> C = floor((1536 - 8 - 1032) / 44) = floor(496 / 44) = 11!
    cfg_pure = FoldPolicyConfig(
        method="turboquant",
        turboquant_mse_bits=2,
        turboquant_overflow="error",
        strict_byte_match=True,
        target_budget_tokens=12,
    )
    b_pure = compute_memory_budget(cfg_pure, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2)
    C = b_pure["turboquant_capacity"]
    assert C == 11

    st_pure = create_layer_state(0, H_kv, H_q, D, cfg_pure, b_pure)
    q_init = torch.randn(1, H_q, 8, D, dtype=torch.bfloat16)
    k_init = torch.randn(1, H_kv, 8, D, dtype=torch.bfloat16)
    v_init = torch.randn(1, H_kv, 8, D, dtype=torch.bfloat16)
    st_pure.forward_attention(q_init, k_init, v_init, None, None, torch.arange(0, 8), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    assert st_pure.occupancy == 8

    # Snapshot state BEFORE overflow attempt
    snap = (
        st_pure.k_codes.clone(),
        st_pure.k_qjl_signs.clone(),
        st_pure.k_norm.clone(),
        st_pure.k_gamma.clone(),
        st_pure.v_codes.clone(),
        st_pure.v_norm.clone(),
        st_pure.next_pos.clone(),
        st_pure.committed_pos,
        st_pure.live_retained_bytes(),
    )

    # Attempt to append 5 tokens (8 + 5 = 13 > 11) -> MUST raise TurboQuantCapacityError BEFORE mutating state!
    q_over = torch.randn(1, H_q, 5, D, dtype=torch.bfloat16)
    k_over = torch.randn(1, H_kv, 5, D, dtype=torch.bfloat16)
    v_over = torch.randn(1, H_kv, 5, D, dtype=torch.bfloat16)
    with pytest.raises(TurboQuantCapacityError):
        st_pure.forward_attention(q_over, k_over, v_over, None, None, torch.arange(8, 13), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)

    assert torch.equal(st_pure.k_codes, snap[0])
    assert torch.equal(st_pure.k_qjl_signs, snap[1])
    assert torch.equal(st_pure.k_norm, snap[2])
    assert torch.equal(st_pure.k_gamma, snap[3])
    assert torch.equal(st_pure.v_codes, snap[4])
    assert torch.equal(st_pure.v_norm, snap[5])
    assert torch.equal(st_pure.next_pos, snap[6])
    assert st_pure.committed_pos == snap[7]
    assert st_pure.live_retained_bytes() == snap[8]

    # Now test labeled FIFO overflow: multi-token crossing block (8 + 5 -> cap 11)
    # MUST preserve exact per-row history matching token-by-token (Q=1) FIFO!
    cfg_fifo = FoldPolicyConfig(
        method="turboquant_fifo",
        turboquant_mse_bits=2,
        strict_byte_match=True,
        target_budget_tokens=12,
    )
    b_fifo = compute_memory_budget(cfg_fifo, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2)
    st_blk = create_layer_state(0, H_kv, H_q, D, cfg_fifo, b_fifo)
    st_tok = create_layer_state(0, H_kv, H_q, D, cfg_fifo, b_fifo)

    # Feed initial 8 tokens identically
    st_blk.forward_attention(q_init, k_init, v_init, None, None, torch.arange(0, 8), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    st_tok.forward_attention(q_init, k_init, v_init, None, None, torch.arange(0, 8), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)

    # Block path: feed all 5 crossing tokens in one call
    out_blk = st_blk.forward_attention(q_over, k_over, v_over, None, None, torch.arange(8, 13), 1.0 / math.sqrt(D), _dummy_sdpa, None, None)
    # Token-by-token reference path: feed 1 token at a time
    outs_tok = []
    for i in range(5):
        ot = st_tok.forward_attention(
            q_over[:, :, i : i + 1, :],
            k_over[:, :, i : i + 1, :],
            v_over[:, :, i : i + 1, :],
            None,
            None,
            torch.tensor([8 + i]),
            1.0 / math.sqrt(D),
            _dummy_sdpa,
            None,
            None,
            is_decode=True,
        )
        outs_tok.append(ot)
    out_tok = torch.cat(outs_tok, dim=1)

    assert torch.allclose(out_blk.float(), out_tok.float(), atol=2e-2, rtol=2e-2)
    assert st_blk.occupancy == C and st_tok.occupancy == C
    assert st_blk.evicted_tokens == 2 and st_tok.evicted_tokens == 2
    assert torch.equal(st_blk.k_codes, st_tok.k_codes)
    assert torch.equal(st_blk.k_qjl_signs, st_tok.k_qjl_signs)
    assert torch.equal(st_blk.v_codes, st_tok.v_codes)
    assert st_blk.live_retained_bytes() == st_blk.live_unique_storage_bytes() == st_blk.expected_live_bytes()


# ==============================================================================
# 4. Tiny CPU Model + ContextFoldingRunner Integration & Strict Byte Mutation Controls
# ==============================================================================
def _snapshot_runner_layer_tensors(runner: ContextFoldingRunner) -> list[dict[str, torch.Tensor]]:
    snaps = []
    for st in runner.layer_states:
        layer_snap = {}
        for k, v in vars(st).items():
            if not k.startswith("_") and isinstance(v, torch.Tensor):
                layer_snap[k] = v.detach().cpu().clone()
        snaps.append(layer_snap)
    return snaps


@pytest.mark.parametrize("method,target_toks", [("keydiff", 12), ("turboquant", 24), ("turboquant_fifo", 12)])
def test_runner_doc_then_query_identical_doc_state_shared_tables_and_reuse(method, target_toks):
    model = _tiny_qwen2(num_layers=3, num_q_heads=4, num_kv_heads=2, head_dim=16)
    cfg = FoldPolicyConfig(method=method, strict_byte_match=True, target_budget_tokens=target_toks, turboquant_mse_bits=2)

    doc_ids = torch.arange(10, 42, dtype=torch.long).unsqueeze(0)   # 32 doc tokens
    q_ids_a = torch.tensor([[101, 102, 103, 104]], dtype=torch.long)
    q_ids_b = torch.tensor([[201, 202, 203, 204, 205]], dtype=torch.long)

    snapshots = []
    with ContextFoldingRunner(model, None, cfg) as runner:
        # Capture cache snapshot right at on_doc_end() boundary
        orig_on_doc_end = runner.layer_states[-1].on_doc_end

        def _hook_doc_end():
            orig_on_doc_end()
            snapshots.append(_snapshot_runner_layer_tensors(runner))

        runner.layer_states[-1].on_doc_end = _hook_doc_end

        out_a = runner.prefill_doc_then_query(doc_ids, q_ids_a, max_new_tokens=3, chunk_size=8)
        mem_a = runner.verify_strict_byte_invariants(stage="after_run_a")

        # Audit occupied/saturated storage & shared TurboQuant tables counted ONCE across all 3 layers
        assert mem_a["live_retained_bytes"] == mem_a["live_unique_storage_bytes"]
        assert mem_a["live_retained_bytes"] <= runner.budget["total_retained_bytes"]
        assert mem_a["live_retained_bytes"] <= runner.budget["target_budget_bytes"]
        if method in ("turboquant", "turboquant_fifo"):
            F = turboquant_table_bytes(16, 2)
            assert mem_a["shared_turboquant_table_bytes"] == F
            sum_layers = sum(st.live_retained_bytes() for st in runner.layer_states)
            assert mem_a["live_retained_bytes"] == F + sum_layers
            assert mem_a["live_unique_storage_bytes"] == F + sum_layers

        # Second run with DIFFERENT question (tests reset/reuse + identical doc state at on_doc_end!)
        out_b = runner.prefill_doc_then_query(doc_ids, q_ids_b, max_new_tokens=3, chunk_size=8)
        assert out_a["diagnostics"]["budget_satisfied"] is True
        assert out_b["diagnostics"]["budget_satisfied"] is True

        # Verify resolve_live_memory_accounting accepts valid runtime measurements
        mem_acc = resolve_live_memory_accounting(method, 36, out_a, runner.budget, num_layers=3)
        assert mem_acc["live_retained_bytes_measured"] is True
        assert mem_acc["live_retained_bytes"] == out_a["live_retained_bytes"]

    assert len(snapshots) == 2
    for l_idx in range(3):
        assert set(snapshots[0][l_idx].keys()) == set(snapshots[1][l_idx].keys())
        for k in snapshots[0][l_idx]:
            assert torch.equal(snapshots[0][l_idx][k], snapshots[1][l_idx][k]), (
                f"{method} layer {l_idx} tensor {k} differed across held-out questions at on_doc_end!"
            )


@pytest.mark.parametrize("method,target_toks", [("keydiff", 12), ("turboquant_fifo", 12)])
def test_runner_strict_byte_mutation_controls_oversized_view_and_one_unledgered_byte(method, target_toks):
    """Rule-12 failure controls:
    1) Replace a retained tensor with an oversized backing-storage slice view -> MUST FAIL!
    2) Inject ONE unledgered byte onto a layer state -> MUST FAIL!
    3) Missing / over-budget runner accounting -> MUST FAIL before emitting a record!
    """
    model = _tiny_qwen2(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
    cfg = FoldPolicyConfig(method=method, strict_byte_match=True, target_budget_tokens=target_toks, turboquant_mse_bits=2)
    doc_ids = torch.arange(1, 25, dtype=torch.long).unsqueeze(0)
    q_ids = torch.tensor([[50, 51]], dtype=torch.long)

    with ContextFoldingRunner(model, None, cfg) as runner:
        out = runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=2, chunk_size=8)
        # Clean state passes
        runner.verify_strict_byte_invariants(stage="clean")

        # Mutation 1: Inject ONE unledgered byte onto layer 0 -> MUST FAIL!
        st0 = runner.layer_states[0]
        st0.unledgered_one_byte = torch.zeros((1,), dtype=torch.uint8)
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="one_unledgered_byte")
        delattr(st0, "unledgered_one_byte")
        runner.verify_strict_byte_invariants(stage="restored_after_unledgered")

        # Mutation 2: Oversized backing view on retained payload -> MUST FAIL!
        if method == "keydiff":
            orig_k = st0.k_cache
            big = torch.zeros((1, orig_k.shape[1], orig_k.shape[2] + 8, orig_k.shape[3]), dtype=orig_k.dtype)
            big[:, :, : orig_k.shape[2], :] = orig_k
            st0.k_cache = big[:, :, : orig_k.shape[2], :]  # Logical numel same, physical storage larger!
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="oversized_view")
            st0.k_cache = orig_k
        else:
            orig_kc = st0.k_codes
            big = torch.zeros((orig_kc.shape[0], orig_kc.shape[1] + 8, orig_kc.shape[2]), dtype=orig_kc.dtype)
            big[:, : orig_kc.shape[1], :] = orig_kc
            st0.k_codes = big[:, : orig_kc.shape[1], :]
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="oversized_view")
            st0.k_codes = orig_kc

        # Mutation 3: Missing measurement or over-budget measurement fails resolve_live_memory_accounting!
        bad_missing = dict(out, live_retained_bytes=0)
        with pytest.raises(RuntimeError, match="missing"):
            resolve_live_memory_accounting(method, 26, bad_missing, runner.budget, num_layers=2)

        bad_over = dict(
            out,
            live_retained_bytes=runner.budget["target_budget_bytes"] + 1,
            diagnostics=dict(
                out["diagnostics"],
                live_unique_storage_bytes=runner.budget["target_budget_bytes"] + 1,
            ),
        )
        with pytest.raises(RuntimeError, match="exceeded|violated"):
            resolve_live_memory_accounting(method, 26, bad_over, runner.budget, num_layers=2)


# ==============================================================================
# 5. Round 2 P1 Regression Controls (Masks, Strict Census, Forward/Export Gates, Lazy SciPy)
# ==============================================================================
def test_p1_1_supplied_attention_mask_masked_v_fixture_and_full_history_gather():
    """P1 #1: Masking the only nonzero V token MUST produce exact zero output on row 1 for both arms."""
    H_q, H_kv, D = 4, 2, 4
    sc = 1.0 / math.sqrt(D)
    q = torch.ones((1, H_q, 2, D), dtype=torch.float32)
    k = torch.ones((1, H_kv, 2, D), dtype=torch.float32)
    v = torch.zeros((1, H_kv, 2, D), dtype=torch.float32)
    v[:, :, 0, :] = 2.0  # ONLY token 0 has nonzero V!

    # Additive mask hiding column 0 from row 1 (leaving row 1 attending ONLY to token 1 whose V == 0)
    mask_add = torch.tensor([[0.0, float("-inf")], [float("-inf"), 0.0]], dtype=torch.float32)
    mask_bool = torch.tensor([[True, False], [False, True]], dtype=torch.bool)

    for method in ("keydiff", "turboquant"):
        cfg = FoldPolicyConfig(
            method=method,
            strict_byte_match=True,
            target_budget_tokens=32,
            turboquant_mse_bits=2,
        )
        b = compute_memory_budget(cfg, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=4)
        for m_in in (mask_add, mask_bool):
            st = create_layer_state(0, H_kv, H_q, D, cfg, b)
            out = st.forward_attention(q, k, v, None, None, torch.arange(2), sc, _dummy_sdpa, None, m_in)
            assert torch.allclose(out[:, 1, :, :], torch.zeros_like(out[:, 1, :, :]), atol=1e-6), (
                f"{method} ignored supplied attention_mask on row 1: got {out[0, 1, 0].tolist()}"
            )

    # Verify KeyDiff gathers full-history mask columns per KV head by absolute position after eviction!
    cfg_kd = FoldPolicyConfig(method="keydiff", strict_byte_match=True, target_budget_tokens=3)
    b_kd = compute_memory_budget(cfg_kd, num_layers=2, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=4)
    assert b_kd["keydiff_capacity"] == 2
    st_kd = create_layer_state(0, H_kv, H_q, D, cfg_kd, b_kd)
    # Chunk 1 (3 tokens -> evicted to 2): head 0 keeps distinctive pos 2; head 1 keeps distinctive pos 1
    k_c1 = torch.zeros((1, H_kv, 3, D), dtype=torch.float32)
    k_c1[0, 0, :, 0] = 1.0
    k_c1[0, 0, 2, :] = torch.tensor([-1.0, 0.0, 0.0, 0.0])  # head 0 retains [0, 2]
    k_c1[0, 1, :, 1] = 1.0
    k_c1[0, 1, 1, :] = torch.tensor([0.0, -1.0, 0.0, 0.0])  # head 1 retains [0, 1]
    v_c1 = torch.zeros((1, H_kv, 3, D), dtype=torch.float32)
    v_c1[0, 0, 2, :] = 5.0  # nonzero ONLY at abs pos 2 on head 0
    v_c1[0, 1, 1, :] = 7.0  # nonzero ONLY at abs pos 1 on head 1
    st_kd.forward_attention(torch.ones((1, H_q, 3, D)), k_c1, v_c1, None, None, torch.arange(3), sc, _dummy_sdpa, None, None)
    assert st_kd.pos_cache[0].tolist() == [0, 2]
    assert st_kd.pos_cache[1].tolist() == [0, 1]

    # Chunk 2 (1 token at abs pos 3, V=0) with full-history mask [1, 1, 1, 4] masking abs pos 1 and 2!
    mask_full_hist = torch.tensor([[[[0.0, float("-inf"), float("-inf"), 0.0]]]], dtype=torch.float32)
    out_c2 = st_kd.forward_attention(
        torch.ones((1, H_q, 1, D)),
        torch.ones((1, H_kv, 1, D)),
        torch.zeros((1, H_kv, 1, D)),
        None,
        None,
        torch.tensor([3]),
        sc,
        _dummy_sdpa,
        None,
        mask_full_hist,
    )
    assert torch.allclose(out_c2, torch.zeros_like(out_c2), atol=1e-6)


def test_p1_2_strict_census_catches_private_nested_and_non_runner_tq_tables():
    """P1 #2: Private fields, dict-nested buffers, and private TurboQuant tables MUST fail strict verification."""
    model = _tiny_qwen2(num_layers=3, num_q_heads=4, num_kv_heads=2, head_dim=16)

    for method, target_toks in (("keydiff", 12), ("turboquant", 24)):
        cfg = FoldPolicyConfig(method=method, strict_byte_match=True, target_budget_tokens=target_toks, turboquant_mse_bits=2)
        with ContextFoldingRunner(model, None, cfg) as runner:
            runner.verify_strict_byte_invariants(stage="empty_clean")

            st0 = runner.layer_states[0]
            # 1) Private 1-byte tensor MUST fail!
            st0._private_byte = torch.zeros((1,), dtype=torch.uint8)
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="private_byte")
            delattr(st0, "_private_byte")

            # 2) Nested dict/list 1-byte tensor MUST fail!
            st0._nested_bag = {"deep": [torch.zeros((1,), dtype=torch.uint8)]}
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="nested_byte")
            delattr(st0, "_nested_bag")

            # 3) Alias to an already-owned buffer shares storage pointer -> deduplicated cleanly!
            st0._alias_ref = st0.next_pos
            runner.verify_strict_byte_invariants(stage="aliased_ok")
            delattr(st0, "_alias_ref")

            # 4) Non-runner-owned TurboQuant table MUST fail ownership check AND refuse private creation!
            if method == "turboquant":
                orig_tbl = st0._tables
                st0._tables = make_turboquant_tables(16, mse_bits=2, seed=999)
                with pytest.raises(RuntimeError, match="ownership violation"):
                    runner.verify_strict_byte_invariants(stage="non_runner_table")
                st0._tables = None
                with pytest.raises(RuntimeError, match="requires runner-owned shared tables"):
                    st0.get_tables(torch.device("cpu"))
                st0._tables = orig_tbl
                runner.verify_strict_byte_invariants(stage="restored")


def test_p1_3_forward_logits_enforcement_and_strict_export_chain():
    """P1 #3: forward_logits() invokes verify_strict_byte_invariants per block; export gate checks live==unique<=ledger<=target."""
    model = _tiny_qwen2(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=16)
    cfg = FoldPolicyConfig(method="keydiff", strict_byte_match=True, target_budget_tokens=12)
    ids = torch.arange(1, 13, dtype=torch.long).unsqueeze(0)

    with ContextFoldingRunner(model, None, cfg) as runner:
        calls: list[str] = []
        orig_verify = runner.verify_strict_byte_invariants

        def _sentinel_raise(stage: str = "runtime"):
            calls.append(stage)
            raise RuntimeError(f"SENTINEL_FIRED:{stage}")

        runner.verify_strict_byte_invariants = _sentinel_raise  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="SENTINEL_FIRED:forward_logits_block"):
            runner.forward_logits(ids, chunk_size=4)
        assert calls == ["forward_logits_block"]
        runner.verify_strict_byte_invariants = orig_verify  # type: ignore[method-assign]

    # Export gate: reject live=unique=2, ledger=3, target=2 (ledger > target)!
    bad_ledger_gt_target = {
        "live_retained_bytes": 2,
        "diagnostics": {
            "budget_satisfied": True,
            "live_unique_storage_bytes": 2,
            "ledger_budget_bytes": 3,
        },
    }
    bad_budget_info = {
        "bytes_per_kv_token": 1,
        "total_retained_bytes": 3,
        "target_budget_bytes": 2,
    }
    with pytest.raises(RuntimeError, match="budget chain violated"):
        resolve_live_memory_accounting("keydiff", 2, bad_ledger_gt_target, bad_budget_info, num_layers=2)

    # Export gate: reject runtime_ledger != exported_ledger!
    mismatched_ledger = {
        "live_retained_bytes": 2,
        "diagnostics": {
            "budget_satisfied": True,
            "live_unique_storage_bytes": 2,
            "ledger_budget_bytes": 2,
        },
    }
    with pytest.raises(RuntimeError, match="ledger mismatch"):
        resolve_live_memory_accounting(
            "keydiff", 2, mismatched_ledger, {"bytes_per_kv_token": 1, "total_retained_bytes": 4, "target_budget_bytes": 4}, num_layers=2
        )


def test_p1_4_legacy_arms_import_cleanly_without_scipy():
    """P1 #4: With Torch & HF model modules loaded and SciPy unavailable, importing src/ & legacy arms MUST succeed."""
    import subprocess
    import sys

    code = (
        "import builtins, sys\n"
        "import torch\n"
        "from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS\n"
        "from transformers.models.llama import modeling_llama\n"
        "from transformers.models.qwen2 import modeling_qwen2\n"
        "for k in [m for m in sys.modules if m == 'scipy' or m.startswith('scipy.')]:\n"
        "    del sys.modules[k]\n"
        "_orig_import = builtins.__import__\n"
        "def _no_scipy_import(name, *args, **kwargs):\n"
        "    if name == 'scipy' or name.startswith('scipy.'):\n"
        "        raise ModuleNotFoundError('No module named scipy')\n"
        "    return _orig_import(name, *args, **kwargs)\n"
        "builtins.__import__ = _no_scipy_import\n"
        "import src\n"
        "from src.config import FoldPolicyConfig, compute_memory_budget\n"
        "from src.baselines import create_layer_state\n"
        "from src.hf_patch import ContextFoldingRunner\n"
        "for m in ('full_kv', 'keydiff', 'attention_matching'):\n"
        "    cfg = FoldPolicyConfig(method=m, strict_byte_match=True, target_budget_tokens=32, am_live_tail_window=8, am_max_doc_tokens=64)\n"
        "    b = compute_memory_budget(cfg, num_layers=2, num_kv_heads=2, head_dim=16, kv_dtype_bytes=2, num_q_heads=4)\n"
        "    st = create_layer_state(0, 2, 4, 16, cfg, b)\n"
        "assert 'scipy' not in sys.modules\n"
        "print('NO_SCIPY_LEGACY_IMPORT_OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Fresh import without SciPy failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "NO_SCIPY_LEGACY_IMPORT_OK" in res.stdout

