"""Compact adversarial fixture suite & Rule-12 mutation proofs for Context Folding v08.

Covers all 10 deterministic CPU fixtures from the v07 adversarial audit plus Rule-12 mutation
proofs and post-commit donor-vs-oracle lineage instrumentation:
  1. Same-key / opposite-value cluster (mass vs output distinction).
  2. Positive-rescaling key pair (norm-blind feature distance + exact attention output gap).
  3. Equal-radius / different-phase clusters & periodic RoPE-frequency offset cluster.
  4. Cheap duplicate pair simultaneous deletion (post-selection coverage loss).
  5. Donor shortlist containing only singletons while eligible n>=2 donor exists elsewhere.
  6. Layer-0 M0=416 with 256 resident n>1 split targets (A + P + 2S > M_slot truncation).
  7. Donor whose count drops below 2 partway through a batch (+ split-source reservation).
  8. Mixed per-layer/head residency, duplicate tags after splitting, & masked right-padding.
  9. Zero-energy blocks, FP16-limit energy, int16 wrap/saturation, pin mean_rho safety, & ties.
 10. No-query prefix invariance & frozen-calibration post-document check.
 11. Rule-12 mutation proofs (feasibility guard, exhaustive fallback, conservation assertion).
 12. Post-commit donor-vs-oracle lineage audit through victim folds and committed decrements.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.baselines import CF2Cycle2UnifiedLayerState, create_layer_state
from src.config import FoldPolicyConfig, compute_memory_budget
from src.hf_patch import ContextFoldingRunner
from src.math_core import (
    c2_bessel_psi_4band,
    c2_build_joint_features,
    c2_quenched_fw_cumulant,
    compute_dynamic_n_coh,
)
from src.quant_rht import pack_lloyd4, rht_forward


def _sdpa_eager(attn_module, q, k, v, attention_mask=None, dropout=0.0, scaling=None, is_causal=False):
    B, H_q, Q, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    k_rep = k.repeat_interleave(G, dim=1)
    v_rep = v.repeat_interleave(G, dim=1)
    sc = (1.0 / math.sqrt(D)) if scaling is None else float(scaling)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * sc
    if attention_mask is not None:
        scores = scores + attention_mask.float()
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_rep.float()).to(q.dtype)
    return out.transpose(1, 2).contiguous(), None


def _make_state(
    *,
    layer_idx: int = 0,
    H_kv: int = 2,
    H_q: int = 4,
    d_h: int = 64,
    slot_cap: int = 32,
    use_q4: bool = False,
    method: str = "cf2_c2c_calibrated",
) -> CF2Cycle2UnifiedLayerState:
    cfg = FoldPolicyConfig(
        method=method,
        target_budget_tokens=614,
        strict_byte_match=True,
        alpha=1.0,
        v2_protect_layer0_bf16=(not use_q4),
    )
    budget = compute_memory_budget(cfg, num_layers=4, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
    # Override slot_cap cleanly for deterministic synthetic fixtures
    spec_key = "v2_layer0_spec" if layer_idx == 0 else "v2_std_spec"
    budget[spec_key] = dict(budget[spec_key])
    budget[spec_key]["slot_cap"] = int(slot_cap)
    budget[spec_key]["use_q4"] = bool(use_q4)
    st = create_layer_state(layer_idx, H_kv, H_q, d_h, cfg, budget)
    assert isinstance(st, CF2Cycle2UnifiedLayerState)
    return st


def _populate_synthetic_slots(
    st: CF2Cycle2UnifiedLayerState,
    K_unrot: torch.Tensor,   # [H_kv, M, d_h] FP32
    V_unrot: torch.Tensor,   # [H_kv, M, d_h] FP32
    slot_n: torch.Tensor,    # [H_kv, M] int32
    abs_pos: torch.Tensor,   # [H_kv, M] int64
    *,
    committed_pos: int = 4096,
    slot_exp: torch.Tensor | None = None,
    slot_score: torch.Tensor | None = None,
    slot_spread: torch.Tensor | None = None,
    slot_r2: torch.Tensor | None = None,
) -> None:
    H_kv, M, d_h = K_unrot.shape
    device = K_unrot.device
    st.committed_pos = int(committed_pos)
    st.fold_watermark = int(committed_pos - 128)
    st._ensure_stats(device)
    if st.use_q4:
        kr = rht_forward(K_unrot, layer_id=st.layer_idx, stream=0)
        vr = rht_forward(V_unrot, layer_id=st.layer_idx, stream=1)
        st.slot_k_q4, st.slot_k_scale = pack_lloyd4(kr)
        st.slot_v_q4, st.slot_v_scale = pack_lloyd4(vr)
    else:
        st.slot_k_bf16 = K_unrot.unsqueeze(0).to(st.kv_dtype).contiguous()
        st.slot_v_bf16 = V_unrot.unsqueeze(0).to(st.kv_dtype).contiguous()
    st.slot_n = slot_n.to(device=device, dtype=torch.int32).contiguous().clone()
    st.slot_pos_tag = st._pos_to_tag16(abs_pos.to(device=device, dtype=torch.int64)).contiguous()
    st.slot_pos_spread = (
        torch.zeros((H_kv, M), device=device, dtype=torch.int16)
        if slot_spread is None
        else slot_spread.to(device=device, dtype=torch.int16).contiguous()
    )
    st.slot_r2_band = (
        torch.zeros((H_kv, M, 4), device=device, dtype=torch.float16)
        if slot_r2 is None
        else slot_r2.to(device=device, dtype=torch.float16).contiguous()
    )
    st.slot_score = (
        torch.ones((H_kv, M), device=device, dtype=torch.float32)
        if slot_score is None
        else slot_score.to(device=device, dtype=torch.float32).contiguous()
    )
    st.slot_exp = (
        torch.full((H_kv, M), 10, device=device, dtype=torch.int16)
        if slot_exp is None
        else slot_exp.to(device=device, dtype=torch.int16).contiguous()
    )
    st._max_multi_slots = M
    st.compactions = 1


# ==============================================================================
# Fixture 1: Same-key / opposite-value cluster (mass vs output distinction)
# ==============================================================================
def test_fixture01_same_key_opposite_value_mass_vs_output() -> None:
    d_h = 64
    k = torch.ones((1, 2, d_h), dtype=torch.float32)
    v = torch.stack([torch.ones(d_h), -torch.ones(d_h)], dim=0).unsqueeze(0)  # +1 and -1
    q = torch.ones((1, 1, d_h), dtype=torch.float32) * (1.0 / math.sqrt(d_h))

    # Exact attention over the 2-token cluster: equal logits => exact output is 0!
    logits = torch.matmul(q, k.transpose(-2, -1))  # [1, 1, 2]
    exact_Z = torch.exp(logits).sum(dim=-1)
    exact_out = torch.matmul(torch.softmax(logits, dim=-1), v)
    assert torch.allclose(exact_out, torch.zeros_like(exact_out), atol=1e-6)

    # Representative leader (token 0) with exact log(n)=log(2) mass correction matches Z exactly,
    # yet outputs +v instead of 0 (demonstrating mass != output preservation).
    leader_Z = torch.exp(logits[:, :, :1] + math.log(2.0)).squeeze(-1)
    assert torch.allclose(leader_Z, exact_Z, rtol=1e-6)
    leader_out = v[:, :1, :]
    assert float((leader_out - exact_out).abs().mean().item()) == pytest.approx(1.0, abs=1e-6)

    # Verify CFv2's value-aware joint feature space separates same-key/opposite-value tokens!
    q_e = torch.ones((1, d_h), dtype=torch.float32)
    v_rms2 = torch.ones((1,), dtype=torch.float32)
    U = c2_build_joint_features(k, v, q_e, v_rms2, n_coh=16, alpha_v=1.0, lambda_r=0.5)
    dist_01 = float(((U[0, 0] - U[0, 1]) ** 2).sum().item())
    assert dist_01 > 1.0, f"Expected value-aware feature distance > 1.0 for opposite values, got {dist_01}"


# ==============================================================================
# Fixture 2: Positive-rescaling key pair (norm-blind distance & output gap)
# ==============================================================================
def test_fixture02_positive_rescaling_norm_blind_distance() -> None:
    d_h = 64
    torch.manual_seed(42)
    k0 = torch.randn((1, 1, d_h), dtype=torch.float32) + 0.5
    k1 = 10.0 * k0  # exact positive rescaling c = 10 > 0
    K = torch.cat([k0, k1], dim=1)
    v0 = torch.ones((1, 1, d_h), dtype=torch.float32)
    V = torch.cat([v0, v0], dim=1)
    q_e = torch.ones((1, d_h), dtype=torch.float32)
    v_rms2 = torch.ones((1,), dtype=torch.float32)

    U = c2_build_joint_features(K, V, q_e, v_rms2, n_coh=16, alpha_v=1.0, lambda_r=0.5)
    dist_scaled = float(((U[0, 0] - U[0, 1]) ** 2).sum().item())
    assert dist_scaled < 1e-10, f"Expected norm-blind zero feature distance for k vs 10k, got {dist_scaled}"

    # Verify exact numerical output discrepancy (logits 1 & 10, outside 0-val token logit 5)
    pos_exact = (math.exp(1.0) + math.exp(10.0)) / (math.exp(1.0) + math.exp(10.0) + math.exp(5.0))
    pos_low_leader = 2.0 * math.exp(1.0) / (2.0 * math.exp(1.0) + math.exp(5.0))
    neg_exact = (math.exp(-1.0) + math.exp(-10.0)) / (math.exp(-1.0) + math.exp(-10.0) + math.exp(-5.0))
    neg_hi_leader = 2.0 * math.exp(-10.0) / (2.0 * math.exp(-10.0) + math.exp(-5.0))
    assert pos_exact == pytest.approx(0.993308, abs=1e-5)
    assert pos_low_leader == pytest.approx(0.035337, abs=1e-5)
    assert neg_exact == pytest.approx(0.982016, abs=1e-5)
    assert neg_hi_leader == pytest.approx(0.013297, abs=1e-5)


# ==============================================================================
# Fixture 3: Equal-radius/different-phase & periodic RoPE-frequency offset
# ==============================================================================
def test_fixture03_equal_radius_different_phase_and_periodic_rope_offset() -> None:
    # Part A: Equal-radius different-phase clusters at Qwen omega = 1e6^(-1/64)
    omega = 1e6 ** (-1.0 / 64.0)
    offsets_A = np.array([-8, -1, 1, 8], dtype=np.float64)
    offsets_B = np.array([-8, -4, 4, 8], dtype=np.float64)
    # Identical radius = 8, count = 5 (1 leader + 4 ghosts), equal norms -> identical summaries
    assert int(np.max(np.abs(offsets_A))) == int(np.max(np.abs(offsets_B))) == 8
    mass_A = float(np.exp(2.0 * np.cos(omega * offsets_A)).sum())
    mass_B = float(np.exp(2.0 * np.cos(omega * offsets_B)).sum())
    assert mass_A == pytest.approx(22.378620, abs=1e-5)
    assert mass_B == pytest.approx(14.661391, abs=1e-5)
    assert abs(mass_A - mass_B) > 7.5

    # Part B: Periodic cluster at Qwen d=128, theta=1e6 median incoherent frequency
    d_h = 128
    half = d_h // 2
    inv_freq = torch.tensor([1e6 ** (-2.0 * i / d_h) for i in range(half)], dtype=torch.float32)
    n_coh = compute_dynamic_n_coh(half, 4048, inv_freq=inv_freq)
    n_inc = half - n_coh
    p_med = n_inc // 2
    omega_hi = float(inv_freq[p_med].item())
    assert n_coh == 31
    assert abs(math.cos(omega_hi * 99.0)) > 0.9999

    # Feed into actual c2_bessel_psi_4band + c2_quenched_fw_cumulant
    q_inc = torch.zeros((1, 1, 1, d_h), dtype=torch.float32)
    q_inc[0, 0, 0, p_med] = 8.0
    plane_shape = torch.full((1, half), 1.0 / 16.0, dtype=torch.float32)
    r2_band = torch.full((1, 1, 4), 16.0, dtype=torch.float32)
    psi_raw, hoeff = c2_bessel_psi_4band(q_inc, r2_band, plane_shape, r_is_r2=True)
    gate = 1.0 - math.exp(-0.5 * (omega_hi * 99.0) ** 2)
    assert gate == pytest.approx(0.992557, abs=1e-5)

    psi_capped = torch.minimum(psi_raw * gate, hoeff).clamp(min=0.0, max=6.0)
    psi_fw = c2_quenched_fw_cumulant(psi_capped, torch.tensor([[[[2.0]]]]))
    leader_logit = -8.0
    pred_logZ = float(leader_logit + F.softplus(psi_fw + math.log(2.0) - gate * leader_logit).item())
    true_logZ = float(
        torch.logsumexp(
            torch.tensor([leader_logit, -8.0 * math.cos(omega_hi * 99.0), -8.0 * math.cos(omega_hi * 99.0)]),
            dim=0,
        ).item()
    )
    assert pred_logZ == pytest.approx(0.980301, abs=1e-3)
    assert true_logZ == pytest.approx(8.692669, abs=1e-4)
    assert (true_logZ - pred_logZ) > 7.5


# ==============================================================================
# Fixture 4: Cheap duplicate pair simultaneous deletion (post-selection coverage)
# ==============================================================================
def test_fixture04_cheap_duplicate_pair_simultaneous_deletion() -> None:
    st = _make_state(layer_idx=0, H_kv=1, H_q=2, d_h=16, slot_cap=2, use_q4=False)
    st.base_win = 0
    st._ensure_stats(torch.device("cpu"))

    # 4 incoming tokens:
    #   tok 0 & 1: identical pair at +e_0 (d_min == 0 -> price == 0 -> BOTH deleted simultaneously!)
    #   tok 2: orthogonal at +e_2 (large d_min -> survives!)
    #   tok 3: orthogonal at +e_4 (large d_min -> survives!)
    K = torch.zeros((1, 1, 4, 16), dtype=torch.bfloat16)
    V = torch.zeros((1, 1, 4, 16), dtype=torch.bfloat16)
    K[0, 0, 0, 0] = 1.0
    K[0, 0, 1, 0] = 1.0
    K[0, 0, 2, 2] = 1.0
    K[0, 0, 3, 4] = 1.0
    V[0, 0, 0, 0] = 1.0
    V[0, 0, 1, 0] = 1.0
    V[0, 0, 2, 2] = 1.0
    V[0, 0, 3, 4] = 1.0

    st.local_k = K
    st.local_v = V
    st.local_score = torch.ones((1, 4), dtype=torch.float32)
    st.local_exp = torch.ones((1, 4), dtype=torch.int16)
    st.committed_pos = st.n_sink + 4
    st.fold_watermark = st.n_sink

    merge_events: list[tuple[list[int], list[int]]] = []
    st._diag_merge_hook = lambda disp_abs, surv_abs, _dn: merge_events.append(
        (disp_abs[0].tolist(), surv_abs[0].tolist())
    )
    st._evict_local_unified(target_local=0)

    # Both duplicates (positions n_sink+0 and n_sink+1) were deleted simultaneously and folded into distant survivors!
    assert len(merge_events) == 1
    disp_pos, surv_pos = merge_events[0]
    assert set(disp_pos) == {st.n_sink, st.n_sink + 1}
    assert all(p in (st.n_sink + 2, st.n_sink + 3) for p in surv_pos)
    # Count conservation still holds exactly: 4 total tokens across 2 survivors
    assert int(st.slot_n.sum().item()) == 4


# ==============================================================================
# Fixture 5: Donor shortlist containing ONLY singletons while n>=2 donor exists
# ==============================================================================
def test_fixture05_shortlist_all_singletons_exhaustive_fallback_succeeds() -> None:
    H_kv, M, d_h = 1, 10, 32
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    st._replay_shortlist_k = 4  # Shortlist checks only top-4 nearest non-victim slots!
    st.enable_lineage_audit(True)

    # Construct slot vectors so:
    # - Slots 0..5 are singletons (n=1), very close to target vector e_0 (high score so NOT chosen as victim)
    # - Slot 6 is a cheap singleton (n=1, score=0) far away -> chosen as victim, folds into slot 7 (singleton -> n=2? Wait:
    #   make victim slot 6 fold into slot 9 which is ALREADY far away so shortlist of 4 near e_0 contains ONLY singletons 0..3!)
    K = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    V = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    # Slots 0..5 near e_0 (first 6 nearest to target e_0)
    for i in range(6):
        K[0, i, 0] = 1.0
        K[0, i, 1] = 0.01 * (i + 1)
        V[0, i, 0] = 1.0
    # Slots 6..9 far away along e_2..e_5
    K[0, 6, 2] = 1.0
    V[0, 6, 2] = 1.0
    K[0, 7, 2] = 1.0
    K[0, 7, 3] = 0.05  # nearest neighbor to victim 6!
    V[0, 7, 2] = 1.0
    K[0, 8, 4] = 1.0
    V[0, 8, 4] = 1.0
    K[0, 9, 5] = 1.0  # distant eligible n=5 donor!
    V[0, 9, 5] = 1.0

    slot_n = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 5]], dtype=torch.int32)
    abs_pos = torch.arange(100, 100 + M, dtype=torch.int64).unsqueeze(0)
    # Pin slots 0..5 (singletons near e_0) and 7..9 so ONLY slot 6 is eligible victim;
    # victim 6 folds into slot 7 (near e_2), leaving top-4 nearest non-victims (0..3) ALL singletons!
    exp = torch.tensor([[-1, -1, -1, -1, -1, -1, 10, -1, -1, -1]], dtype=torch.int16)
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos, slot_exp=exp)
    # Seed oracle membership consistent with slot counts (slot 9 holds absent target pos 555!)
    st._oracle_slot_members = [[{100 + i} for i in range(M - 1)] + [{109, 555, 556, 557, 558}]]

    total_before = int(st.slot_n.sum().item())
    assert total_before == 14

    # Replay absent position 555 with key/value at e_0 -> top-4 nearest non-victims are singletons 0..3!
    k_rec = torch.zeros((1, H_kv, 1, d_h), dtype=torch.float32)
    v_rec = torch.zeros((1, H_kv, 1, d_h), dtype=torch.float32)
    k_rec[0, 0, 0, 0] = 1.0
    v_rec[0, 0, 0, 0] = 1.0
    st.apply_replay_kv(k_rec, v_rec, torch.tensor([555], dtype=torch.long))

    assert int(st.slot_n.sum().item()) == total_before
    assert bool((st.slot_n >= 1).all().item())
    stats = st.get_replay_invariant_stats()
    assert stats["replay_aborts"] == 0
    assert stats["replay_swaps_committed"] == 1
    assert stats["replay_exhaustive_fallbacks"] == 1
    # Verify lineage audit tracked the committed swap!
    audit = st.get_lineage_audit_summary()
    assert audit["total_committed_swaps"] == 1
    assert audit["events"][0]["used_exhaustive_fallback"] is True


# ==============================================================================
# Fixture 6: Layer-0 M0=416 with 256 resident n>1 split targets (A + P + 2S > M0)
# ==============================================================================
def test_fixture06_layer0_m416_256_resident_splits_truncates_cleanly() -> None:
    H_kv, M0, d_h = 2, 416, 64
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=4, d_h=d_h, slot_cap=M0, use_q4=False)

    torch.manual_seed(606)
    K = torch.randn((H_kv, M0, d_h), dtype=torch.float32)
    V = torch.randn((H_kv, M0, d_h), dtype=torch.float32)
    # First 256 slots have n=3 (resident multi-member split targets), remaining 160 have n=1
    slot_n = torch.ones((H_kv, M0), dtype=torch.int32)
    slot_n[:, :256] = 3
    abs_pos = torch.arange(100, 100 + M0, dtype=torch.int64).unsqueeze(0).expand(H_kv, M0).contiguous()
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos)

    before_sums = st.slot_n.to(torch.int64).sum(dim=-1).clone()
    before_k_sources = st.slot_k_bf16[:, :, :208, :].clone()

    # Request all 256 resident n>1 leaders! 2*256 = 512 > 416 -> must truncate to 208 splits (48 truncated/head)!
    req_pos = torch.arange(100, 100 + 256, dtype=torch.long)
    bogus_k = torch.full((1, H_kv, 256, d_h), 77.0, dtype=torch.float32)
    bogus_v = torch.full((1, H_kv, 256, d_h), -77.0, dtype=torch.float32)
    st.apply_replay_kv(bogus_k, bogus_v, req_pos)

    after_sums = st.slot_n.to(torch.int64).sum(dim=-1)
    assert torch.equal(after_sums, before_sums)
    assert bool((st.slot_n >= 1).all().item())
    stats = st.get_replay_invariant_stats()
    assert stats["replay_aborts"] == 0
    assert stats["replay_splits_committed"] == 208 * H_kv
    assert stats["replay_truncated"] == 48 * H_kv
    # The 208 accepted split sources MUST keep their original full-context KV (never overwritten by bogus_k!)
    assert torch.equal(st.slot_k_bf16[:, :, :208, :], before_k_sources)

    # Also test with pre-existing pins P=100: avail_unpinned=316 -> max 158 splits, 98 truncated!
    st2 = _make_state(layer_idx=0, H_kv=1, H_q=2, d_h=d_h, slot_cap=M0, use_q4=False)
    exp2 = torch.full((1, M0), 10, dtype=torch.int16)
    exp2[0, 316:] = -1  # 100 pre-existing pinned slots in the non-target region
    _populate_synthetic_slots(st2, K[:1], V[:1], slot_n[:1], abs_pos[:1], slot_exp=exp2)
    before2 = int(st2.slot_n.sum().item())
    st2.apply_replay_kv(bogus_k[:, :1], bogus_v[:, :1], req_pos)
    assert int(st2.slot_n.sum().item()) == before2
    assert bool((st2.slot_n >= 1).all().item())
    s2 = st2.get_replay_invariant_stats()
    assert s2["replay_splits_committed"] == 158
    assert s2["replay_truncated"] == 98
    assert s2["replay_aborts"] == 0


# ==============================================================================
# Fixture 7: Donor drops below count 2 partway through batch + split reservation
# ==============================================================================
def test_fixture07_donor_exhaustion_mid_batch_and_split_reservation() -> None:
    H_kv, M, d_h = 1, 8, 32
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    st._replay_shortlist_k = 2

    K = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    V = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    # Slot 0: n=2, sits right at e_0 (nearest to all 3 absent targets!)
    # Slot 1: n=2, sits right at e_0 + 0.01*e_1 (IS a resident split target in the SAME batch!)
    # Slot 2: n=4, sits far away at e_2 (must absorb decrements once slot 0 drops to 1, while slot 1 is reserved!)
    # Slots 3..7: cheap singletons (n=1) at e_3..e_7
    K[0, 0, 0] = 1.0
    V[0, 0, 0] = 1.0
    K[0, 1, 0] = 1.0
    K[0, 1, 1] = 0.01
    V[0, 1, 0] = 1.0
    K[0, 2, 2] = 1.0
    V[0, 2, 2] = 1.0
    # Place victim singletons 3..6 close to slot 2 so they fold into slot 2 (keeping slot 0 at n=2 and slot 1 at n=2!)
    for i in range(3, 7):
        K[0, i, 2] = 1.0
        K[0, i, i] = 0.05
        V[0, i, 2] = 1.0
    K[0, 7, 7] = 1.0
    V[0, 7, 7] = 1.0

    slot_n = torch.tensor([[2, 2, 4, 1, 1, 1, 1, 1]], dtype=torch.int32)
    abs_pos = torch.arange(200, 200 + M, dtype=torch.int64).unsqueeze(0)
    exp = torch.tensor([[-1, 10, -1, 10, 10, 10, 10, -1]], dtype=torch.int16)  # 0,2,7 pinned; 1 is split source -> victims MUST be 3,4,5,6!
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos, slot_exp=exp)
    total_before = int(st.slot_n.sum().item())
    orig_k_slot1 = st.slot_k_bf16[0, 0, 1].clone()

    # Batch: 3 absent targets near e_0 FIRST, then resident split target pos=201 (slot 1, n=2) LAST!
    k_rec = torch.zeros((1, H_kv, 4, d_h), dtype=torch.float32)
    v_rec = torch.zeros((1, H_kv, 4, d_h), dtype=torch.float32)
    k_rec[0, 0, :3, 0] = 1.0
    v_rec[0, 0, :3, 0] = 1.0
    k_rec[0, 0, 3, :] = 99.0  # bogus KV that must NOT overwrite split copy of slot 1!
    v_rec[0, 0, 3, :] = 99.0
    req_pos = torch.tensor([900, 901, 902, 201], dtype=torch.long)

    st.apply_replay_kv(k_rec, v_rec, req_pos)

    assert int(st.slot_n.sum().item()) == total_before
    assert bool((st.slot_n >= 1).all().item())
    stats = st.get_replay_invariant_stats()
    assert stats["replay_aborts"] == 0
    assert stats["replay_absent_committed"] == 3
    assert stats["replay_splits_committed"] == 1
    assert stats["replay_exhaustive_fallbacks"] >= 1
    # Slot 0 dropped from 2 -> 1 (not 0!), Slot 1 was reserved for its own split and dropped from 2 -> 1!
    assert int(st.slot_n[0, 0].item()) == 1
    assert int(st.slot_n[0, 1].item()) == 1
    assert torch.equal(st.slot_k_bf16[0, 0, 1], orig_k_slot1)


# ==============================================================================
# Fixture 8: Mixed per-head residency, duplicate tags after split, right-padding
# ==============================================================================
def test_fixture08_mixed_residency_duplicate_tags_and_masked_right_padding() -> None:
    # Part A: Mixed per-head residency + duplicate tags after splitting
    H_kv, M, d_h = 3, 8, 32
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=6, d_h=d_h, slot_cap=M, use_q4=False)
    torch.manual_seed(808)
    K = torch.randn((H_kv, M, d_h), dtype=torch.float32)
    V = torch.randn((H_kv, M, d_h), dtype=torch.float32)
    slot_n = torch.full((H_kv, M), 2, dtype=torch.int32)
    abs_pos = torch.arange(300, 300 + M, dtype=torch.int64).unsqueeze(0).repeat(H_kv, 1)
    # Position 300 has:
    #   Head 0: resident singleton (n=1)
    #   Head 1: resident multi-member leader (n=4)
    #   Head 2: ABSENT (replace pos 300 with 400)
    slot_n[0, 0] = 1
    slot_n[1, 0] = 4
    abs_pos[2, 0] = 400
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos)

    before_sums = st.slot_n.to(torch.int64).sum(dim=-1).clone()
    k_rec = torch.randn((1, H_kv, 1, d_h), dtype=torch.float32)
    v_rec = torch.randn((1, H_kv, 1, d_h), dtype=torch.float32)
    st.apply_replay_kv(k_rec, v_rec, torch.tensor([300], dtype=torch.long))

    assert torch.equal(st.slot_n.to(torch.int64).sum(dim=-1), before_sums)
    assert bool((st.slot_n >= 1).all().item())
    stats = st.get_replay_invariant_stats()
    assert stats["replay_singleton_pins"] == 1   # Head 0
    assert stats["replay_splits_committed"] == 1  # Head 1
    assert stats["replay_absent_committed"] == 1  # Head 2

    # Head 1 now has duplicate tag 300: one singleton (n=1, pinned) AND the residual multi-member slot (n=3)!
    # A second replay request for pos=300 MUST prefer the singleton (Atoms-Win!) and perform 0 new swaps!
    swaps_before_second = st._replay_swaps_committed
    st.apply_replay_kv(k_rec, v_rec, torch.tensor([300], dtype=torch.long))
    assert st._replay_swaps_committed == swaps_before_second
    assert torch.equal(st.slot_n.to(torch.int64).sum(dim=-1), before_sums)

    # Part B: Batched multi-span replay with masked right-padding matches unpadded single-span capture bit-for-bit!
    st_unpad = _make_state(layer_idx=1, H_kv=2, H_q=4, d_h=32, slot_cap=16, use_q4=True)
    st_pad = _make_state(layer_idx=1, H_kv=2, H_q=4, d_h=32, slot_cap=16, use_q4=True)
    torch.manual_seed(809)
    sink_k = torch.randn((1, 2, 4, 32), dtype=torch.bfloat16)
    sink_v = torch.randn((1, 2, 4, 32), dtype=torch.bfloat16)
    st_unpad.sink_k, st_unpad.sink_v = sink_k.clone(), sink_v.clone()
    st_pad.sink_k, st_pad.sink_v = sink_k.clone(), sink_v.clone()

    # Capture k_rec/v_rec passed into apply_replay_kv for both
    cap_unpad: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    cap_pad: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    st_unpad.apply_replay_kv = lambda kr, vr, pr: cap_unpad.append((kr.clone(), vr.clone(), pr.clone()))  # type: ignore[method-assign]
    st_pad.apply_replay_kv = lambda kr, vr, pr: cap_pad.append((kr.clone(), vr.clone(), pr.clone()))  # type: ignore[method-assign]

    # Span 0: warm=2, target=3 (len=5); Span 1: warm=2, target=6 (len=8)
    q0 = torch.randn((1, 4, 5, 32), dtype=torch.bfloat16)
    k0 = torch.randn((1, 2, 5, 32), dtype=torch.bfloat16)
    v0 = torch.randn((1, 2, 5, 32), dtype=torch.bfloat16)
    p0 = torch.arange(50, 55, dtype=torch.long)

    q1 = torch.randn((1, 4, 8, 32), dtype=torch.bfloat16)
    k1 = torch.randn((1, 2, 8, 32), dtype=torch.bfloat16)
    v1 = torch.randn((1, 2, 8, 32), dtype=torch.bfloat16)
    p1 = torch.arange(200, 208, dtype=torch.long)

    out0_u = st_unpad.forward_replay_capture(q0, k0, v0, warm_len=2, scaling=1.0 / math.sqrt(32), sdpa_fn=_sdpa_eager, attn_module=nn.Identity(), pos_ids=p0)
    out1_u = st_unpad.forward_replay_capture(q1, k1, v1, warm_len=2, scaling=1.0 / math.sqrt(32), sdpa_fn=_sdpa_eager, attn_module=nn.Identity(), pos_ids=p1)

    # Right-pad span 0 with large garbage values at indices 5..7! Causal mask + valid_rec_mask must completely isolate them!
    q_b = torch.zeros((2, 4, 8, 32), dtype=torch.bfloat16)
    k_b = torch.zeros((2, 2, 8, 32), dtype=torch.bfloat16)
    v_b = torch.zeros((2, 2, 8, 32), dtype=torch.bfloat16)
    q_b[0, :, :5], k_b[0, :, :5], v_b[0, :, :5] = q0[0], k0[0], v0[0]
    q_b[0, :, 5:], k_b[0, :, 5:], v_b[0, :, 5:] = 999.0, 999.0, 999.0  # hostile right-padding!
    q_b[1], k_b[1], v_b[1] = q1[0], k1[0], v1[0]
    p_b = torch.stack([torch.arange(50, 58, dtype=torch.long), p1], dim=0)
    vmask = torch.zeros((2, 8), dtype=torch.bool)
    vmask[0, 2:5] = True
    vmask[1, 2:8] = True

    out_b = st_pad.forward_replay_capture(
        q_b, k_b, v_b, warm_len=0, scaling=1.0 / math.sqrt(32), sdpa_fn=_sdpa_eager, attn_module=nn.Identity(), pos_ids=p_b, valid_rec_mask=vmask
    )

    assert torch.equal(out_b[0, :5], out0_u[0])
    assert torch.equal(out_b[1, :8], out1_u[0])
    k_u = torch.cat([cap_unpad[0][0], cap_unpad[1][0]], dim=2)
    v_u = torch.cat([cap_unpad[0][1], cap_unpad[1][1]], dim=2)
    p_u = torch.cat([cap_unpad[0][2], cap_unpad[1][2]], dim=0)
    assert torch.equal(cap_pad[0][0], k_u)
    assert torch.equal(cap_pad[0][1], v_u)
    assert torch.equal(cap_pad[0][2], p_u)


# ==============================================================================
# Fixture 9: Zero-energy blocks, FP16-limit energy, int16 wrap/sat, pin safety, ties
# ==============================================================================
def test_fixture09_numerical_extremes_int16_wrap_pin_safety_and_ties() -> None:
    H_kv, H_q, d_h = 2, 4, 64
    # 1. Zero-energy blocks produce finite joint features and finite attention outputs
    K_zero = torch.zeros((H_kv, 6, d_h), dtype=torch.float32)
    V_zero = torch.zeros((H_kv, 6, d_h), dtype=torch.float32)
    U_zero = c2_build_joint_features(K_zero, V_zero, torch.ones((H_kv, d_h)), torch.ones((H_kv,)), n_coh=16)
    assert torch.isfinite(U_zero).all()

    # 2. High energy near FP16 max (65000.0) produces finite Bessel & FW cumulant with zero NaN/Inf
    q_hi = torch.full((H_kv, 2, 4, d_h), 50.0, dtype=torch.float32)
    r2_hi = torch.full((H_kv, 6, 4), 65000.0, dtype=torch.float32)
    p_sh = torch.full((H_kv, d_h // 2), 1.0 / (d_h // 8), dtype=torch.float32)
    psi_hi, hoeff_hi = c2_bessel_psi_4band(q_hi, r2_hi, p_sh, r_is_r2=True)
    psi_cap = torch.minimum(psi_hi, hoeff_hi).clamp(min=0.0, max=6.0)
    fw_hi = c2_quenched_fw_cumulant(psi_cap, torch.full((H_kv, 1, 1, 6), 100.0))
    assert torch.isfinite(psi_hi).all() and torch.isfinite(fw_hi).all()

    # 3. int16 wrap/saturation on position tags, spread, and exposure (plus pin encoding!)
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=H_q, d_h=d_h, slot_cap=8, use_q4=False)
    for ref_pos, p_abs in [(40000, 32767), (40000, 32768), (70000, 65535), (70000, 65536), (70000, 69999)]:
        t16 = st._pos_to_tag16(torch.tensor([p_abs], dtype=torch.int64))
        rec = int(st._tag16_to_abs_pos(t16, ref_pos=ref_pos).item())
        assert rec == p_abs, f"Tag16 roundtrip failed at ref={ref_pos}, p={p_abs}: got {rec}"

    # Verify exposure saturation at 32766 and pin decoding (-1 - e) never distorts mean_rho!
    K_eq = torch.ones((H_kv, 8, d_h), dtype=torch.float32)
    V_eq = torch.ones((H_kv, 8, d_h), dtype=torch.float32)
    # Give every slot identical score=10.0 and exposure=10, except slot 0 is PINNED with exp=-11 (abs exposure 10!)
    exp_pin = torch.full((H_kv, 8), 10, dtype=torch.int16)
    exp_pin[:, 0] = -11  # -1 - 10 => decoded abs exposure MUST be 10, identical to unpinned!
    exp_unpin = torch.full((H_kv, 8), 10, dtype=torch.int16)
    scores = torch.full((H_kv, 8), 10.0, dtype=torch.float32)
    # Decode formula used in both _evict_local_unified and apply_replay_kv:
    for exp_t in (exp_pin, exp_unpin):
        is_p = exp_t < 0
        e_abs = torch.where(is_p, (-1 - exp_t), exp_t).to(torch.float32).clamp(min=1.0)
        rho = scores / e_abs
        assert torch.allclose(rho, torch.ones_like(rho))
        assert torch.allclose(rho.mean(dim=-1), torch.ones((H_kv,)))

    # 4. Exposure saturation clamp at 32766 during forward_attention (never wraps negative to falsely pin!)
    _populate_synthetic_slots(
        st,
        K_eq,
        V_eq,
        torch.full((H_kv, 8), 2, dtype=torch.int32),
        torch.arange(100, 108, dtype=torch.int64).unsqueeze(0).expand(H_kv, 8),
        slot_exp=torch.full((H_kv, 8), 32760, dtype=torch.int16),
    )
    q_s = torch.randn((1, H_q, 16, d_h), dtype=torch.bfloat16)
    k_s = torch.randn((1, H_kv, 16, d_h), dtype=torch.bfloat16)
    v_s = torch.randn((1, H_kv, 16, d_h), dtype=torch.bfloat16)
    out = st.forward_attention(q_s, k_s, v_s, None, None, torch.arange(4096, 4112), 1.0 / math.sqrt(d_h), _sdpa_eager, nn.Identity(), None)
    assert torch.isfinite(out).all()
    assert bool((st.slot_exp >= 0).all().item()) and int(st.slot_exp.max().item()) == 32766

    # 5. Equal-distance / equal-price ties are 100% deterministic across repeated runs!
    def _run_tie() -> tuple[list[int], list[int]]:
        s = _make_state(layer_idx=0, H_kv=1, H_q=2, d_h=16, slot_cap=6, use_q4=False)
        Kt = torch.ones((1, 6, 16), dtype=torch.float32)  # ALL identical vectors -> exact 0 ties everywhere!
        Vt = torch.ones((1, 6, 16), dtype=torch.float32)
        _populate_synthetic_slots(
            s, Kt, Vt, torch.tensor([[2, 2, 2, 2, 2, 2]], dtype=torch.int32), torch.arange(100, 106).unsqueeze(0)
        )
        s.apply_replay_kv(torch.ones((1, 1, 2, 16)), torch.ones((1, 1, 2, 16)), torch.tensor([500, 501], dtype=torch.long))
        return s.slot_n[0].tolist(), s.slot_pos_tag[0].tolist()

    r1 = _run_tie()
    r2 = _run_tie()
    assert r1 == r2
    assert sum(r1[0]) == 12


# ==============================================================================
# Fixture 10: No-query prefix invariance & frozen-calibration post-document check
# ==============================================================================
def test_fixture10_no_query_prefix_invariance_and_frozen_calibration() -> None:
    torch.manual_seed(1010)
    mcfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    model = Qwen2ForCausalLM(mcfg).eval()
    cfg = FoldPolicyConfig(method="cf2_c2c_calibrated", target_budget_tokens=160, strict_byte_match=True, alpha=1.0)

    doc_ids = torch.randint(12, 240, (1, 320), dtype=torch.long)
    q_a = torch.randint(12, 240, (1, 24), dtype=torch.long)
    q_b = torch.randint(12, 240, (1, 24), dtype=torch.long)

    def _capture_post_doc(query_ids: torch.Tensor) -> tuple[list[dict[str, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
        snap_post_doc: list[dict[str, torch.Tensor]] = []
        calib_after_q: list[tuple[torch.Tensor, torch.Tensor]] = []
        with ContextFoldingRunner(model, None, cfg) as runner:
            orig_on_doc_end = [st.on_doc_end for st in runner.layer_states]

            def _wrap_doc_end(idx: int, fn):
                def _wrapped():
                    fn()
                    st = runner.layer_states[idx]
                    assert isinstance(st, CF2Cycle2UnifiedLayerState)
                    d: dict[str, torch.Tensor] = {
                        "slot_n": st.slot_n.clone(),
                        "slot_pos_tag": st.slot_pos_tag.clone(),
                        "beta_h": st.beta_h.clone(),
                        "kappa_h": st.kappa_h.clone(),
                    }
                    if st.slot_k_q4 is not None:
                        d["k"] = st.slot_k_q4.clone()
                    elif st.slot_k_bf16 is not None:
                        d["k"] = st.slot_k_bf16.clone()
                    snap_post_doc.append(d)
                return _wrapped

            for idx, (st, fn) in enumerate(zip(runner.layer_states, orig_on_doc_end)):
                st.on_doc_end = _wrap_doc_end(idx, fn)  # type: ignore[method-assign]

            _ = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=12, chunk_size=128)
            for st in runner.layer_states:
                assert isinstance(st, CF2Cycle2UnifiedLayerState)
                assert st._doc_ended is True
                calib_after_q.append((st.beta_h.clone(), st.kappa_h.clone()))
        return snap_post_doc, calib_after_q

    snap_a, cal_a = _capture_post_doc(q_a)
    snap_b, cal_b = _capture_post_doc(q_b)

    assert len(snap_a) == len(snap_b) == 2
    for l_idx in range(2):
        # 1. Strictly query-blind post-doc state: identical regardless of q_a vs q_b!
        for k_name in snap_a[l_idx]:
            assert torch.equal(snap_a[l_idx][k_name], snap_b[l_idx][k_name]), f"Prefix leak in layer {l_idx} {k_name}"
        # 2. Calibration strictly frozen after on_doc_end(): beta_h and kappa_h never move during query or decode!
        assert torch.equal(snap_a[l_idx]["beta_h"], cal_a[l_idx][0])
        assert torch.equal(snap_a[l_idx]["kappa_h"], cal_a[l_idx][1])
        assert torch.equal(snap_b[l_idx]["beta_h"], cal_b[l_idx][0])
        assert torch.equal(snap_b[l_idx]["kappa_h"], cal_b[l_idx][1])


# ==============================================================================
# Rule-12 Mutation Proofs: proving feasibility guard & donor fallback catch bugs!
# ==============================================================================
def test_rule12_mutation_bypassing_feasibility_guard_fails_assertion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule-12: Removing the A + P + 2S <= M_slot feasibility truncation MUST trigger AssertionError on M0=416, S=256."""
    H_kv, M0, d_h = 1, 416, 32
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M0, use_q4=False)
    torch.manual_seed(1201)
    K = torch.randn((H_kv, M0, d_h), dtype=torch.float32)
    V = torch.randn((H_kv, M0, d_h), dtype=torch.float32)
    slot_n = torch.ones((H_kv, M0), dtype=torch.int32)
    slot_n[:, :256] = 3
    abs_pos = torch.arange(100, 100 + M0, dtype=torch.int64).unsqueeze(0)
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos)

    # Mutate feasibility guard to accept ALL 256 splits blindly (broken old behavior!)
    monkeypatch.setattr(
        st,
        "_plan_feasible_replay_candidates",
        lambda raw, pinned, cur_n: (list(raw), {l for _, l in raw if l is not None}, 0),
    )

    with pytest.raises(AssertionError, match="victim feasibility violated"):
        st.apply_replay_kv(
            torch.randn((1, H_kv, 256, d_h)),
            torch.randn((1, H_kv, 256, d_h)),
            torch.arange(100, 356, dtype=torch.long),
        )


def test_rule12_mutation_disabling_exhaustive_fallback_triggers_clean_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule-12: Disabling exhaustive donor fallback on Fixture 5 MUST trigger atomic abort while STILL conserving counts."""
    H_kv, M, d_h = 1, 10, 32
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    st._replay_shortlist_k = 4

    K = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    V = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    for i in range(6):
        K[0, i, 0] = 1.0
        K[0, i, 1] = 0.01 * (i + 1)
        V[0, i, 0] = 1.0
    K[0, 6, 2] = 1.0
    V[0, 6, 2] = 1.0
    K[0, 7, 2] = 1.0
    K[0, 7, 3] = 0.05
    V[0, 7, 2] = 1.0
    K[0, 8, 4] = 1.0
    V[0, 8, 4] = 1.0
    K[0, 9, 5] = 1.0
    V[0, 9, 5] = 1.0

    slot_n = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 5]], dtype=torch.int32)
    abs_pos = torch.arange(100, 100 + M, dtype=torch.int64).unsqueeze(0)
    exp = torch.tensor([[-1, -1, -1, -1, -1, -1, 10, -1, -1, -1]], dtype=torch.int16)
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos, slot_exp=exp)
    pre_n = st.slot_n.clone()
    pre_k = st.slot_k_bf16.clone()

    # Disable exhaustive fallback -> shortlist has only singletons -> MUST abort atomically without corrupting counts!
    monkeypatch.setattr(st, "_find_exhaustive_replay_donor", lambda *args, **kwargs: None)

    k_rec = torch.zeros((1, H_kv, 1, d_h), dtype=torch.float32)
    v_rec = torch.zeros((1, H_kv, 1, d_h), dtype=torch.float32)
    k_rec[0, 0, 0, 0] = 1.0
    v_rec[0, 0, 0, 0] = 1.0
    st.apply_replay_kv(k_rec, v_rec, torch.tensor([555], dtype=torch.long))

    assert torch.equal(st.slot_n, pre_n), "Aborted swap must leave slot_n completely untouched!"
    assert torch.equal(st.slot_k_bf16, pre_k), "Aborted swap must leave slot KV completely untouched!"
    stats = st.get_replay_invariant_stats()
    assert stats["replay_aborts"] == 1
    assert stats["replay_swaps_committed"] == 0


# ==============================================================================
# Post-Commit Oracle Lineage Audit through Compactions + Victim Folds + Decrements
# ==============================================================================
def test_post_commit_oracle_lineage_tracks_victim_fold_transfers() -> None:
    """Verify track_lineage_audit updates oracle membership through victim transfers AND detects real mismatches."""
    H_kv, M, d_h = 1, 6, 16
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    st.enable_lineage_audit(True)

    K = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    V = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    for i in range(M):
        K[0, i, i] = 1.0
        V[0, i, i] = 1.0
    # Make slot 0 (victim) very close to slot 1 so victim 0 folds into slot 1!
    K[0, 0, 1] = 0.99
    K[0, 0, 0] = 0.05
    V[0, 0, 1] = 1.0
    V[0, 0, 0] = 0.0

    slot_n = torch.tensor([[2, 2, 2, 1, 1, 1]], dtype=torch.int32)
    abs_pos = torch.arange(100, 100 + M, dtype=torch.int64).unsqueeze(0)
    scores = torch.tensor([[0.0, 100.0, 100.0, 100.0, 100.0, 100.0]])  # slot 0 is guaranteed victim
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos, slot_score=scores)

    # True oracle membership: absent target pos=777 originally lived in VICTIM slot 0!
    # When slot 0 folds into slot 1, pos=777 moves into slot 1!
    # Meanwhile we make the re-encoded target vector sit closest to slot 2 -> deliberate donor mismatch (slot 2 vs oracle slot 1)!
    st._oracle_slot_members = [[{100, 777}, {101, 778}, {102, 779}, {103}, {104}, {105}]]

    k_rec = torch.zeros((1, H_kv, 1, d_h), dtype=torch.float32)
    v_rec = torch.zeros((1, H_kv, 1, d_h), dtype=torch.float32)
    k_rec[0, 0, 0, 2] = 1.0  # closest to slot 2!
    v_rec[0, 0, 0, 2] = 1.0
    st.apply_replay_kv(k_rec, v_rec, torch.tensor([777], dtype=torch.long))

    audit = st.get_lineage_audit_summary()
    assert audit["total_committed_swaps"] == 1
    ev = audit["events"][0]
    assert ev["mode"] == "absent"
    assert ev["victim_slot"] == 0
    assert ev["donor_slot"] == 2
    assert ev["oracle_donor_slot"] == 1  # Followed victim fold 0 -> 1!
    assert ev["donor_match"] is False
    assert audit["donor_mismatches"] == 1
    assert int(st.slot_n.sum().item()) == 9


# ==============================================================================
# P1-1 Regressions: No +inf Sentinel Collision Under FP32 Overflow or Non-Finite Scores
# ==============================================================================
def test_p1_1_fp32_score_overflow_preserves_pins_and_split_sources() -> None:
    """Reproduce exact slot_score=1e38 FP32 overflow probe: pinned slots and split sources MUST survive 100%."""
    H_kv, M, d_h = 1, 3, 16
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    k = torch.zeros((H_kv, M, d_h), dtype=torch.float32)
    k[0, :, 0] = 1.0
    v = torch.zeros_like(k)
    v[0, :, 0] = torch.tensor([0.0, 3.0, 9.0])
    pos = torch.tensor([[100, 101, 102]], dtype=torch.int64)
    # Slot 0 is PINNED (exp=-1); slots 1 & 2 are unpinned with 1e38 score (overflows FP32 base_price to +inf!)
    _populate_synthetic_slots(
        st,
        k,
        v,
        torch.tensor([[2, 2, 2]], dtype=torch.int32),
        pos,
        slot_exp=torch.tensor([[-1, 1, 1]], dtype=torch.int16),
        slot_score=torch.full((H_kv, M), 1e38, dtype=torch.float32),
    )
    pin_tag_before = int(st.slot_pos_tag[0, 0].item())
    pin_k_before = st.slot_k_bf16[0, 0, 0].clone()
    pin_v_before = st.slot_v_bf16[0, 0, 0].clone()

    st.apply_replay_kv(k[:, :1].unsqueeze(0), v[:, :1].unsqueeze(0), torch.tensor([555], dtype=torch.long))

    # Pinned slot 0 MUST be completely intact (never evicted by +inf sentinel collision!)
    assert int(st.slot_pos_tag[0, 0].item()) == pin_tag_before
    assert int(st.slot_exp[0, 0].item()) < 0
    assert torch.equal(st.slot_k_bf16[0, 0, 0], pin_k_before)
    assert torch.equal(st.slot_v_bf16[0, 0, 0], pin_v_before)
    # New token 555 must land in slot 1 or 2, preserving exact total count = 6!
    abs_after = st._tag16_to_abs_pos(st.slot_pos_tag, st.committed_pos)[0].tolist()
    assert abs_after[0] == 100
    assert 555 in abs_after[1:]
    assert int(st.slot_n.sum().item()) == 6
    assert bool((st.slot_n >= 1).all().item())

    # Also verify resident split source survives 100% under slot_score=1e38!
    st_split = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    _populate_synthetic_slots(
        st_split,
        k,
        v,
        torch.tensor([[3, 2, 2]], dtype=torch.int32),
        pos,
        slot_exp=torch.tensor([[1, 1, 1]], dtype=torch.int16),
        slot_score=torch.full((H_kv, M), 1e38, dtype=torch.float32),
    )
    src_k_before = st_split.slot_k_bf16[0, 0, 0].clone()
    src_v_before = st_split.slot_v_bf16[0, 0, 0].clone()
    bogus = torch.full((1, H_kv, 1, d_h), 77.0, dtype=torch.float32)
    st_split.apply_replay_kv(bogus, bogus, torch.tensor([100], dtype=torch.long))
    assert torch.equal(st_split.slot_k_bf16[0, 0, 0], src_k_before)
    assert torch.equal(st_split.slot_v_bf16[0, 0, 0], src_v_before)
    assert int(st_split.slot_n.sum().item()) == 7
    assert bool((st_split.slot_n >= 1).all().item())
    assert st_split.get_replay_invariant_stats()["replay_splits_committed"] == 1


def test_p1_1_nonfinite_scores_abort_cleanly_without_touching_protected_slots() -> None:
    """Rule-12: Explicit +inf or NaN eligible prices MUST abort cleanly before writing, preserving pins & counts."""
    H_kv, M, d_h = 1, 3, 16
    for bad_val in (float("inf"), float("nan")):
        st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
        k = torch.ones((H_kv, M, d_h), dtype=torch.float32)
        v = torch.ones((H_kv, M, d_h), dtype=torch.float32)
        v[0, 1, 0] = 2.0
        v[0, 2, 0] = 3.0
        pos = torch.tensor([[100, 101, 102]], dtype=torch.int64)
        _populate_synthetic_slots(
            st,
            k,
            v,
            torch.tensor([[2, 2, 2]], dtype=torch.int32),
            pos,
            slot_exp=torch.tensor([[-1, 1, 1]], dtype=torch.int16),
            slot_score=torch.full((H_kv, M), bad_val, dtype=torch.float32),
        )
        pre_n = st.slot_n.clone()
        pre_exp = st.slot_exp.clone()
        pre_tag = st.slot_pos_tag.clone()
        pre_k = st.slot_k_bf16.clone()

        st.apply_replay_kv(k[:, :1].unsqueeze(0), v[:, :1].unsqueeze(0), torch.tensor([555], dtype=torch.long))

        assert torch.equal(st.slot_n, pre_n)
        assert torch.equal(st.slot_exp, pre_exp)
        assert torch.equal(st.slot_pos_tag, pre_tag)
        assert torch.equal(st.slot_k_bf16, pre_k)
        stats = st.get_replay_invariant_stats()
        assert stats["replay_swaps_committed"] == 0
        assert stats["replay_aborts"] == 1


# ==============================================================================
# P1-2 Regressions: Staged Pin Transaction Abort Boundary & Router Priority on Truncation
# ==============================================================================
def test_p1_2_infeasible_and_aborted_mixed_batches_leave_slot_exp_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """When zero swaps commit in a mixed singleton+swap batch, slot_exp MUST stay 100% bit-identical (no 1 -> -2 leak!)."""
    H_kv, d_h = 1, 16
    # Case A: exact 2-slot infeasible batch (slot 0 singleton exp=1, slot 1 pinned exp=-1, req=[100, 555])
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=2, use_q4=False)
    k2 = torch.ones((H_kv, 2, d_h), dtype=torch.float32)
    _populate_synthetic_slots(
        st,
        k2,
        k2,
        torch.tensor([[1, 1]], dtype=torch.int32),
        torch.tensor([[100, 101]], dtype=torch.int64),
        slot_exp=torch.tensor([[1, -1]], dtype=torch.int16),
    )
    pre_exp = st.slot_exp.clone()
    pre_n = st.slot_n.clone()
    st.apply_replay_kv(k2.unsqueeze(0), k2.unsqueeze(0), torch.tensor([100, 555], dtype=torch.long))
    assert torch.equal(st.slot_exp, pre_exp), f"Infeasible batch leaked pin mutation: {pre_exp.tolist()} -> {st.slot_exp.tolist()}"
    assert torch.equal(st.slot_n, pre_n)
    assert st.get_replay_invariant_stats()["replay_swaps_committed"] == 0
    assert st.get_replay_invariant_stats()["replay_singleton_pins"] == 0

    # Case B: Mixed singleton+absent batch where feasibility passes, but swap ABORTS on zero eligible donors ->
    # staged singleton pin MUST ALSO roll back cleanly!
    st2 = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=4, use_q4=False)
    st2._replay_shortlist_k = 1
    k4 = torch.zeros((H_kv, 4, d_h), dtype=torch.float32)
    for i in range(4):
        k4[0, i, i] = 1.0
    _populate_synthetic_slots(
        st2,
        k4,
        k4,
        torch.tensor([[1, 1, 1, 5]], dtype=torch.int32),
        torch.tensor([[100, 101, 102, 103]], dtype=torch.int64),
        slot_exp=torch.tensor([[1, 10, -1, -1]], dtype=torch.int16),  # slot 0 singleton (exp=1), slot 1 unpinned victim
    )
    # Disable exhaustive fallback so absent target near slot 0 (shortlist=[slot 0], n=1) aborts!
    monkeypatch.setattr(st2, "_find_exhaustive_replay_donor", lambda *args, **kwargs: None)
    pre_exp2 = st2.slot_exp.clone()
    k_req = torch.zeros((1, H_kv, 2, d_h), dtype=torch.float32)
    k_req[0, 0, 0, 0] = 1.0  # pos 100 (resident singleton)
    k_req[0, 0, 1, 0] = 1.0  # pos 555 (absent, nearest survivor is slot 0 with n=1!)
    # Make slot 1 (victim) closest to slot 2 so slot 0 remains n=1 after victim fold!
    k4_mod = k4.clone()
    k4_mod[0, 1, 2] = 0.99
    _populate_synthetic_slots(
        st2,
        k4_mod,
        k4_mod,
        torch.tensor([[1, 1, 1, 5]], dtype=torch.int32),
        torch.tensor([[100, 101, 102, 103]], dtype=torch.int64),
        slot_exp=torch.tensor([[1, 10, -1, -1]], dtype=torch.int16),
    )
    pre_exp2 = st2.slot_exp.clone()
    st2.apply_replay_kv(k_req, k_req, torch.tensor([100, 555], dtype=torch.long))
    assert torch.equal(st2.slot_exp, pre_exp2), f"Aborted swap batch leaked pin mutation: {pre_exp2.tolist()} -> {st2.slot_exp.tolist()}"
    assert st2.get_replay_invariant_stats()["replay_swaps_committed"] == 0
    assert st2.get_replay_invariant_stats()["replay_aborts"] == 1
    assert st2.get_replay_invariant_stats()["replay_singleton_pins"] == 0


def test_p1_2_truncation_preserves_later_higher_priority_span() -> None:
    """Feasibility truncation MUST keep a higher-priority span occurring LATER in the document over an earlier lower-priority span."""
    from src.math_core import route_csr_spans

    # Part A: Unit-level apply_replay_kv with chronological rec_pos_ids + separate priority_map
    H_kv, M, d_h = 1, 6, 16
    st = _make_state(layer_idx=0, H_kv=H_kv, H_q=2, d_h=d_h, slot_cap=M, use_q4=False)
    torch.manual_seed(1202)
    K = torch.randn((H_kv, M, d_h), dtype=torch.float32)
    V = torch.randn((H_kv, M, d_h), dtype=torch.float32)
    # 4 pre-existing pins -> only 2 unpinned slots available -> max 2 absent swaps!
    slot_n = torch.full((H_kv, M), 3, dtype=torch.int32)
    abs_pos = torch.arange(100, 100 + M, dtype=torch.int64).unsqueeze(0)
    exp = torch.tensor([[-1, -1, -1, -1, 10, 10]], dtype=torch.int16)
    _populate_synthetic_slots(st, K, V, slot_n, abs_pos, slot_exp=exp)

    # Chronological capture order: earlier span [200, 201] (LOW priority) BEFORE later span [800, 801] (HIGH priority)!
    rec_pos = torch.tensor([200, 201, 800, 801], dtype=torch.long)
    prio_map = {800: 0, 801: 1, 200: 2, 201: 3}
    k_rec = torch.randn((1, H_kv, 4, d_h), dtype=torch.float32)
    v_rec = torch.randn((1, H_kv, 4, d_h), dtype=torch.float32)

    st.apply_replay_kv(k_rec, v_rec, rec_pos, priority_map=prio_map)

    abs_after = set(st._tag16_to_abs_pos(st.slot_pos_tag, st.committed_pos)[0].tolist())
    assert {800, 801}.issubset(abs_after), f"Higher-priority later span [800,801] was dropped! Got {sorted(abs_after)}"
    assert 200 not in abs_after and 201 not in abs_after, f"Lower-priority earlier span survived over higher-priority! Got {sorted(abs_after)}"
    stats = st.get_replay_invariant_stats()
    assert stats["replay_swaps_committed"] == 2
    assert stats["replay_truncated"] == 2

    # Part B: Router-level route_csr_spans emits priority_spans placing a later higher-density gram BEFORE an earlier lower-density gram!
    # Build synthetic tape (no tokenizer):
    # - Earlier in doc (pos 10..22): token 500 appears 2x on separate lines -> lower density
    # - Later in doc (pos 120..124): rare 2-gram (701, 702) appears once on short line -> MUCH higher density!
    tape = np.arange(1000, 1180, dtype=np.int32)
    tape[10] = 500
    tape[30] = 500
    tape[120] = 701
    tape[121] = 702
    query = np.array([500, 701, 702], dtype=np.int32)
    spans, info = route_csr_spans(tape, query, budget_tokens=180, tokenizer=None)
    assert spans, "Expected CSR to admit both spans"
    prio_spans = info["priority_spans"]
    assert prio_spans, "Expected priority_spans in route_info"
    # First priority span MUST cover the later high-density 2-gram at pos 120..121 (NOT pos 10!)
    p0_a, p0_b = prio_spans[0]
    assert p0_a <= 120 < p0_b and p0_a <= 121 < p0_b, (
        f"Expected higher-priority later gram (120,121) first in priority_spans, got {prio_spans}"
    )
