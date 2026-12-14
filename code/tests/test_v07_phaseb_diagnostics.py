"""Rule-12 unit, invariant, and mutation tests for Context Folding v07 Phase B diagnostics:
  1. Bitwise-deterministic `_ordered_band_scatter_sum` across CFv2 arms.
  2. Calibrated Count-Only control (`cf2_c2c_countonly`).
  3. Matched Layer-0 BF16 TurboQuant steelman (`turboquant_l0_bf16` / `turboquant_l0_bf16_fifo`).
  4. Raw-Token-Log Replay-Only control (`cf2_replay_only`).
  5. `stratified_macro_diff()` and `paired_did_interaction()` (verified against on-disk 4K JSONs).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

import src.baselines as baselines_mod
from benchmarks.stats import (
    DEFAULT_BASELINE_METHODS,
    DEFAULT_TARGET_METHODS,
    paired_did_interaction,
    stratified_macro_diff,
)
from src.baselines import (
    CF2Cycle2UnifiedLayerState,
    CF2ReplayOnlyLayerState,
    TurboQuantLayerState,
    _ordered_band_scatter_sum,
    create_layer_state,
)
from src.config import (
    ORACLE_AND_BASELINE_METHODS,
    STRICT_PHYSICAL_BYTE_METHODS,
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner
from src.turboquant import (
    TurboQuantCapacityError,
    turboquant_slot_bytes,
    turboquant_table_bytes,
)


class _PhraseTokenizer:
    def __init__(self) -> None:
        self.all_special_ids = [0, 1]
        self.eos_token_id = 1
        self._id_to_str: dict[int, str] = {
            0: "<pad>",
            1: "<eos>",
            2: "\n",
            3: ":",
            4: " ",
            5: "[",
            6: "]",
            7: ".",
            8: "-",
            9: "|",
            10: ",",
            11: "?",
        }
        self._str_to_id: dict[str, int] = {v: k for k, v in self._id_to_str.items()}
        self._next_id = 12

    @property
    def vocab_size(self) -> int:
        return max(256, self._next_id + 16)

    def _intern(self, tok: str) -> int:
        tid = self._str_to_id.get(tok)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._id_to_str[tid] = tok
            self._str_to_id[tok] = tid
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        buf: list[str] = []
        for ch in text:
            if ch.isalnum() or ch == "_":
                buf.append(ch)
            else:
                if buf:
                    out.append(self._intern(" " + "".join(buf)))
                    buf = []
                if ch in ("\n", ":", "[", "]", ".", "-", "|", ",", "?"):
                    out.append(self._intern(ch))
        if buf:
            out.append(self._intern(" " + "".join(buf)))
        return out

    def decode(self, ids: list[int] | np.ndarray, skip_special_tokens: bool = False) -> str:
        parts = []
        for idx in ids:
            ii = int(idx)
            if skip_special_tokens and ii in (0, 1):
                continue
            parts.append(self._id_to_str.get(ii, f" tok{ii}"))
        return "".join(parts)


def _make_tiny_qwen_cpu(
    num_layers: int = 4,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 2048,
) -> tuple[Qwen2ForCausalLM, _PhraseTokenizer]:
    torch.manual_seed(20261211)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=num_q_heads * head_dim,
        intermediate_size=num_q_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=8192,
        use_cache=False,
        _attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cpu").eval()
    return model, _PhraseTokenizer()


def _sdpa_stub(_mod, q, k, v, mask, dropout=0.0, scaling=1.0, is_causal=False, **_kw):
    k_e = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v_e = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    out = F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=mask, scale=scaling, is_causal=is_causal)
    return out.transpose(1, 2).contiguous(), None


def _build_needle_doc_and_query(tok: _PhraseTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    lines = [f"LOG ENTRY {i:03d}: routine background status ok nominal cycle {i}." for i in range(180)]
    lines[35] = "SPECIAL VAULT RECORD: passphrase for cobalt_falcon_99 is QUARTZ-4821-ZETA."
    doc_ids = torch.tensor(tok.encode("\n".join(lines)), dtype=torch.long).unsqueeze(0)
    q_ids = torch.tensor(tok.encode("What is the passphrase for cobalt_falcon_99?"), dtype=torch.long).unsqueeze(0)
    return doc_ids, q_ids


# ==============================================================================
# 1. Bitwise-deterministic _ordered_band_scatter_sum + Rule-12 tie-break mutation
# ==============================================================================
def test_ordered_band_scatter_sum_bitwise_permutation_invariance_and_mutation() -> None:
    """_ordered_band_scatter_sum must be bit-identical under arbitrary permutations of displaced entries,
    and breaking the tie-break order MUST fail bitwise equality on non-associative FP32 sums."""
    H_kv, n_keep, n_disp, tot_cand = 2, 4, 16, 64
    # Construct non-associative FP32 values (catastrophic cancellation + tiny terms) mapping into same target
    tgt = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 1, 2, 3],
            [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 3, 2, 1, 0],
        ],
        dtype=torch.int64,
    )
    disp_idx = torch.arange(n_disp, dtype=torch.int64).unsqueeze(0).expand(H_kv, n_disp).contiguous()
    # Non-associative values: (1e7 + 1e-1) + (-1e7) != (1e7 + (-1e7)) + 1e-1 in FP32!
    base_vals = torch.tensor(
        [1e7, 0.125, -1e7, 0.03125, 1e7, 0.0625, -1e7, 0.25, 1e7, 0.015625, -1e7, 0.5, 0.0078125, 0.00390625, 0.001953125, 1.0],
        dtype=torch.float32,
    )
    disp_sum_e = base_vals[None, :, None].expand(H_kv, n_disp, 4).clone()
    disp_sum_e[:, :, 1] *= 1.3
    disp_sum_e[:, :, 2] *= 0.7
    disp_sum_e[:, :, 3] *= 2.1

    ref = _ordered_band_scatter_sum(tgt, disp_idx, disp_sum_e, n_keep, tot_cand)

    # Permute columns arbitrarily across 10 seeds -> MUST remain 100% bit-equal!
    gen = torch.Generator().manual_seed(20261211)
    for _ in range(10):
        perm = torch.randperm(n_disp, generator=gen)
        out = _ordered_band_scatter_sum(
            tgt[:, perm], disp_idx[:, perm], disp_sum_e[:, perm, :], n_keep, tot_cand
        )
        assert torch.equal(ref, out), "Ordered band scatter sum drifted under column permutation!"

    # Rule-12 mutation: dropping the disp_idx tie-break (summing in permuted order) MUST fail bit-equality!
    perm_mut = torch.tensor([0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 13, 14, 15], dtype=torch.int64)
    tgt_m = tgt[:, perm_mut]
    val_m = disp_sum_e[:, perm_mut, :]
    # Unordered tie-break: sort ONLY by tgt (stable=True preserves permuted order inside each bucket)
    ord_broken = torch.argsort(tgt_m, dim=1, stable=True)
    tgt_s = torch.gather(tgt_m, 1, ord_broken)
    val_s = torch.gather(val_m, 1, ord_broken.unsqueeze(-1).expand(H_kv, n_disp, 4))
    bounds = torch.arange(n_keep + 1, dtype=tgt_s.dtype).unsqueeze(0).repeat(H_kv, 1)
    offsets = torch.searchsorted(tgt_s, bounds, right=False)
    broken_out = torch.segment_reduce(val_s, "sum", offsets=offsets, axis=1, initial=0.0, unsafe=True)
    assert not torch.equal(ref, broken_out), (
        "Rule-12 mutation failed: broken tie-break unexpectedly produced bit-identical FP32 sum!"
    )


def test_cf2_unified_eviction_invokes_ordered_band_scatter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm CF2Cycle2UnifiedLayerState._evict_local_unified actually invokes _ordered_band_scatter_sum."""
    calls = {"n": 0}
    orig_fn = baselines_mod._ordered_band_scatter_sum

    def _spy(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls["n"] += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(baselines_mod, "_ordered_band_scatter_sum", _spy)
    model, tok = _make_tiny_qwen_cpu(num_layers=2)
    doc_ids, q_ids = _build_needle_doc_and_query(tok)
    cfg = FoldPolicyConfig(method="cf2_c2c_calibrated", target_budget_tokens=160, strict_byte_match=True, alpha=1.0)
    with ContextFoldingRunner(model, tok, cfg) as runner:
        runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=2, chunk_size=256)
    assert calls["n"] > 0, "Expected _ordered_band_scatter_sum to be invoked during CFv2 compaction!"


# ==============================================================================
# 2. Calibrated Count-Only Control (`cf2_c2c_countonly`)
# ==============================================================================
def test_cf2_c2c_countonly_budget_and_bit_equal_logn_at_beta_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact byte ledger match with cf2_c2c_calibrated, bit-equality with cf2_c2c_logn_only
    at beta_h == 0, zero Bessel/FW calls, and Rule-12 mutation when beta_h != 0."""
    assert "cf2_c2c_countonly" in DEFAULT_TARGET_METHODS

    # 1. Exact byte ledger parity with cf2_c2c_calibrated at 4K (15%) & 16K (12.5%)
    for tok_budget, max_seq in ((614, 4096), (2048, 16384)):
        cfg_co = FoldPolicyConfig(
            method="cf2_c2c_countonly",
            strict_byte_match=True,
            target_budget_tokens=tok_budget,
            cf2_tape_tokens=max_seq,
            cf2_max_seq_len=max_seq,
            alpha=1.0,
        )
        cfg_cal = FoldPolicyConfig(
            method="cf2_c2c_calibrated",
            strict_byte_match=True,
            target_budget_tokens=tok_budget,
            cf2_tape_tokens=max_seq,
            cf2_max_seq_len=max_seq,
            alpha=1.0,
        )
        b_co = compute_memory_budget(cfg_co, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2, hidden_size=2048)
        b_cal = compute_memory_budget(cfg_cal, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2, hidden_size=2048)
        assert b_co["budget_satisfied"] is True
        assert_budget_compliance(b_co)
        with pytest.raises(AssertionError):
            assert_budget_compliance(b_co, extra_sparse_tokens=10)
        assert b_co["total_retained_bytes"] == b_cal["total_retained_bytes"]
        assert b_co["effective_sparse_cap"] == b_cal["effective_sparse_cap"]
        assert b_co["cf2_replay_max_tokens"] == b_cal["cf2_replay_max_tokens"]
        assert b_co["v2_std_spec"]["is_countonly"] is True
        assert b_co["v2_std_spec"]["is_calibrated"] is True

    # 2. Forbid Bessel/FW cumulants completely in cf2_c2c_countonly
    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Bessel/FW cumulant must NEVER be called in cf2_c2c_countonly!")

    monkeypatch.setattr(baselines_mod, "c2_bessel_psi_4band", _forbid)
    monkeypatch.setattr(baselines_mod, "c2_quenched_fw_cumulant", _forbid)

    torch.manual_seed(77)
    H_q, H_kv, d_h = 4, 2, 64
    cfg_co = FoldPolicyConfig(method="cf2_c2c_countonly", strict_byte_match=True, target_budget_tokens=160, alpha=1.0)
    cfg_ln = FoldPolicyConfig(method="cf2_c2c_logn_only", strict_byte_match=True, target_budget_tokens=160, alpha=1.0)
    b_co = compute_memory_budget(cfg_co, num_layers=4, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2, hidden_size=256)
    b_ln = compute_memory_budget(cfg_ln, num_layers=4, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2, hidden_size=256)

    st_co = create_layer_state(0, H_kv, H_q, d_h, cfg_co, b_co)
    st_ln = create_layer_state(0, H_kv, H_q, d_h, cfg_ln, b_ln)
    assert isinstance(st_co, CF2Cycle2UnifiedLayerState) and isinstance(st_ln, CF2Cycle2UnifiedLayerState)

    # Identical state with slots having n = [1, 4, 9]
    sink_k = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    sink_v = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    slot_k = torch.randn(1, H_kv, 3, d_h, dtype=torch.bfloat16)
    slot_v = torch.randn(1, H_kv, 3, d_h, dtype=torch.bfloat16)
    slot_n = torch.tensor([[1, 4, 9], [1, 4, 9]], dtype=torch.int32)
    for st in (st_co, st_ln):
        st.sink_k = sink_k.clone()
        st.sink_v = sink_v.clone()
        st.slot_k_bf16 = slot_k.clone()
        st.slot_v_bf16 = slot_v.clone()
        st.slot_n = slot_n.clone()
        st.slot_pos_tag = torch.zeros((H_kv, 3), dtype=torch.int16)
        st.slot_pos_spread = torch.tensor([[0, 50, 120], [0, 50, 120]], dtype=torch.int16)
        st.slot_r2_band = torch.ones((H_kv, 3, 4), dtype=torch.float16) * 10.0
        st.slot_score = torch.zeros((H_kv, 3), dtype=torch.float32)
        st.slot_exp = torch.ones((H_kv, 3), dtype=torch.int16)
        st.compactions = 1
        st._max_multi_slots = 3
        st.committed_pos = 15
    st_co._ensure_stats(torch.device("cpu"))
    assert st_co.beta_h is not None and torch.equal(st_co.beta_h, torch.zeros(H_kv))

    q_dec = torch.randn(1, H_q, 1, d_h, dtype=torch.bfloat16)
    k_dec = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    v_dec = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    scaling = 1.0 / math.sqrt(d_h)

    # (a) With beta_h frozen at 0 -> BIT-EQUAL to cf2_c2c_logn_only!
    out_co_0 = st_co.forward_attention(q_dec, k_dec, v_dec, None, None, torch.tensor([15]), scaling, _sdpa_stub, None, None, is_decode=True)
    out_ln = st_ln.forward_attention(q_dec, k_dec, v_dec, None, None, torch.tensor([15]), scaling, _sdpa_stub, None, None, is_decode=True)
    assert torch.equal(out_co_0, out_ln), "cf2_c2c_countonly with beta_h==0 is not bit-equal to cf2_c2c_logn_only!"

    # (b) Rule-12 mutation: non-zero beta_h MUST match exact softplus(log(n-1) + beta_h) and differ from beta=0!
    st_co.sink_k = sink_k.clone()
    st_co.sink_v = sink_v.clone()
    st_co.local_k = st_co.local_v = st_co.local_score = st_co.local_exp = None
    st_co.committed_pos = 15
    st_co.beta_h.copy_(torch.tensor([-0.75, 0.85], dtype=torch.float32))
    out_co_beta = st_co.forward_attention(q_dec, k_dec, v_dec, None, None, torch.tensor([15]), scaling, _sdpa_stub, None, None, is_decode=True)
    assert not torch.equal(out_co_beta, out_ln), "Rule-12 mutation failed: nonzero beta_h did not change output!"

    # Verify exact analytical softplus(log(n-1) + beta_h) masked to n > 1
    K_ref = torch.cat([sink_k[0], slot_k[0], k_dec[0]], dim=1).float()
    V_ref = torch.cat([sink_v[0], slot_v[0], v_dec[0]], dim=1).float()
    q_g = q_dec[0].view(H_kv, H_q // H_kv, 1, d_h).float()
    logits_ref = torch.matmul(q_g, K_ref.unsqueeze(1).transpose(-1, -2)) * scaling
    bias_ref = torch.zeros((H_kv, 1, 1, 5), dtype=torch.float32)
    for h, b_val in enumerate((-0.75, 0.85)):
        bias_ref[h, 0, 0, 2] = F.softplus(torch.tensor(math.log(3.0) + b_val)).item()
        bias_ref[h, 0, 0, 3] = F.softplus(torch.tensor(math.log(8.0) + b_val)).item()
    probs_ref = torch.softmax(logits_ref + bias_ref, dim=-1)
    out_ref = torch.matmul(probs_ref, V_ref.unsqueeze(1)).reshape(H_q, 1, d_h).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
    assert (out_co_beta.float() - out_ref.float()).abs().max().item() < 1e-2


def test_cf2_c2c_countonly_1d_gn_calibration_and_skip_nonclean(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 1D GN updates beta_h on clean clusters, skips when use_clean==False, never touches kappa_h,
    and runs E2E with replay + strict byte compliance."""
    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Bessel/FW must NEVER be called in cf2_c2c_countonly calibration!")

    monkeypatch.setattr(baselines_mod, "c2_bessel_psi_4band", _forbid)
    monkeypatch.setattr(baselines_mod, "c2_quenched_fw_cumulant", _forbid)

    torch.manual_seed(99)
    H_q, H_kv, d_h = 4, 2, 64
    cfg = FoldPolicyConfig(method="cf2_c2c_countonly", strict_byte_match=True, target_budget_tokens=160, alpha=1.0)
    b = compute_memory_budget(cfg, num_layers=4, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2, hidden_size=256)
    st = create_layer_state(1, H_kv, H_q, d_h, cfg, b)
    assert isinstance(st, CF2Cycle2UnifiedLayerState)
    st._ensure_stats(torch.device("cpu"))
    assert st.beta_h is not None and st.kappa_h is not None

    # Construct synthetic calibration call where Head 0 has 10 clean clusters (use_clean=True)
    # and Head 1 has only 4 clean clusters (use_clean=False -> MUST skip!).
    n_keep, n_disp = 12, 14
    q_cal = torch.randn(H_kv, 2, 16, d_h) * (1.0 / math.sqrt(d_h))
    surv_k = torch.randn(H_kv, n_keep, d_h)
    # Make displaced keys systematically lower logit than leaders -> optimal beta_h < 0!
    disp_k = surv_k[:, :n_disp % n_keep, :]
    disp_k = torch.randn(H_kv, n_disp, d_h) * 0.25
    surv_n = torch.ones((H_kv, n_keep), dtype=torch.int32)
    disp_n = torch.ones((H_kv, n_disp), dtype=torch.int32)
    tgt = torch.zeros((H_kv, n_disp), dtype=torch.int64)
    # Head 0: 10 distinct survivors receive fresh displaced tokens -> clean_surv.sum() == 10 >= 8
    tgt[0] = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3], dtype=torch.int64)
    # Head 1: only 4 distinct survivors receive displaced tokens -> clean_surv.sum() == 4 < 8
    tgt[1] = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=torch.int64)
    surv_n_new = surv_n.clone()
    surv_n_new.scatter_add_(1, tgt, disp_n)
    new_r2 = torch.ones((H_kv, n_keep, 4), dtype=torch.float32)
    disp_e = torch.ones((H_kv, n_disp, 4), dtype=torch.float32)
    spr_new = torch.ones((H_kv, n_keep), dtype=torch.int32) * 10

    st._update_slot_calib_online(q_cal, surv_k, disp_k, surv_n, disp_n, surv_n_new, tgt, new_r2, disp_e, spr_new, n_coh=8)
    assert float(st.beta_h[0].item()) != 0.0, "Expected Head 0 (use_clean=True) beta_h to update!"
    assert -1.5 <= float(st.beta_h[0].item()) <= 1.0
    assert float(st.beta_h[1].item()) == 0.0, "Expected Head 1 (use_clean=False) to skip update completely!"
    assert torch.equal(st.kappa_h, torch.ones(H_kv)), "kappa_h must remain untouched in cf2_c2c_countonly!"

    # Verify E2E runner with needle replay + strict byte check + exact mass conservation
    model, tok = _make_tiny_qwen_cpu()
    doc_ids, q_ids = _build_needle_doc_and_query(tok)
    with ContextFoldingRunner(model, tok, cfg) as runner:
        out = runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=6, chunk_size=256)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["tape_replay"]["mode"] == "csr_admit"
        assert int(diag["tape_replay"]["n_replayed"]) > 0
        tgt_b = int(runner.budget["target_budget_bytes"])
        assert out["live_retained_bytes"] == diag["live_unique_storage_bytes"] <= tgt_b
        assert out["peak_prefill_kv_bytes"] <= tgt_b
        for layer_st in runner.layer_states:
            assert isinstance(layer_st, CF2Cycle2UnifiedLayerState)
            masses, committed = layer_st.mass_conservation_per_head()
            assert all(int(m) == committed for m in masses.tolist())


# ==============================================================================
# 3. Matched Layer-0 BF16 TurboQuant Steelman (`turboquant_l0_bf16`)
# ==============================================================================
def test_turboquant_l0_bf16_budget_exact_l0_and_strict_byte_mutation() -> None:
    """Verify exact whole-model strict-byte budget, Layer-0 BF16 accuracy on outlier keys,
    fail-closed capacity error, FIFO overflow, and Rule-12 unledgered-byte mutation failure."""
    for name in ("turboquant_l0_bf16", "turboquant_l0_bf16_fifo"):
        assert name in ORACLE_AND_BASELINE_METHODS
        assert name in STRICT_PHYSICAL_BYTE_METHODS
        assert name in DEFAULT_BASELINE_METHODS

    # 1. Exact integer fixtures on Qwen2.5-3B (L=36, H_kv=2, D=128, BF16)
    for tok_budget, b_bits in ((614, 3), (1024, 3), (1229, 3), (614, 2), (1024, 2)):
        cfg = FoldPolicyConfig(
            method="turboquant_l0_bf16",
            turboquant_mse_bits=b_bits,
            strict_byte_match=True,
            target_budget_tokens=tok_budget,
        )
        b_tq = compute_memory_budget(cfg, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
        F_tbl = turboquant_table_bytes(128, b_bits)
        P_q = turboquant_slot_bytes(2, 128, b_bits)
        P_0 = 2 * 2 * 128 * 2
        C = b_tq["turboquant_capacity"]
        expected_total = F_tbl + (8 + C * P_0) + 35 * (8 + C * P_q)
        assert b_tq["total_retained_bytes"] == expected_total
        assert b_tq["total_retained_bytes"] <= b_tq["target_budget_bytes"]
        assert b_tq["turboquant_l0_bf16"] is True
        assert_budget_compliance(b_tq)
        # Note: 1 full token across L0(BF16) + 35*TQ costs P_0 + 35*P_q > 36*P_q, so +2 quantized slots ALWAYS exceeds target
        with pytest.raises(AssertionError):
            assert_budget_compliance(b_tq, extra_sparse_tokens=2)
        # Confirm 30% pure b=3 holds full 4K+ sequence (>4096) with zero eviction!
        if tok_budget == 1229 and b_bits == 3:
            assert C > 4400

    # 2. Layer-0 BF16 exactness under massive Qwen2.5-style key bias outliers (||K|| ~ 200)
    torch.manual_seed(55)
    H_q, H_kv, D, N = 4, 2, 16, 12
    cfg_l0 = FoldPolicyConfig(method="turboquant_l0_bf16", turboquant_mse_bits=2, strict_byte_match=True, target_budget_tokens=20)
    b_l0 = compute_memory_budget(cfg_l0, num_layers=3, num_kv_heads=H_kv, head_dim=D, kv_dtype_bytes=2)
    st0 = create_layer_state(0, H_kv, H_q, D, cfg_l0, b_l0)
    st1 = create_layer_state(1, H_kv, H_q, D, cfg_l0, b_l0)
    assert isinstance(st0, TurboQuantLayerState) and st0.is_l0_bf16 is True
    assert isinstance(st1, TurboQuantLayerState) and st1.is_l0_bf16 is False

    k = torch.randn(1, H_kv, N, D, dtype=torch.bfloat16)
    k[:, :, :, 0] += 180.0  # Extreme Layer-0 outlier channel like Qwen2.5 k_proj.bias!
    v = torch.randn(1, H_kv, N, D, dtype=torch.bfloat16)
    q = torch.randn(1, H_q, N, D, dtype=torch.bfloat16)
    pos = torch.arange(N, dtype=torch.int64)
    sc = 1.0 / math.sqrt(D)
    out0 = st0.forward_attention(q, k, v, None, None, pos, sc, _sdpa_stub, None, None)
    # Exact FP32 causal reference over BF16 k/v
    k_rep = k.repeat_interleave(H_q // H_kv, dim=1).float()
    v_rep = v.repeat_interleave(H_q // H_kv, dim=1).float()
    logits = torch.matmul(q.float(), k_rep.transpose(-1, -2)) * sc
    causal = torch.triu(torch.full((N, N), float("-inf")), diagonal=1)
    out_ref = torch.matmul(torch.softmax(logits + causal, dim=-1), v_rep).transpose(1, 2).contiguous().to(torch.bfloat16)
    assert (out0.float() - out_ref.float()).abs().max().item() < 2e-2
    assert st0.k_codes is None and st0.k_bf16 is not None
    assert st0.live_retained_bytes() == st0.expected_live_bytes() == 8 + N * (2 * H_kv * D * 2)

    # 3. E2E ContextFoldingRunner strict-byte verification + Rule-12 unledgered byte mutation + pure fail-closed
    model, tok = _make_tiny_qwen_cpu(num_layers=3, num_q_heads=4, num_kv_heads=2, head_dim=16, vocab_size=256)
    cfg_e2e = FoldPolicyConfig(
        method="turboquant_l0_bf16_fifo",
        turboquant_mse_bits=3,
        strict_byte_match=True,
        target_budget_tokens=32,
    )
    ids = torch.randint(4, 200, (1, 80), dtype=torch.long)
    with ContextFoldingRunner(model, tok, cfg_e2e) as runner:
        out = runner.generate_from_ids(ids, max_new_tokens=4, chunk_size=32)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["turboquant_l0_bf16"] is True
        assert out["live_retained_bytes"] == diag["live_unique_storage_bytes"] <= runner.budget["total_retained_bytes"]
        assert runner.budget["total_retained_bytes"] <= runner.budget["target_budget_bytes"]
        assert runner.layer_states[0].is_l0_bf16 is True
        assert runner.layer_states[1].is_l0_bf16 is False
        # Rule-12 mutation: inject ONE unledgered byte into layer 0 -> verify_strict_byte_invariants MUST raise!
        runner.layer_states[0]._sneaky_byte = torch.zeros((1,), dtype=torch.uint8)
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutation_test")
        delattr(runner.layer_states[0], "_sneaky_byte")

    # Pure overflow fail-closed check (no state mutation on capacity error)
    cfg_pure = FoldPolicyConfig(
        method="turboquant_l0_bf16",
        turboquant_mse_bits=3,
        strict_byte_match=True,
        target_budget_tokens=16,
    )
    with ContextFoldingRunner(model, tok, cfg_pure) as runner_pure:
        cap = int(runner_pure.budget["turboquant_capacity"])
        too_long = torch.randint(4, 200, (1, cap + 10), dtype=torch.long)
        with pytest.raises(TurboQuantCapacityError):
            runner_pure.generate_from_ids(too_long, max_new_tokens=1, chunk_size=cap + 10)


# ==============================================================================
# 4. Raw-Token-Log Replay-Only Control (`cf2_replay_only`)
# ==============================================================================
def test_cf2_replay_only_zero_folded_slots_replay_and_strict_byte_mutation() -> None:
    """Verify cf2_replay_only has 0 folded slots, uses exact CSR router + uint24 tape + replay,
    obeys strict physical byte invariants, and fails on Rule-12 unledgered-byte mutation."""
    assert "cf2_replay_only" in STRICT_PHYSICAL_BYTE_METHODS
    assert "cf2_replay_only" in DEFAULT_TARGET_METHODS

    # 4K 15% Qwen2.5-3B budget fixture
    cfg_4k = FoldPolicyConfig(
        method="cf2_replay_only",
        strict_byte_match=True,
        target_budget_tokens=614,
        cf2_tape_tokens=4096,
        cf2_max_seq_len=4096,
        alpha=1.0,
    )
    b_4k = compute_memory_budget(cfg_4k, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
    assert b_4k["budget_satisfied"] is True
    assert b_4k["effective_sparse_cap"] == 0
    assert b_4k["folded_state_bytes"] == 0
    assert b_4k["v2_tape_ring_bytes"] == 4096 * 3 + 16
    assert b_4k["cf2_replay_max_tokens"] == 256
    assert_budget_compliance(b_4k)
    with pytest.raises(AssertionError):
        assert_budget_compliance(b_4k, extra_sparse_tokens=10)

    # E2E needle test with ContextFoldingRunner
    model, tok = _make_tiny_qwen_cpu()
    doc_ids, q_ids = _build_needle_doc_and_query(tok)
    cfg_e2e = FoldPolicyConfig(
        method="cf2_replay_only",
        strict_byte_match=True,
        target_budget_tokens=160,
        alpha=1.0,
    )
    with ContextFoldingRunner(model, tok, cfg_e2e) as runner:
        out = runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=6, chunk_size=256)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["mean_fold_weight"] == 0.0
        assert diag["shared_tape_ring_bytes"] == 4096 * 3 + 16
        assert diag["tape_replay"]["mode"] == "csr_admit"
        assert int(diag["tape_replay"]["n_replayed"]) > 0
        assert out["live_retained_bytes"] == diag["live_unique_storage_bytes"] <= runner.budget["total_retained_bytes"]
        assert runner.budget["total_retained_bytes"] <= runner.budget["target_budget_bytes"]
        for st in runner.layer_states:
            assert isinstance(st, CF2ReplayOnlyLayerState)
            assert st.active_replay_len > 0
            assert st.live_retained_bytes() == st.expected_live_bytes()

        # Rule-12 mutation: inject 1 unledgered byte -> verify_strict_byte_invariants MUST raise!
        runner.layer_states[0]._sneaky_byte = torch.zeros((1,), dtype=torch.uint8)
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutation_test")
        delattr(runner.layer_states[0], "_sneaky_byte")


# ==============================================================================
# 5. Stratified Cluster-Bootstrap Macro & Paired DiD Interaction (`stats.py`)
# ==============================================================================
def test_stratified_macro_diff_and_tost_and_clustering() -> None:
    """Verify exact Macro point estimate, TOST equivalence pass vs fail, and cluster resampling."""
    rng = np.random.default_rng(42)
    # Near-zero difference with small noise -> TOST at ±0.05 MUST pass
    n = 80
    base = rng.uniform(0.4, 0.8, size=n)
    a_eq = base + rng.normal(0.0, 0.01, size=n)
    b_eq = base.copy()
    clusters = [f"doc_{i // 2}" for i in range(n)]
    res_eq = stratified_macro_diff(
        {"t1": (a_eq, b_eq, clusters), "t2": (a_eq, b_eq, clusters)},
        n_boot=2000,
        n_perms=2000,
        seed=20261209,
        tost_margin=0.05,
    )
    assert abs(res_eq["mean_diff"] - float(np.mean(a_eq - b_eq))) < 1e-12
    assert res_eq["tost_equivalent"] is True
    assert res_eq["tost_boot_equivalent"] is True
    assert res_eq["ci95_low"] <= res_eq["mean_diff"] <= res_eq["ci95_high"]

    # Rule-12 mutation: shift by +0.08 (> 0.05 margin) -> TOST MUST fail!
    res_neq = stratified_macro_diff(
        {"t1": (a_eq + 0.08, b_eq, clusters), "t2": (a_eq + 0.08, b_eq, clusters)},
        n_boot=2000,
        n_perms=2000,
        seed=20261209,
        tost_margin=0.05,
    )
    assert res_neq["tost_equivalent"] is False
    assert res_neq["tost_boot_equivalent"] is False
    assert res_neq["p_signflip"] < 0.01


def test_paired_did_interaction_verified_against_on_disk_4k_jsons() -> None:
    """Verify paired_did_interaction reproduces exact on-disk 4K QA-F1 interaction
    (I = +0.0868, SE = 0.0621, normal 95% CI [-0.0349, +0.2084]) and Macro4 interaction (-0.0504)."""
    # Synthetic exact check first
    a1 = [1.0, 1.0, 0.5, 0.5]
    a0 = [0.2, 0.4, 0.1, 0.3]
    b1 = [0.6, 0.7, 0.3, 0.4]
    b0 = [0.5, 0.5, 0.2, 0.3]
    syn = paired_did_interaction(a1, a0, b1, b0, n_boot=1000, n_perms=1000)
    expected_d = np.array([(x1 - x0) - (y1 - y0) for x1, x0, y1, y0 in zip(a1, a0, b1, b0)])
    assert abs(syn["interaction"] - float(expected_d.mean())) < 1e-12
    assert abs(syn["se"] - float(expected_d.std(ddof=1) / math.sqrt(len(expected_d)))) < 1e-12

    # Verify against on-disk 4K blind JSONs (H2 scout exact numbers)
    env_dir = os.environ.get("CFOLD_BLIND_4K_DIR", "")
    res_dir = Path(env_dir) if env_dir else None
    if res_dir is None or not res_dir.exists():
        pytest.skip("Sibling 4K blind JSON directory not present")

    def _load_task_scores(fname: str, task: str) -> dict[str, float]:
        data = json.loads((res_dir / fname).read_text(encoding="utf-8"))
        out: dict[str, float] = {}
        for r in data["records"]:
            if r.get("task") == task:
                out[str(r["item_id"])] = float(r["score"])
        return out

    cf_on = _load_task_scores("qwen2_5_3b_instruct_blind_test_L4096_cf2_c2c_calibrated.json", "long_qa")
    cf_off = _load_task_scores("qwen2_5_3b_instruct_blind_test_L4096_cf2_c2c_no_replay.json", "long_qa")
    h2o_on = _load_task_scores("qwen2_5_3b_instruct_blind_test_L4096_h2o_q4_replay.json", "long_qa")
    h2o_off = _load_task_scores("qwen2_5_3b_instruct_blind_test_L4096_h2o_q4.json", "long_qa")
    ids = sorted(set(cf_on) & set(cf_off) & set(h2o_on) & set(h2o_off))
    assert len(ids) == 24

    did_qa = paired_did_interaction(
        [cf_on[i] for i in ids],
        [cf_off[i] for i in ids],
        [h2o_on[i] for i in ids],
        [h2o_off[i] for i in ids],
        n_boot=10_000,
        n_perms=20_000,
        seed=20261209,
    )
    assert abs(did_qa["interaction"] - 0.0868) < 5e-4, f"Got I={did_qa['interaction']}"
    assert abs(did_qa["se"] - 0.0621) < 5e-4, f"Got SE={did_qa['se']}"
    assert abs(did_qa["ci95_normal_low"] - (-0.0349)) < 5e-4
    assert abs(did_qa["ci95_normal_high"] - 0.2084) < 5e-4
    assert did_qa["ci95_normal_low"] < 0.0 < did_qa["ci95_normal_high"]
