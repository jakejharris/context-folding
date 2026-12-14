"""Unit tests for the 4K 3-arm causal attribution factorial:
  1. `cf2_c2c_no_replay`   (CFv2 Calibrated with query-time tape replay completely disabled)
  2. `h2o_q4_replay`       (H2O-Q4 paired with identical uint24 tape + CSR replay + 1:1 swap)
  3. `cf2_c2c_logn_only`   (CFv2 Unified + replay with plain ToMe-style log(n_i) bias only)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

import src.baselines as baselines_mod
from src.baselines import (
    CF2Cycle2UnifiedLayerState,
    H2OQ4LayerState,
    create_layer_state,
)
from src.config import (
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner
from src.quant_rht import unpack_lloyd4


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
    torch.manual_seed(20261210)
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


@pytest.mark.parametrize("method", ("cf2_c2c_no_replay", "h2o_q4_replay", "cf2_c2c_logn_only"))
def test_three_ablation_arms_strict_4k_budget_and_negative_control(method: str) -> None:
    """Verify exact 15.0% Qwen2.5-3B 4K (614-token) physical byte cap + Rule-12 negative control."""
    cfg = FoldPolicyConfig(
        method=method,
        n_sink=16,
        window=512,
        strict_byte_match=True,
        target_budget_tokens=614,
        cf2_tape_tokens=4096,
        cf2_max_seq_len=4096,
        alpha=1.0 if method != "h2o_q4_replay" else 0.9999,
    )
    budget = compute_memory_budget(
        cfg,
        num_layers=36,
        num_kv_heads=2,
        head_dim=128,
        kv_dtype_bytes=2,
        hidden_size=2048,
    )
    assert budget["budget_satisfied"] is True
    assert_budget_compliance(budget)
    assert int(budget["total_retained_bytes"]) <= int(budget["target_budget_bytes"])

    # Rule-12 negative control: exceeding budget by extra slots MUST trigger AssertionError
    with pytest.raises(AssertionError):
        assert_budget_compliance(budget, extra_sparse_tokens=10)

    if method == "cf2_c2c_no_replay":
        assert cfg.uses_tape_replay is False
        assert cfg.uses_uint24_tape is False
        assert int(budget["v2_tape_ring_bytes"]) == 0
        assert int(budget["effective_tape_tokens"]) == 0
        assert int(budget["cf2_replay_max_tokens"]) == 0
        assert budget["v2_std_spec"]["is_calibrated"] is True
    elif method == "h2o_q4_replay":
        assert cfg.uses_tape_replay is True
        assert cfg.uses_uint24_tape is True
        assert int(budget["v2_tape_ring_bytes"]) == 4096 * 3 + 16
        assert int(budget["effective_tape_tokens"]) == 4096
        assert int(budget["cf2_replay_max_tokens"]) == 256
        assert int(budget["folded_state_bytes"]) == 0
    elif method == "cf2_c2c_logn_only":
        assert cfg.uses_tape_replay is True
        assert cfg.uses_uint24_tape is True
        assert cfg.uses_c2_calibrated_kappa is False
        assert cfg.uses_c2_logn_only is True
        assert int(budget["v2_tape_ring_bytes"]) == 4096 * 3 + 16
        assert int(budget["cf2_replay_max_tokens"]) == 256
        assert budget["v2_std_spec"]["is_calibrated"] is False
        assert budget["v2_std_spec"]["is_logn_only"] is True


def test_cf2_c2c_no_replay_zero_tape_and_zero_replay_on_needle() -> None:
    """cf2_c2c_no_replay allocates 0 tape bytes, triggers 0 replay tokens, and preserves mass + GN calibration."""
    model, tok = _make_tiny_qwen_cpu()
    doc_ids, q_ids = _build_needle_doc_and_query(tok)

    # First confirm cf2_c2c_calibrated DOES fire replay on this exact needle toy test
    cfg_cal = FoldPolicyConfig(method="cf2_c2c_calibrated", target_budget_tokens=160, strict_byte_match=True, alpha=1.0)
    with ContextFoldingRunner(model, tok, cfg_cal) as r_cal:
        out_cal = r_cal.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=4, chunk_size=256)
        assert out_cal["diagnostics"]["shared_tape_ring_bytes"] == 4096 * 3 + 16
        assert out_cal["diagnostics"]["tape_replay"]["mode"] == "csr_admit"
        assert int(out_cal["diagnostics"]["tape_replay"]["n_replayed"]) > 0

    # Now verify cf2_c2c_no_replay has 0 tape bytes, 0 replay tokens, strict byte gate, and GN calibration active
    cfg_nr = FoldPolicyConfig(method="cf2_c2c_no_replay", target_budget_tokens=160, strict_byte_match=True, alpha=1.0)
    with ContextFoldingRunner(model, tok, cfg_nr) as r_nr:
        assert r_nr._tape_lo16 is None
        assert r_nr._tape_hi8 is None
        assert r_nr._tape_ids is None
        assert r_nr._tape_meta is None
        assert r_nr._shared_tape_bytes() == 0

        out_nr = r_nr.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=4, chunk_size=256)
        diag = out_nr["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert "tape_replay" not in diag
        assert r_nr._last_route_info == {}
        assert r_nr._shared_tape_bytes() == 0

        tgt_b = int(r_nr.budget["target_budget_bytes"])
        assert out_nr["live_retained_bytes"] == diag["live_unique_storage_bytes"] <= tgt_b
        assert out_nr["peak_prefill_kv_bytes"] <= tgt_b

        for st in r_nr.layer_states:
            assert isinstance(st, CF2Cycle2UnifiedLayerState)
            assert st.active_replay_len == 0
            assert st.is_calibrated is True
            assert st.kappa_h is not None and st.beta_h is not None
            masses, committed = st.mass_conservation_per_head()
            assert all(int(m) == committed for m in masses.tolist())


def test_h2o_q4_replay_replays_needle_strict_bytes_and_zero_cluster_bias() -> None:
    """h2o_q4_replay uses identical uint24 tape + CSR selector, swaps 1:1 within 15% cap, and adds zero cluster bias."""
    model, tok = _make_tiny_qwen_cpu()
    doc_ids, q_ids = _build_needle_doc_and_query(tok)

    cfg = FoldPolicyConfig(
        method="h2o_q4_replay",
        n_sink=16,
        window=256,
        v2_window_hot=64,
        strict_byte_match=True,
        target_budget_tokens=140,
        cf2_tape_tokens=4096,
    )
    with ContextFoldingRunner(model, tok, cfg) as runner:
        assert runner._tape_lo16 is not None and runner._tape_hi8 is not None
        assert runner._shared_tape_bytes() == 4096 * 3 + 16

        out = runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=6, chunk_size=256)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["shared_tape_ring_bytes"] == 4096 * 3 + 16
        assert diag["mean_fold_weight"] == 0.0
        assert int(runner.budget["folded_state_bytes"]) == 0

        tr = diag["tape_replay"]
        assert tr["mode"] == "csr_admit"
        assert int(tr["n_replayed"]) > 0
        assert len(tr["selected_spans"]) >= 1

        # Verify strict physical byte gate on total model and every layer
        tgt_b = int(runner.budget["target_budget_bytes"])
        assert out["live_retained_bytes"] == diag["live_unique_storage_bytes"] <= tgt_b
        assert out["peak_prefill_kv_bytes"] <= tgt_b

        replayed_span_lo, replayed_span_hi = tr["selected_spans"][0]
        target_positions = set(range(replayed_span_lo, replayed_span_hi))
        for st in runner.layer_states:
            assert isinstance(st, H2OQ4LayerState)
            assert st.uses_replay is True
            assert st.active_hh_len <= st.hh_cap
            assert st.live_retained_bytes() == st.live_unique_storage_bytes()
            # Replayed positions must be present and pinned (exposure < 0) in HH pool!
            assert st.hh_pos_tag is not None and st.hh_exposure is not None
            hh_abs = st._tag16_to_abs_pos(st.hh_pos_tag, st.committed_pos).cpu().tolist()
            hh_exp = st.hh_exposure.cpu().tolist()
            for h in range(st.num_kv_heads):
                pinned_pos = {p for p, e in zip(hh_abs[h], hh_exp[h]) if e < 0}
                assert target_positions.issubset(pinned_pos), (
                    f"Layer {st.layer_idx} head {h} missing pinned replayed positions!"
                )

    # Confirm plain h2o_q4 remains 100% untouched (zero tape, zero hh_pos_tag)
    cfg_plain = FoldPolicyConfig(
        method="h2o_q4", n_sink=16, window=256, v2_window_hot=64, strict_byte_match=True, target_budget_tokens=140
    )
    with ContextFoldingRunner(model, tok, cfg_plain) as r_plain:
        assert r_plain._shared_tape_bytes() == 0
        out_p = r_plain.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=4, chunk_size=256)
        assert "tape_replay" not in out_p["diagnostics"]
        for st in r_plain.layer_states:
            assert isinstance(st, H2OQ4LayerState)
            assert st.hh_pos_tag is None
            assert st.uses_replay is False


def test_cf2_c2c_logn_only_exact_logn_bias_and_zero_bessel_fw_gn(monkeypatch: pytest.MonkeyPatch) -> None:
    """cf2_c2c_logn_only adds exact log(n_i) bias (0.0 for n_i=1), never invokes Bessel/FW/GN, and enforces byte gate."""
    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Bessel/FW cumulant must NEVER be called in cf2_c2c_logn_only!")

    monkeypatch.setattr(baselines_mod, "c2_bessel_psi_4band", _forbid)
    monkeypatch.setattr(baselines_mod, "c2_quenched_fw_cumulant", _forbid)

    # 1. Exact mathematical check of Delta_ell_i = log(n_i) (and 0.0 for n_i == 1) on Layer 0 BF16
    torch.manual_seed(123)
    H_q, H_kv, d_h = 4, 2, 64
    cfg = FoldPolicyConfig(method="cf2_c2c_logn_only", strict_byte_match=True, target_budget_tokens=160, alpha=1.0)
    budget = compute_memory_budget(cfg, num_layers=4, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2, hidden_size=256)
    st = create_layer_state(0, H_kv, H_q, d_h, cfg, budget)
    assert isinstance(st, CF2Cycle2UnifiedLayerState)
    assert st.is_logn_only is True
    assert st.is_calibrated is False
    assert st.kappa_h is None and st.beta_h is None

    # Populate layer state manually with 3 slots having n = [1, 4, 9] and 1 sink
    st.sink_k = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    st.sink_v = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    st.slot_k_bf16 = torch.randn(1, H_kv, 3, d_h, dtype=torch.bfloat16)
    st.slot_v_bf16 = torch.randn(1, H_kv, 3, d_h, dtype=torch.bfloat16)
    st.slot_n = torch.tensor([[1, 4, 9], [1, 4, 9]], dtype=torch.int32)
    st.slot_pos_tag = torch.zeros((H_kv, 3), dtype=torch.int16)
    st.slot_pos_spread = torch.tensor([[0, 50, 120], [0, 50, 120]], dtype=torch.int16)
    st.slot_r2_band = torch.ones((H_kv, 3, 4), dtype=torch.float16) * 10.0
    st.slot_score = torch.zeros((H_kv, 3), dtype=torch.float32)
    st.slot_exp = torch.ones((H_kv, 3), dtype=torch.int16)
    st.compactions = 1
    st._max_multi_slots = 3
    st.committed_pos = 15

    q_dec = torch.randn(1, H_q, 1, d_h, dtype=torch.bfloat16)
    k_dec = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    v_dec = torch.randn(1, H_kv, 1, d_h, dtype=torch.bfloat16)
    scaling = 1.0 / math.sqrt(d_h)

    # Compute exact reference output with Delta_ell = [0.0 (sink), 0.0 (n=1), log(4), log(9), 0.0 (local)]
    K_ref = torch.cat([st.sink_k[0], st.slot_k_bf16[0], k_dec[0]], dim=1).float()  # [H_kv, 5, d_h]
    V_ref = torch.cat([st.sink_v[0], st.slot_v_bf16[0], v_dec[0]], dim=1).float()
    q_g = q_dec[0].view(H_kv, H_q // H_kv, 1, d_h).float()
    logits_ref = torch.matmul(q_g, K_ref.unsqueeze(1).transpose(-1, -2)) * scaling
    exact_bias = torch.tensor([0.0, 0.0, math.log(4.0), math.log(9.0), 0.0], dtype=torch.float32)
    probs_logn = torch.softmax(logits_ref + exact_bias[None, None, None, :], dim=-1)
    out_ref_logn = torch.matmul(probs_logn, V_ref.unsqueeze(1)).reshape(H_q, 1, d_h).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
    probs_nobias = torch.softmax(logits_ref, dim=-1)
    out_ref_nobias = torch.matmul(probs_nobias, V_ref.unsqueeze(1)).reshape(H_q, 1, d_h).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)

    out_actual = st.forward_attention(
        q_dec, k_dec, v_dec, None, None, torch.tensor([15]), scaling, _sdpa_stub, None, None, is_decode=True
    )
    diff_logn = (out_actual.float() - out_ref_logn.float()).abs().max().item()
    diff_nobias = (out_actual.float() - out_ref_nobias.float()).abs().max().item()
    assert diff_logn < 1e-2, f"Expected exact match to log(n_i) bias, got max diff {diff_logn}"
    assert diff_nobias > 5e-2, f"Rule-12 negative control failed: log(n_i) bias did not move output (diff={diff_nobias})"

    # 2. Full E2E prefill + CSR replay + decode with Bessel/FW monkeypatched to raise!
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
            assert layer_st.kappa_h is None and layer_st.beta_h is None
            masses, committed = layer_st.mass_conservation_per_head()
            assert all(int(m) == committed for m in masses.tolist())
