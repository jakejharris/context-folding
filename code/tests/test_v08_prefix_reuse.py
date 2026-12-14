"""Strict bit-exact multi-question prefix reuse snapshot/rollback tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.baselines import CF2Cycle2UnifiedLayerState
from src.config import FoldPolicyConfig
from src.hf_patch import ContextFoldingRunner


def _make_tiny_qwen(num_layers: int = 3, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 64) -> Qwen2ForCausalLM:
    torch.manual_seed(20261213)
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


def _assert_layer_state_bit_equal(st: CF2Cycle2UnifiedLayerState, snap: dict) -> None:
    for name, ref_t in snap["tensors"].items():
        cur_t = getattr(st, name)
        if ref_t is None:
            assert cur_t is None, f"Layer {st.layer_idx} field {name}: expected None, got tensor"
        else:
            assert cur_t is not None, f"Layer {st.layer_idx} field {name}: expected tensor, got None"
            assert torch.equal(cur_t, ref_t), f"Layer {st.layer_idx} field {name} is NOT bit-identical after restore!"
            # Also verify no storage aliasing (mutating live state must never corrupt snapshot!)
            assert cur_t.data_ptr() != ref_t.data_ptr(), f"Layer {st.layer_idx} field {name} aliases snapshot storage!"
    for name, ref_v in snap["scalars"].items():
        cur_v = getattr(st, name)
        assert cur_v == ref_v, f"Layer {st.layer_idx} scalar {name}: {cur_v!r} != {ref_v!r}"


@pytest.mark.parametrize("method", ["cf2_c2c_calibrated", "cf2_c2c_countonly_realloc"])
def test_prefix_reuse_snapshot_restore_bit_exact_across_replay_decode_evictions_and_aborts(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method=method,
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    torch.manual_seed(909)
    doc_ids = torch.randint(12, 240, (1, 384), dtype=torch.long)
    # Q1 shares exact slice from middle of doc (triggers replay!) and decodes enough tokens to force decode evictions!
    q1_ids = torch.cat([doc_ids[:, 110:124], torch.randint(12, 240, (1, 10), dtype=torch.long)], dim=1)
    # Q2 shares a DIFFERENT slice of doc
    q2_ids = torch.cat([doc_ids[:, 200:214], torch.randint(12, 240, (1, 10), dtype=torch.long)], dim=1)

    with ContextFoldingRunner(model, None, cfg) as runner:
        # 1. Stage 1 doc prefill + counted snapshot
        doc_info = runner.prefill_doc_only(doc_ids, chunk_size=128, take_snapshot=True)
        snap = runner._post_doc_snapshot
        assert snap is not None
        assert doc_info["reuse_snapshot_bytes"] > 0
        assert doc_info["reuse_snapshot_bytes"] == snap["reuse_snapshot_bytes"]
        assert doc_info["diagnostics"]["reuse_snapshot_bytes"] == snap["reuse_snapshot_bytes"]
        assert doc_info["reuse_snapshot_bytes"] == (snap["layer_snapshot_bytes"] + snap["runner_snapshot_bytes"])

        # 2. Run Q1 with active replay + enough decode steps to trigger decode hysteresis eviction!
        q1_out = runner.query_from_post_doc(q1_ids, max_new_tokens=40, chunk_size=128, restore=False)
        assert q1_out["reuse_snapshot_bytes"] == snap["reuse_snapshot_bytes"]
        assert runner.layer_states[0].committed_pos > doc_info["doc_len"]
        assert any(int((st.slot_exp < 0).sum().item()) > 0 for st in runner.layer_states if isinstance(st, CF2Cycle2UnifiedLayerState))

        # 3. Also force an aborted replay on layer 0 before restoring!
        st0 = runner.layer_states[0]
        assert isinstance(st0, CF2Cycle2UnifiedLayerState)
        st0._replay_aborts += 3
        st0._replay_truncated += 5

        # 4. Restore post-doc snapshot and verify EVERY tensor, scalar, and tape array is bit-identical!
        restore_sec = runner.restore_post_doc()
        assert restore_sec >= 0.0
        for st, ls in zip(runner.layer_states, snap["layer_snapshots"]):
            assert isinstance(st, CF2Cycle2UnifiedLayerState)
            _assert_layer_state_bit_equal(st, ls)
        for name, ref_buf in snap["runner_bufs"].items():
            cur_buf = getattr(runner, name)
            if ref_buf is None:
                assert cur_buf is None
            elif isinstance(ref_buf, np.ndarray):
                assert np.array_equal(cur_buf, ref_buf)
            else:
                assert torch.equal(cur_buf, ref_buf)

        # 5. Run Q2 via snapshot reuse (twice! ensuring snapshot is non-destructively reusable!)
        q2_reuse_1 = runner.query_from_post_doc(q2_ids, max_new_tokens=16, chunk_size=128, restore=True)
        q2_reuse_2 = runner.query_from_post_doc(q2_ids, max_new_tokens=16, chunk_size=128, restore=True)
        assert q2_reuse_1["output_ids"] == q2_reuse_2["output_ids"]
        assert torch.equal(q2_reuse_1["last_logits"], q2_reuse_2["last_logits"])

        # 6. Compare against fresh reset_cache() + full re-prefill!
        q2_fresh = runner.prefill_doc_then_query(doc_ids, q2_ids, max_new_tokens=16, chunk_size=128)
        assert q2_reuse_1["output_ids"] == q2_fresh["output_ids"], (
            f"Q2 output tokens diverged between reuse ({q2_reuse_1['output_ids']}) and fresh re-prefill ({q2_fresh['output_ids']})"
        )

        # Also compare exact prefill last_logits directly against fresh Stage 1 + Stage 2!
        runner.reset_cache()
        assert runner.measure_live_memory_bytes()["reuse_snapshot_bytes"] == 0
        _ = runner.prefill_doc_only(doc_ids, chunk_size=128, take_snapshot=False)
        q2_fresh_stage2 = runner.query_from_post_doc(q2_ids, max_new_tokens=16, chunk_size=128, restore=False)
        assert torch.equal(q2_reuse_1["last_logits"], q2_fresh_stage2["last_logits"]), (
            "Q2 last_logits after restore_post_doc() were NOT bit-identical to fresh re-prefill!"
        )
        assert q2_reuse_1["output_ids"] == q2_fresh_stage2["output_ids"]

        # 7. Verify clear_post_doc_snapshot zeros the ledger field cleanly
        runner.snapshot_post_doc(store=True)
        assert runner.measure_live_memory_bytes()["reuse_snapshot_bytes"] > 0
        runner.clear_post_doc_snapshot()
        assert runner.measure_live_memory_bytes()["reuse_snapshot_bytes"] == 0


@pytest.mark.parametrize("method", ["cf2_c2c_calibrated", "cf2_c2c_countonly_realloc"])
def test_p1_3_reset_cache_then_external_snapshot_restore_preserves_rope_and_bytes(method: str) -> None:
    """Regression: reset_cache() -> restore_post_doc(ext_snap) -> query_from_post_doc() with active replay
    MUST preserve exact _last_inv_freq / n_coh, bit-identical logits & tokens, and exact external reuse_snapshot_bytes."""
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method=method,
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    torch.manual_seed(1)
    doc = torch.randint(12, 240, (1, 384), dtype=torch.long)
    q = torch.cat((doc[:, 200:214], torch.randint(12, 240, (1, 10), dtype=torch.long)), dim=1)

    with ContextFoldingRunner(model, None, cfg) as runner:
        runner.prefill_doc_only(doc, chunk_size=128, take_snapshot=False)
        ext_snap = runner.snapshot_post_doc(store=False)
        assert ext_snap["reuse_snapshot_bytes"] > 0
        ncoh_before = [st._current_n_coh() for st in runner.layer_states if isinstance(st, CF2Cycle2UnifiedLayerState)]

        fresh = runner.query_from_post_doc(q, chunk_size=128, max_new_tokens=16, restore=False)
        assert fresh["diagnostics"]["replay_swaps_committed"] > 0

        # Path A: reset_cache() -> explicit restore_post_doc(ext_snap) -> query_from_post_doc(restore=False)
        runner.reset_cache()
        assert runner.measure_live_memory_bytes()["reuse_snapshot_bytes"] == 0
        runner.restore_post_doc(ext_snap)
        ncoh_after = [st._current_n_coh() for st in runner.layer_states if isinstance(st, CF2Cycle2UnifiedLayerState)]
        assert ncoh_after == ncoh_before, f"RoPE n_coh drifted after reset+restore: {ncoh_before} -> {ncoh_after}"
        for st in runner.layer_states:
            if isinstance(st, CF2Cycle2UnifiedLayerState):
                assert st._last_inv_freq is runner._inv_freq

        reuse_a = runner.query_from_post_doc(q, chunk_size=128, max_new_tokens=16, restore=False)
        assert torch.equal(fresh["last_logits"], reuse_a["last_logits"]), (
            f"External restore logits diverged (max diff={(fresh['last_logits'] - reuse_a['last_logits']).abs().max().item()})"
        )
        assert fresh["output_ids"] == reuse_a["output_ids"]
        assert reuse_a["reuse_snapshot_bytes"] == ext_snap["reuse_snapshot_bytes"] > 0
        assert reuse_a["diagnostics"]["reuse_snapshot_bytes"] == ext_snap["reuse_snapshot_bytes"]

        # Path B: reset_cache() -> query_from_post_doc(..., snapshot=ext_snap, restore=True)
        runner.reset_cache()
        reuse_b = runner.query_from_post_doc(q, chunk_size=128, max_new_tokens=16, snapshot=ext_snap, restore=True)
        assert torch.equal(fresh["last_logits"], reuse_b["last_logits"])
        assert fresh["output_ids"] == reuse_b["output_ids"]
        assert reuse_b["reuse_snapshot_bytes"] == ext_snap["reuse_snapshot_bytes"] > 0
        assert reuse_b["diagnostics"]["reuse_snapshot_bytes"] == ext_snap["reuse_snapshot_bytes"]
