"""Rule-12 strict physical-byte, mutation, snapshot inv_freq_backup, and Realloc-no-replay tests (Review P0-07, P0-10, P0-12)."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.runner import build_arg_parser, build_policy_config, resolve_geometry_for_length, resolve_live_memory_accounting
from benchmarks.stats import DEFAULT_TARGET_METHODS
from src.baselines import CF2Cycle2UnifiedLayerState, H2OQ4LayerState, unique_storage_bytes
from src.config import (
    STRICT_PHYSICAL_BYTE_METHODS,
    VALID_METHODS,
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner


def _make_tiny_qwen(num_layers: int = 3, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 64) -> Qwen2ForCausalLM:
    torch.manual_seed(20261216)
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


ALL_PHASE_C_STRICT_ARMS = (
    "cf2_c2c_calibrated",
    "cf2_c2c_countonly",
    "cf2_c2c_no_replay",
    "cf2_c2c_countonly_realloc",
    "cf2_c2c_countonly_realloc_no_replay",
    "h2o_q4",
    "h2o_q4_replay",
    "cf3_count_witness_l0",
    "cf3_count_witness_l0_value",
)


def test_all_phase_c_arms_registered_in_strict_physical_byte_methods() -> None:
    for m in ALL_PHASE_C_STRICT_ARMS:
        assert m in VALID_METHODS, f"{m} missing from VALID_METHODS"
        assert m in STRICT_PHYSICAL_BYTE_METHODS, f"{m} missing from STRICT_PHYSICAL_BYTE_METHODS"
    assert "cf2_c2c_countonly_realloc_no_replay" in DEFAULT_TARGET_METHODS


@pytest.mark.parametrize("method", ALL_PHASE_C_STRICT_ARMS)
def test_strict_physical_bytes_and_rule12_mutations_for_every_phase_c_arm(method: str) -> None:
    """Every Phase C arm must satisfy `unique == live == expected <= ledger <= target` and fail closed on
    BOTH an unledgered private tensor AND an oversized storage view."""
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method=method,
        n_sink=16,
        window=64,
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    torch.manual_seed(515)
    doc_ids = torch.randint(12, 240, (1, 384), dtype=torch.long)
    query_ids = torch.cat([doc_ids[:, 110:124], torch.randint(12, 240, (1, 10), dtype=torch.long)], dim=1)

    with ContextFoldingRunner(model, None, cfg) as runner:
        out = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=12, chunk_size=128)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["live_retained_bytes"] == diag["live_unique_storage_bytes"] > 0
        assert diag["live_unique_storage_bytes"] <= diag["ledger_budget_bytes"] <= runner.budget["target_budget_bytes"]

        # Verify runner export path matches
        mem_export = resolve_live_memory_accounting(
            method,
            actual_length=int(doc_ids.shape[1] + query_ids.shape[1]),
            out=out,
            budget_info=runner.budget,
            num_layers=runner.num_layers,
        )
        assert mem_export["live_retained_bytes"] == diag["live_retained_bytes"]

        # Clean check passes
        runner.verify_strict_byte_invariants(stage="clean")

        st0 = runner.layer_states[0]
        # Rule-12 Mutation 1: unledgered private tensor MUST fail!
        st0._unledgered_private = torch.zeros((4,), dtype=torch.float32)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutated_private")
        delattr(st0, "_unledgered_private")

        # Rule-12 Mutation 2: oversized storage view on an existing live tensor MUST fail!
        if isinstance(st0, CF2Cycle2UnifiedLayerState):
            assert st0.slot_score is not None
            orig = st0.slot_score
            big = torch.zeros((orig.shape[0], orig.shape[1] + 32), dtype=orig.dtype)
            big[:, : orig.shape[1]].copy_(orig)
            st0.slot_score = big[:, : orig.shape[1]]
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="mutated_view")
            st0.slot_score = orig
        elif isinstance(st0, H2OQ4LayerState):
            assert st0.hh_cum_score is not None
            orig = st0.hh_cum_score
            big = torch.zeros((orig.shape[0], orig.shape[1] + 32), dtype=orig.dtype)
            big[:, : orig.shape[1]].copy_(orig)
            st0.hh_cum_score = big[:, : orig.shape[1]]
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="mutated_view")
            st0.hh_cum_score = orig

        # Restored state passes cleanly again
        runner.verify_strict_byte_invariants(stage="restored")


def test_realloc_no_replay_reinvests_tape_and_phase_meta_cleanly() -> None:
    """Verify H5 arm `cf2_c2c_countonly_realloc_no_replay` frees tape + phase meta into slots under strict bytes."""
    geom = resolve_geometry_for_length(
        method="cf2_c2c_countonly_realloc_no_replay",
        budget_pct=15.0,
        target_length=4096,
        n_sink=16,
        window=128,
        page_size=128,
        span_len=24,
        spans_per_page=3,
        sparse_cap_override=None,
    )
    args = build_arg_parser().parse_args(["--methods", "cf2_c2c_countonly_realloc_no_replay", "--lengths", "4096"])
    cfg = build_policy_config(FoldPolicyConfig, "cf2_c2c_countonly_realloc_no_replay", geom, args)
    assert cfg.is_cf2_c2_unified
    assert cfg.uses_c2_countonly
    assert cfg.uses_c2_countonly_realloc
    assert not cfg.uses_tape_replay
    assert not cfg.uses_uint24_tape

    for tok in (614, 2048):
        b_rep = compute_memory_budget(
            FoldPolicyConfig(method="cf2_c2c_countonly_realloc", target_budget_tokens=tok, strict_byte_match=True, alpha=1.0),
            num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2,
        )
        b_nr = compute_memory_budget(
            FoldPolicyConfig(method="cf2_c2c_countonly_realloc_no_replay", target_budget_tokens=tok, strict_byte_match=True, alpha=1.0),
            num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2,
        )
        assert b_nr["v2_tape_ring_bytes"] == 0
        assert b_nr["cf2_replay_max_tokens"] == 0
        assert b_nr["budget_satisfied"] is True
        assert_budget_compliance(b_nr)
        assert b_nr["v2_std_spec"]["slot_cap"] > b_rep["v2_std_spec"]["slot_cap"]
        with pytest.raises(AssertionError):
            assert_budget_compliance(b_nr, extra_sparse_tokens=1)


def test_snapshot_post_doc_explicitly_counts_inv_freq_backup_bytes() -> None:
    """Review P0-10 fix: `snapshot_post_doc()` MUST include `inv_freq_backup` clone bytes in `snapshot_bytes`."""
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method="cf2_c2c_calibrated",
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    doc_ids = torch.randint(12, 240, (1, 256), dtype=torch.long)
    with ContextFoldingRunner(model, None, cfg) as runner:
        doc_info = runner.prefill_doc_only(doc_ids, chunk_size=128, take_snapshot=True)
        snap = runner._post_doc_snapshot
        assert snap is not None
        for ls in snap["layer_snapshots"]:
            inv_b = ls["inv_freq_backup"]
            assert inv_b is not None
            inv_nbytes = int(inv_b.numel() * inv_b.element_size())
            assert inv_nbytes > 0
            tensors_only = unique_storage_bytes([t for t in ls["tensors"].values() if t is not None])
            assert ls["snapshot_bytes"] == tensors_only + inv_nbytes, (
                f"inv_freq_backup ({inv_nbytes} B) was omitted from layer snapshot_bytes!"
            )
        assert doc_info["reuse_snapshot_bytes"] == snap["reuse_snapshot_bytes"]
