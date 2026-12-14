"""Rule-12 unit, strict physical-byte, and mutation tests for `cf2_c2c_countonly_realloc`."""

from __future__ import annotations

import argparse

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.runner import build_arg_parser, build_policy_config, resolve_geometry_for_length, resolve_live_memory_accounting
from benchmarks.stats import DEFAULT_TARGET_METHODS
from src.baselines import CF2Cycle2UnifiedLayerState
from src.config import (
    STRICT_PHYSICAL_BYTE_METHODS,
    VALID_METHODS,
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner


def _make_tiny_qwen(num_layers: int = 3, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 64) -> Qwen2ForCausalLM:
    torch.manual_seed(20261212)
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


def test_countonly_realloc_registered_everywhere() -> None:
    assert "cf2_c2c_countonly_realloc" in VALID_METHODS
    assert "cf2_c2c_countonly_realloc" in STRICT_PHYSICAL_BYTE_METHODS
    assert "cf2_c2c_countonly_realloc" in DEFAULT_TARGET_METHODS

    geom = resolve_geometry_for_length(
        method="cf2_c2c_countonly_realloc",
        budget_pct=15.0,
        target_length=4096,
        n_sink=16,
        window=128,
        page_size=128,
        span_len=24,
        spans_per_page=3,
        sparse_cap_override=None,
    )
    args = build_arg_parser().parse_args(["--methods", "cf2_c2c_countonly_realloc", "--lengths", "4096"])
    cfg = build_policy_config(FoldPolicyConfig, "cf2_c2c_countonly_realloc", geom, args)
    assert cfg.method == "cf2_c2c_countonly_realloc"
    assert cfg.is_cf2_c2_unified
    assert cfg.uses_c2_countonly
    assert cfg.uses_c2_countonly_realloc
    assert cfg.uses_tape_replay
    assert cfg.uses_uint24_tape
    assert cfg.alpha == 1.0


@pytest.mark.parametrize(
    "name,num_layers,num_kv_heads,head_dim,target_toks",
    [
        ("Qwen2.5-3B-4K-15pct", 36, 2, 128, 614),
        ("Qwen2.5-3B-16K-12.5pct", 36, 2, 128, 2048),
        ("SmolLM2-1.7B-4K-25pct", 24, 32, 64, 1024),
    ],
)
def test_countonly_realloc_frees_10B_per_head_and_strictly_increases_slots(
    name: str, num_layers: int, num_kv_heads: int, head_dim: int, target_toks: int
) -> None:
    cfg_full = FoldPolicyConfig(method="cf2_c2c_calibrated", target_budget_tokens=target_toks, strict_byte_match=True, alpha=1.0)
    cfg_fixed = FoldPolicyConfig(method="cf2_c2c_countonly", target_budget_tokens=target_toks, strict_byte_match=True, alpha=1.0)
    cfg_re = FoldPolicyConfig(method="cf2_c2c_countonly_realloc", target_budget_tokens=target_toks, strict_byte_match=True, alpha=1.0)

    b_full = compute_memory_budget(cfg_full, num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim, kv_dtype_bytes=2)
    b_fixed = compute_memory_budget(cfg_fixed, num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim, kv_dtype_bytes=2)
    b_re = compute_memory_budget(cfg_re, num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim, kv_dtype_bytes=2)

    assert_budget_compliance(b_full)
    assert_budget_compliance(b_fixed)
    assert_budget_compliance(b_re)
    # Rule-12 negative control: adding +1 extra slot MUST exceed target_budget_bytes_per_layer!
    with pytest.raises(AssertionError):
        assert_budget_compliance(b_re, extra_sparse_tokens=1)

    # Identical target byte ceiling B_target!
    assert b_re["target_budget_bytes"] == b_full["target_budget_bytes"] == b_fixed["target_budget_bytes"]
    assert b_re["total_retained_bytes"] <= b_re["target_budget_bytes"]

    # Exact 10 B/head freed per slot (20 B/slot on 2-head Qwen2.5-3B; 320 B/slot on 32-head SmolLM2)!
    expected_saved = 10 * num_kv_heads
    assert b_full["v2_std_spec"]["slot_meta_bytes"] - b_re["v2_std_spec"]["slot_meta_bytes"] == expected_saved
    assert b_full["v2_layer0_spec"]["slot_meta_bytes"] - b_re["v2_layer0_spec"]["slot_meta_bytes"] == expected_saved
    assert b_re["v2_std_spec"]["drop_phase_meta"] is True
    assert b_re["v2_layer0_spec"]["drop_phase_meta"] is True

    # Fixed-layout countonly has IDENTICAL slots to full CF; realloc has STRICTLY MORE slots on BOTH L0 and L1..L-1!
    assert b_fixed["v2_std_spec"]["slot_cap"] == b_full["v2_std_spec"]["slot_cap"]
    assert b_fixed["v2_layer0_spec"]["slot_cap"] == b_full["v2_layer0_spec"]["slot_cap"]
    assert b_re["v2_std_spec"]["slot_cap"] > b_full["v2_std_spec"]["slot_cap"], f"{name}: std slots did not increase"
    assert b_re["v2_layer0_spec"]["slot_cap"] > b_full["v2_layer0_spec"]["slot_cap"], f"{name}: L0 slots did not increase"


def test_countonly_realloc_e2e_strict_physical_bytes_and_conservation() -> None:
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method="cf2_c2c_countonly_realloc",
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    torch.manual_seed(77)
    doc_ids = torch.randint(12, 240, (1, 384), dtype=torch.long)
    # Query shares exact n-grams with middle of doc to force active CSR replay!
    query_ids = torch.cat([doc_ids[:, 100:112], torch.randint(12, 240, (1, 12), dtype=torch.long)], dim=1)

    with ContextFoldingRunner(model, None, cfg) as runner:
        out = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=20, chunk_size=128)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["live_retained_bytes"] == diag["live_unique_storage_bytes"]
        assert diag["live_unique_storage_bytes"] <= diag["ledger_budget_bytes"] <= runner.budget["target_budget_bytes"]
        assert diag["replay_aborts"] == 0

        # Verify benchmark runner strict export check also passes cleanly!
        mem_export = resolve_live_memory_accounting(
            "cf2_c2c_countonly_realloc",
            actual_length=int(doc_ids.shape[1] + query_ids.shape[1]),
            out=out,
            budget_info=runner.budget,
            num_layers=runner.num_layers,
        )
        assert mem_export["live_retained_bytes"] == diag["live_retained_bytes"]

        # Verify phase metadata tensors are NEVER allocated AND exact mass conservation holds!
        for st in runner.layer_states:
            assert isinstance(st, CF2Cycle2UnifiedLayerState)
            assert st.drop_phase_meta is True
            assert st.slot_pos_spread is None
            assert st.slot_r2_band is None
            assert st.fold_weight_sum_t is None
            assert st.live_retained_bytes() == st.expected_live_bytes()
            mass_h, committed = st.mass_conservation_per_head()
            assert torch.equal(mass_h, torch.full_like(mass_h, committed))

        # Also test streaming perplexity & forward_logits under strict physical byte enforcement!
        ppl_out = runner.evaluate_perplexity(doc_ids, eval_start=256, chunk_size=128)
        assert ppl_out["diagnostics"]["budget_satisfied"] is True
        logits = runner.forward_logits(doc_ids[:, :256], chunk_size=128)
        assert logits.shape == (1, 256, 256)


def test_rule12_mutation_unledgered_phase_meta_or_hidden_buffer_fails_strict_byte_gate() -> None:
    """Rule-12: Re-introducing slot_r2_band or attaching any hidden tensor MUST immediately fail verify_strict_byte_invariants."""
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method="cf2_c2c_countonly_realloc",
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    doc_ids = torch.randint(12, 240, (1, 320), dtype=torch.long)
    query_ids = torch.randint(12, 240, (1, 16), dtype=torch.long)

    with ContextFoldingRunner(model, None, cfg) as runner:
        _ = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=8, chunk_size=128)
        # Clean state passes
        runner.verify_strict_byte_invariants(stage="clean_check")

        st0 = runner.layer_states[0]
        assert isinstance(st0, CF2Cycle2UnifiedLayerState)

        # Mutation 1: Re-allocate unused slot_r2_band -> MUST raise RuntimeError!
        st0.slot_r2_band = torch.zeros((st0.num_kv_heads, st0.active_slot_len, 4), dtype=torch.float16)
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutated_r2")
        st0.slot_r2_band = None

        # Mutation 2: Attach an uncounted private tensor buffer -> MUST raise RuntimeError!
        st0._hidden_leak = torch.zeros((16,), dtype=torch.float32)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutated_hidden")
        delattr(st0, "_hidden_leak")

        # Mutation 3: Oversized backing-storage view on slot_score -> MUST raise RuntimeError!
        orig_score = st0.slot_score
        assert orig_score is not None
        big = torch.zeros((orig_score.shape[0], orig_score.shape[1] + 64), dtype=orig_score.dtype)
        big[:, : orig_score.shape[1]].copy_(orig_score)
        st0.slot_score = big[:, : orig_score.shape[1]]
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutated_view")
        st0.slot_score = orig_score
        runner.verify_strict_byte_invariants(stage="restored_check")


@pytest.mark.parametrize("method", ["cf2_c2c_calibrated", "cf2_c2c_countonly", "cf2_c2c_countonly_realloc", "keydiff"])
def test_p1_4_csr_router_static_storage_accounting_consistent_across_arms(method: str) -> None:
    """Regression: CSR router NumPy lookup arrays MUST be explicitly accounted in diagnostics & memory reports."""
    import numpy as np
    from src.math_core import csr_lut_static_bytes

    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method=method,
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    torch.manual_seed(1404)
    doc_ids = torch.randint(12, 240, (1, 384), dtype=torch.long)
    query_ids = torch.cat([doc_ids[:, 100:112], torch.randint(12, 240, (1, 12), dtype=torch.long)], dim=1)

    with ContextFoldingRunner(model, None, cfg) as runner:
        out = runner.prefill_doc_then_query(doc_ids, query_ids, max_new_tokens=8, chunk_size=128)
        diag = out["diagnostics"]
        live = runner.measure_live_memory_bytes()
        expected_router_b = sum(
            int(v.nbytes) for v in runner._tok_gram_cache.values() if isinstance(v, np.ndarray)
        )
        assert expected_router_b == csr_lut_static_bytes(runner._tok_gram_cache)

        if method == "keydiff":
            assert expected_router_b == 0
            assert diag["router_static_bytes"] == 0
        else:
            assert expected_router_b > 0
            assert diag["router_static_bytes"] == expected_router_b

        assert diag["kv_and_tape_retained_bytes"] == diag["live_retained_bytes"] == live["live_retained_bytes"]
        assert diag["router_static_bytes"] == live["router_static_bytes"]
        assert diag["kv_tape_plus_router_bytes"] == diag["kv_and_tape_retained_bytes"] + diag["router_static_bytes"]
        assert diag["static_overhead_bytes"] >= diag["router_static_bytes"]
        assert diag["byte_budget_scope"] == "kv_and_tape_excluding_static_router_luts"

        mem_export = resolve_live_memory_accounting(
            method,
            actual_length=int(doc_ids.shape[1] + query_ids.shape[1]),
            out=out,
            budget_info=runner.budget,
            num_layers=runner.num_layers,
        )
        assert mem_export["kv_and_tape_retained_bytes"] == diag["kv_and_tape_retained_bytes"]
        assert mem_export["router_static_bytes"] == diag["router_static_bytes"]
        assert mem_export["kv_tape_plus_router_bytes"] == diag["kv_tape_plus_router_bytes"]
