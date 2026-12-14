"""Exact Eq. 9 byte calculator tests against frozen Appendix E values (context-folding.pdf)."""

from __future__ import annotations

import pytest

from kv_ledger.eq9 import ARM_PRESETS, MODEL_PRESETS, compute_eq9_budget


@pytest.mark.parametrize(
    ("model", "length", "pct", "arm", "expected_target", "expected_ledger", "expected_l0", "expected_res", "expected_std", "expected_tape"),
    [
        # Qwen2.5-3B-Instruct 4K (15% cap = 22,634,496 B)
        ("qwen2.5-3b", 4096, 15.0, "cf_phase", 22_634_496, 22_633_212, 416, 0, 1445, 12_304),
        ("qwen2.5-3b", 4096, 15.0, "cf_count_fixed", 22_634_496, 22_633_212, 416, 0, 1445, 12_304),
        ("qwen2.5-3b", 4096, 15.0, "cf_count_realloc", 22_634_496, 22_632_264, 425, 0, 1547, 12_304),
        ("qwen2.5-3b", 4096, 15.0, "cf_count_realloc_no_replay", 22_634_496, 22_630_040, 425, 0, 1548, 0),
        ("qwen2.5-3b", 4096, 15.0, "cf_witness", 22_634_496, 22_632_264, 425, 0, 1547, 12_304),
        ("qwen2.5-3b", 4096, 15.0, "cf_witness_val", 22_634_496, 22_632_196, 417, 231, 1547, 12_304),
        # Qwen2.5-3B-Instruct 16K (12.5% cap = 75,497,472 B)
        ("qwen2.5-3b", 16384, 12.5, "cf_phase", 75_497_472, 75_488_704, 1666, 0, 5778, 49_168),
        ("qwen2.5-3b", 16384, 12.5, "cf_count_realloc", 75_497_472, 75_487_840, 1698, 0, 6181, 49_168),
        ("qwen2.5-3b", 16384, 12.5, "cf_count_realloc_no_replay", 75_497_472, 75_491_168, 1700, 0, 6186, 0),
        ("qwen2.5-3b", 16384, 12.5, "cf_witness", 75_497_472, 75_487_840, 1698, 0, 6181, 49_168),
        ("qwen2.5-3b", 16384, 12.5, "cf_witness_val", 75_497_472, 75_488_688, 1667, 926, 6181, 49_168),
        # SmolLM2-1.7B-Instruct 4K (15% cap = 120,717,312 B)
        ("smollm2-1.7b", 4096, 15.0, "cf_phase", 120_717_312, 120_666_448, 399, 0, 1232, 12_304),
        ("smollm2-1.7b", 4096, 15.0, "cf_count_realloc", 120_717_312, 120_683_792, 414, 0, 1388, 12_304),
        ("smollm2-1.7b", 4096, 15.0, "cf_count_realloc_no_replay", 120_717_312, 120_671_488, 414, 0, 1388, 0),
        ("smollm2-1.7b", 4096, 15.0, "cf_witness_val", 120_717_312, 120_682_832, 399, 399, 1388, 12_304),
    ],
)
def test_eq9_matches_appendix_e_byte_for_byte(
    model: str,
    length: int,
    pct: float,
    arm: str,
    expected_target: int,
    expected_ledger: int,
    expected_l0: int,
    expected_res: int,
    expected_std: int,
    expected_tape: int,
) -> None:
    b = compute_eq9_budget(model, arm, context_length=length, budget_pct=pct)
    assert b.budget_satisfied is True
    assert b.target_budget_bytes == expected_target
    assert b.total_retained_bytes == expected_ledger
    assert b.total_retained_bytes <= b.target_budget_bytes
    assert b.layer0.slot_cap == expected_l0
    assert b.layer0.v_res_cap == expected_res
    assert b.standard_layer.slot_cap == expected_std
    assert b.tape_bytes == expected_tape


def test_realloc_reinvests_phase_bytes_into_more_standard_leaders() -> None:
    """Paper Fig. 1(b): Qwen2.5-3B 4K Realloc holds 7.1% more standard leaders (1,547 vs 1,445)."""
    phase = compute_eq9_budget("qwen2.5-3b", "cf_phase", context_length=4096, budget_pct=15.0)
    realloc = compute_eq9_budget("qwen2.5-3b", "cf_count_realloc", context_length=4096, budget_pct=15.0)
    witness_val = compute_eq9_budget("qwen2.5-3b", "cf_witness_val", context_length=4096, budget_pct=15.0)

    gain_pct = 100.0 * (realloc.standard_layer.slot_cap - phase.standard_layer.slot_cap) / phase.standard_layer.slot_cap
    assert abs(gain_pct - 7.0588) < 0.05
    # CF-Witness+Val trades 8 Layer 0 slots (425 -> 417) for 231 residuals and ends 68 B below Realloc.
    assert realloc.layer0.slot_cap - witness_val.layer0.slot_cap == 8
    assert witness_val.layer0.v_res_cap == 231
    assert realloc.total_retained_bytes - witness_val.total_retained_bytes == 68


def test_compression_ratios_and_invalid_inputs() -> None:
    q4k = compute_eq9_budget("qwen2.5-3b", "cf_count_realloc", context_length=4096, budget_pct=15.0)
    q16k = compute_eq9_budget("qwen2.5-3b", "cf_count_realloc", context_length=16384, budget_pct=12.5)
    assert abs(q4k.compression_ratio_vs_full_kv - 6.67) < 0.02
    assert abs(q16k.compression_ratio_vs_full_kv - 8.00) < 0.01

    with pytest.raises(ValueError):
        compute_eq9_budget("qwen2.5-3b", "cf_count_realloc", context_length=0, budget_pct=15.0)
    with pytest.raises(ValueError):
        compute_eq9_budget("qwen2.5-3b", "cf_count_realloc", context_length=4096, budget_pct=0.0)
    assert set(MODEL_PRESETS) == {"qwen2.5-3b", "smollm2-1.7b"}
    assert len(ARM_PRESETS) == 6
