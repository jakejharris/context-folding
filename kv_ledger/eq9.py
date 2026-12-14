"""Exact Eq. 9 retained-state byte budget calculator for Context Folding.

Implements the exact per-session retained-state nominal capacity formula from
Appendix E (Eq. 9) of "Context Folding Compresses KV Caches":

    B = B_log + sum_{l=0}^{L-1} [
        B_kv_bf16 * (n_sink + W) + 6 * H_kv * W + F_stat + M_l * (K_l + D) + B_res^(l)
    ]

All arithmetic is exact integer math matching the confirmatory runner in
Qwen2.5-3B-Instruct (L=36, H_kv=2, d_h=128) and SmolLM2-1.7B-Instruct
(L=24, H_kv=32, d_h=64).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelGeometry:
    """KV-cache geometry for a Transformer model."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int = 2  # BF16 = 2 bytes

    @property
    def bytes_per_kv_token_per_layer(self) -> int:
        return 2 * self.num_kv_heads * self.head_dim * self.kv_dtype_bytes

    @property
    def q4_bytes_per_slot_per_layer(self) -> int:
        # Packed 4-bit K+V (head_dim bytes for 2*head_dim nibbles) + 4 B FP16 scales (K, V) per KV head
        return self.num_kv_heads * (self.head_dim + 4)

    @property
    def full_kv_bytes_per_token(self) -> int:
        return self.num_layers * self.bytes_per_kv_token_per_layer


MODEL_PRESETS: dict[str, ModelGeometry] = {
    "qwen2.5-3b": ModelGeometry(
        name="Qwen/Qwen2.5-3B-Instruct",
        num_layers=36,
        num_kv_heads=2,
        head_dim=128,
        kv_dtype_bytes=2,
    ),
    "smollm2-1.7b": ModelGeometry(
        name="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        num_layers=24,
        num_kv_heads=32,
        head_dim=64,
        kv_dtype_bytes=2,
    ),
}


@dataclass(frozen=True)
class ArmSpec:
    """Retention metadata configuration for a Context Folding arm."""

    name: str
    paper_label: str
    drop_phase_meta: bool
    drop_unused_count_stats: bool
    is_countonly: bool
    is_calibrated: bool = True
    enable_replay: bool = True
    uses_value_residual_l0: bool = False
    protect_layer0_bf16: bool = True


ARM_PRESETS: dict[str, ArmSpec] = {
    "cf_phase": ArmSpec(
        name="cf_phase",
        paper_label="CF-Phase (4-band extension)",
        drop_phase_meta=False,
        drop_unused_count_stats=False,
        is_countonly=False,
        enable_replay=True,
    ),
    "cf_count_fixed": ArmSpec(
        name="cf_count_fixed",
        paper_label="CF-Count (fixed 44 B control)",
        drop_phase_meta=False,
        drop_unused_count_stats=False,
        is_countonly=True,
        enable_replay=True,
    ),
    "cf_count_realloc": ArmSpec(
        name="cf_count_realloc",
        paper_label="CF-Count-Realloc (default)",
        drop_phase_meta=True,
        drop_unused_count_stats=True,
        is_countonly=True,
        enable_replay=True,
    ),
    "cf_count_realloc_no_replay": ArmSpec(
        name="cf_count_realloc_no_replay",
        paper_label="CF-Count-Realloc (no replay)",
        drop_phase_meta=True,
        drop_unused_count_stats=True,
        is_countonly=True,
        enable_replay=False,
    ),
    "cf_witness": ArmSpec(
        name="cf_witness",
        paper_label="CF-Witness (L0 0 B cert.)",
        drop_phase_meta=True,
        drop_unused_count_stats=True,
        is_countonly=True,
        enable_replay=True,
    ),
    "cf_witness_val": ArmSpec(
        name="cf_witness_val",
        paper_label="CF-Witness+Val (L0 18 B res.)",
        drop_phase_meta=True,
        drop_unused_count_stats=True,
        is_countonly=True,
        enable_replay=True,
        uses_value_residual_l0=True,
    ),
}


@dataclass(frozen=True)
class LayerBudgetSpec:
    """Exact Eq. 9 byte breakdown for a single Transformer layer."""

    use_q4: bool
    n_sink: int
    window: int
    slot_cap: int
    slot_kv_bytes: int
    slot_meta_bytes: int
    fixed_stat_bytes: int
    v_res_cap: int
    v_res_bytes_per_head: int
    v_res_bytes: int
    sink_kv_bytes: int
    local_kv_bytes: int
    local_aux_bytes: int
    sparse_kv_bytes: int
    sparse_meta_bytes: int
    total_layer_bytes: int


@dataclass(frozen=True)
class Eq9Budget:
    """Complete per-session retained-state Eq. 9 budget breakdown."""

    model: str
    arm: str
    context_length: int
    budget_pct: float
    target_budget_tokens: int
    n_sink: int
    window: int
    tape_tokens: int
    tape_bytes: int
    layer0: LayerBudgetSpec
    standard_layer: LayerBudgetSpec
    num_layers: int
    total_retained_bytes: int
    target_budget_bytes: int
    full_kv_bytes_at_context: int
    compression_ratio_vs_full_kv: float
    budget_satisfied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_confirm_v08_window(target_budget_tokens: int, n_sink: int, model: ModelGeometry, shared_per_layer: int) -> int:
    """Resolve the exact local window size W used by the confirmatory runner."""
    b_tok = model.bytes_per_kv_token_per_layer
    cap_per_layer = target_budget_tokens * b_tok
    sink_kv = n_sink * b_tok
    eff_non_sink = max(16, (cap_per_layer - sink_kv - shared_per_layer) // max(1, b_tok + 6 * model.num_kv_heads))
    req_win = 256 if target_budget_tokens >= 1536 else 128
    max_win = max(16, (int(eff_non_sink * 0.45) // 16) * 16) if target_budget_tokens < 320 else req_win
    return min(req_win, max_win)


def _solve_layer_spec(
    model: ModelGeometry,
    arm: ArmSpec,
    *,
    use_q4: bool,
    uses_value_res: bool,
    n_sink: int,
    window: int,
    budget_cap_per_layer: int,
    shared_per_layer: int,
) -> LayerBudgetSpec:
    b_tok = model.bytes_per_kv_token_per_layer
    h_kv = model.num_kv_heads
    d_h = model.head_dim

    sink_kv = n_sink * b_tok
    loc_kv = window * b_tok
    loc_aux = window * 6 * h_kv
    rem_after_win = max(0, budget_cap_per_layer - sink_kv - loc_kv - loc_aux - shared_per_layer)

    full_fixed_stat = h_kv * (6 * d_h + (12 if arm.is_calibrated else 4))
    fixed_stat = h_kv * (4 * d_h + 8) if arm.drop_unused_count_stats else full_fixed_stat
    cap_fixed_stat = full_fixed_stat if (arm.is_countonly and not arm.drop_phase_meta) else fixed_stat

    slot_kv = model.q4_bytes_per_slot_per_layer if use_q4 else b_tok
    slot_meta = (12 if arm.drop_phase_meta else 22) * h_kv
    slot_total = slot_kv + slot_meta
    v_res_b_per_head = (d_h // 8) + 2 if (d_h % 8 == 0) else 0

    v_res_cap = 0
    v_res_bytes = 0
    if rem_after_win <= cap_fixed_stat:
        slot_cap = 0
        folded_bytes = 0
    else:
        folded_bytes = fixed_stat
        avail_slots = rem_after_win - cap_fixed_stat
        slot_cap = avail_slots // max(1, slot_total)
        if uses_value_res and v_res_b_per_head > 0 and slot_cap > 0:
            avail_exact = rem_after_win - folded_bytes
            m_try = avail_exact // max(1, slot_total)
            while m_try > 0:
                j_try = min(m_try, (10 * m_try) // v_res_b_per_head)
                cost_try = m_try * slot_total + j_try * h_kv * v_res_b_per_head
                if cost_try <= avail_exact:
                    slot_cap = m_try
                    v_res_cap = j_try
                    v_res_bytes = j_try * h_kv * v_res_b_per_head
                    break
                m_try -= 1
            else:
                slot_cap = 0
                v_res_cap = 0
                v_res_bytes = 0

    sp_kv = slot_cap * slot_kv
    sp_meta = slot_cap * slot_meta + loc_aux + v_res_bytes
    total_layer = sink_kv + loc_kv + sp_kv + sp_meta + folded_bytes

    return LayerBudgetSpec(
        use_q4=use_q4,
        n_sink=n_sink,
        window=window,
        slot_cap=slot_cap,
        slot_kv_bytes=slot_kv,
        slot_meta_bytes=slot_meta,
        fixed_stat_bytes=folded_bytes,
        v_res_cap=v_res_cap,
        v_res_bytes_per_head=v_res_b_per_head if uses_value_res else 0,
        v_res_bytes=v_res_bytes,
        sink_kv_bytes=sink_kv,
        local_kv_bytes=loc_kv,
        local_aux_bytes=loc_aux,
        sparse_kv_bytes=sp_kv,
        sparse_meta_bytes=sp_meta,
        total_layer_bytes=total_layer,
    )


def compute_eq9_budget(
    model: ModelGeometry | str,
    arm: ArmSpec | str,
    *,
    context_length: int,
    budget_pct: float,
    tape_tokens: int | None = None,
) -> Eq9Budget:
    """Solve Eq. 9 analytically for exact slot counts and retained bytes."""
    geom = MODEL_PRESETS[model] if isinstance(model, str) else model
    arm_spec = ARM_PRESETS[arm] if isinstance(arm, str) else arm

    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}")
    if not (0.0 < budget_pct <= 100.0):
        raise ValueError(f"budget_pct must be in (0, 100], got {budget_pct}")

    target_toks = max(1, int(round(context_length * (budget_pct / 100.0))))
    cap_per_layer = target_toks * geom.bytes_per_kv_token_per_layer
    target_total = cap_per_layer * geom.num_layers

    n_sink = 48 if target_toks >= 160 else min(48, max(16, target_toks // 4))
    eff_tape_tokens = (context_length if tape_tokens is None else tape_tokens) if arm_spec.enable_replay else 0
    tape_bytes = (3 * eff_tape_tokens + 16) if arm_spec.enable_replay else 0
    shared_per_layer = (tape_bytes + geom.num_layers - 1) // geom.num_layers if geom.num_layers > 0 else 0

    window = resolve_confirm_v08_window(target_toks, n_sink, geom, shared_per_layer)

    layer0 = _solve_layer_spec(
        geom,
        arm_spec,
        use_q4=not arm_spec.protect_layer0_bf16,
        uses_value_res=arm_spec.uses_value_residual_l0,
        n_sink=n_sink,
        window=window,
        budget_cap_per_layer=cap_per_layer,
        shared_per_layer=shared_per_layer,
    )
    std_layer = _solve_layer_spec(
        geom,
        arm_spec,
        use_q4=True,
        uses_value_res=False,
        n_sink=n_sink,
        window=window,
        budget_cap_per_layer=cap_per_layer,
        shared_per_layer=shared_per_layer,
    )

    n_std = max(0, geom.num_layers - 1)
    total_retained = tape_bytes + layer0.total_layer_bytes + n_std * std_layer.total_layer_bytes
    full_kv_bytes = context_length * geom.full_kv_bytes_per_token
    compression_ratio = full_kv_bytes / float(total_retained) if total_retained > 0 else 0.0

    satisfied = (
        total_retained <= target_total
        and (layer0.total_layer_bytes + shared_per_layer) <= cap_per_layer
        and (std_layer.total_layer_bytes + shared_per_layer) <= cap_per_layer
    )

    return Eq9Budget(
        model=geom.name,
        arm=arm_spec.name,
        context_length=context_length,
        budget_pct=budget_pct,
        target_budget_tokens=target_toks,
        n_sink=n_sink,
        window=window,
        tape_tokens=eff_tape_tokens,
        tape_bytes=tape_bytes,
        layer0=layer0,
        standard_layer=std_layer,
        num_layers=geom.num_layers,
        total_retained_bytes=total_retained,
        target_budget_bytes=target_total,
        full_kv_bytes_at_context=full_kv_bytes,
        compression_ratio_vs_full_kv=compression_ratio,
        budget_satisfied=satisfied,
    )
