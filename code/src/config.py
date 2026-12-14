"""Configuration and exact byte-budget accounting for Training-Free Context Folding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

ORACLE_AND_BASELINE_METHODS = (
    "full_kv",
    "streaming_llm",
    "streaming_rerotated",
    "h2o_online",
    "h2o_age_norm",
    "h2o_q4",
    "h2o_q4_replay",
    "kvmerger_cosine",
    "d2o_merge",
    "kivi_2bit",
    "keydiff",
    "turboquant",
    "turboquant_fifo",
    "turboquant_l0_bf16",
    "turboquant_l0_bf16_fifo",
    "attention_matching",
    "token_topk_surprise",
    "snapkv_pooled",
    "snapkv_maxpool5",
    "fixed_grid_ablation",
    "quest_fixed_block",
    "quest_query_aware",
)

V2_METHODS = (
    "v2_bf16",
    "v2_rht_q4",
    "v2_tape_replay",
    "v2_full",
)

CF2_SAFE_METHODS = (
    "cf2_safe_int8",
    "cf2_int8_pure_ward",
)

CF2_UNIFIED_METHODS = (
    "cf2_q4_unified",
    "cf2_q4_ward_heavy",
)

CF2_CYCLE2_METHODS = (
    "cf2_c2a_elastic",
    "cf2_c2b_unified",
    "cf2_c2c_calibrated",
    "cf2_c2c_surp",
)

CF2_CYCLE2_ABLATION_METHODS = (
    "cf2_c2c_no_replay",
    "cf2_c2c_logn_only",
    "cf2_c2c_countonly",
    "cf2_c2c_countonly_realloc",
    "cf2_c2c_countonly_realloc_no_replay",
    "cf2_replay_only",
)

CF3_METHODS = (
    "cf3_count_witness_l0",
    "cf3_count_witness_l0_value",
)

CONTEXT_FOLDING_METHODS = (
    "fold_only",
    "sparse_only",
    "hybrid_mean",
    "hybrid_stein",
    "hybrid_delta",
    "hybrid_novel",
) + V2_METHODS + CF2_SAFE_METHODS + CF2_UNIFIED_METHODS + CF2_CYCLE2_METHODS + CF2_CYCLE2_ABLATION_METHODS + CF3_METHODS

VALID_METHODS = ORACLE_AND_BASELINE_METHODS + CONTEXT_FOLDING_METHODS

# Single authoritative registry for strict physical-byte comparators enforced across
# runtime prefill/fit/doc_end/decode/forward_logits and benchmark record export.
STRICT_PHYSICAL_BYTE_METHODS: tuple[str, ...] = (
    "keydiff",
    "turboquant",
    "turboquant_fifo",
    "turboquant_l0_bf16",
    "turboquant_l0_bf16_fifo",
    "attention_matching",
    "h2o_q4",
    "h2o_q4_replay",
    "cf2_replay_only",
    "cf2_c2c_calibrated",
    "cf2_c2c_countonly",
    "cf2_c2c_no_replay",
    "cf2_c2c_countonly_realloc",
    "cf2_c2c_countonly_realloc_no_replay",
    "cf3_count_witness_l0",
    "cf3_count_witness_l0_value",
)

HYBRID_METHODS = (
    "fold_only",
    "hybrid_mean",
    "hybrid_stein",
    "hybrid_delta",
    "hybrid_novel",
) + V2_METHODS + CF2_SAFE_METHODS + CF2_UNIFIED_METHODS + CF2_CYCLE2_METHODS + CF2_CYCLE2_ABLATION_METHODS + CF3_METHODS

ATOMIC_SPAN_METHODS = (
    "sparse_only",
    "hybrid_mean",
    "hybrid_stein",
    "hybrid_delta",
    "hybrid_novel",
    "fixed_grid_ablation",
    "quest_fixed_block",
)

BOLTZMANN_VARIANTS = (
    "default",
    "boltzmann_mixture",
    "hierarchical_boltzmann",
)

SURPRISE_SCORERS = (
    "auto",
    "model_consensus",
    "causal_surprisal",
    "v_norm",
    "kv_mahalanobis",
    "local_attn_salience",
    "local_attn_peak",
    "local_attn_blend",
)


@dataclass
class FoldPolicyConfig:
    method: str = "full_kv"

    # Core geometry
    n_sink: int = 16
    window: int = 512            # Hard ceiling on post-step active local window W_local
    page_size: int = 128         # Requested page size B in {64, 128, 256}
    span_len: int = 24           # Atomic contiguous span length S in [1, 32] (24 covers full [Key]->[Value] clauses)
    spans_per_page: int = 3      # K disjoint spans retained per page (compaction enforces exact global sparse_cap)
    sparse_cap: int = 512        # Max exact sparse KV tokens per layer (before strict_byte_match deduction)
    strict_byte_match: bool = True
    target_budget_tokens: Optional[int] = None  # Total active KV token-equivalent budget

    # Span selection & compaction ablation switches
    use_global_sigma_ref: bool = True    # False -> page-local Z-score negative control
    use_causal_envelope: bool = True     # False -> raw token score without envelope
    envelope_decay: float = 0.85
    use_asymmetric_kernel: bool = False  # False -> uniform box filter over S (preserves trailing digits equally)
    use_page_stitch: bool = True         # False -> zero cross-page boundary stitch
    span_selector: str = "dp"            # "dp" | "greedy" | "fixed_grid"
    atomic_compaction: bool = True       # False -> token-wise compaction negative control
    age_slope: float = 1e-7              # 1e-5 -> over-aggressive age penalty control
    sal_lambda: float = 0.35

    # Folded associative / cumulant state knobs
    alpha: float = 0.9999
    beta: float = 0.25
    gamma_fold: float = 1.0              # Calibrated LSE gain (0.0 => exact 0-ULP bypass)
    kappa_tail: float = 0.50             # Variance coeff in 0.5 * kappa_tail * sigma_q^2 (1.0 = Gaussian, 0.50 = damped)
    tau_cap: float = 6.0
    sharp_gate: float = 0.0              # Optional retrieval-head sharpness gate in [0.0, 0.99]
    n_lse_cap: Optional[float] = None    # None = true decayed mass; 2048.0 = ERNIE DSA cap
    state_dtype: str = "float32"         # "float32" or "bfloat16" storage accounting for matrix states
    novel_variant: str = "default"       # "default" -> Ward-merged Boltzmann prototype mixture

    # Architectural, Boltzmann prototype, salience & canonical baseline parameters
    head_selection_mode: str = "model_consensus"  # "model_consensus" | "per_kv_head" | "layer_shared"
    consensus_surprisal_weight: float = 1.0       # Blend weight on Causal Self-Information vs Top-25%-Head Attn
    snapkv_obs_window: int = 32
    snapkv_pool_kernel: int = 5          # Canonical SnapKV max_pool1d kernel_size=5
    snapkv_pool_type: str = "maxpool"    # "maxpool" | "avgpool"
    quest_block_size: int = 16
    quest_skip_first_k_layers: int = 0   # Optional Quest skip-first-k full-attention layers
    boltz_num_prototypes: int = 0        # 0 => auto-size via boltz_proto_fraction; >0 => explicit M_c
    boltz_proto_fraction: float = 0.20   # Auto fraction of non-local token budget allocated to prototypes
    boltz_kv_dtype: str = "bfloat16"     # "bfloat16" (matches KV cache dtype) or "float32"
    surprise_scorer: str = "auto"        # "auto" | "model_consensus" | "causal_surprisal" | "v_norm" | ...
    local_attn_delta_min: int = 2        # Minimum causal offset Delta for non-adjacent local attention salience

    # Context Folding 2.0 parameters
    v2_window_hot: int = 128             # Tier-0 hot uncompressed BF16 window W_hot
    v2_core_fraction: float = 0.70       # Fraction of Tier-1 bytes allocated to Shared Viterbi Clause Core (rest = Private HH)
    v2_use_op_ward: bool = True          # Toggle Theorem 2 Operator-Norm Ward vs classic Spectral-RoPE cosine Ward
    v2_op_ward_alpha_v: float = 0.50     # Value-dispersion weight alpha_v in Operator-Norm Ward merge cost
    v2_surprisal_mode: str = "proxy_b2"  # "proxy_b2" (fast dynamic doc-vocab + tail sketch/cumulant) | "exact"
    v2_protect_layer0_bf16: bool = True  # Keep Layer-0 Tier-1/Tier-2 unquantized BF16/FP32 against Qwen2.5 Layer-0 key outliers
    v2_viterbi_beta_open: float = 0.85   # Hysteresis clause-opening penalty in 2-state Viterbi DP
    v2_max_clause_len: int = 48          # Maximum single clause length before clean boundary split
    v2_tape_ring_tokens: int = 4608      # Bounded model-wide int32 token-ID ring capacity (4608 * 4 + 16 = 18,448 B)
    v2_replay_max_pages: int = 2         # Max 128-token old pages replayed at read time (k in 1..2)
    v2_replay_warmup: int = 64           # Bounded causal left warm-up tokens for deep-layer native KV replay

    # Fable 48/48 Real-Head Winner: CF2-Safe INT8 parameters (zero logits_to_keep=0!)
    cf2_tape_tokens: int = 4096          # 3 B/token uint24 ring (4096 * 3 + 16 = 12,304 B = 12.0 KiB)
    cf2_window_tokens: int = 256         # Base BF16 recency window
    cf2_page_reserve_tokens: int = 107   # Extra BF16 window while idle, demand-paged spans on query page fault
    cf2_num_protos: int = 125            # INT8 v1 Ward-Boltzmann prototypes per head (kappa=0.5, dynamic N_coh(T))
    cf2_dynamic_n_coh: bool = True       # Fable Theorem 3 dynamic N_coh(T) RoPE coherent-plane split
    cf2_max_seq_len: Optional[int] = None  # Optional explicit max_seq_len for dynamic uint24 TokenTape (> 4096)

    # TurboQuant strict-byte comparator knobs
    turboquant_mse_bits: int = 2         # {2, 3}: b+1 packed bits/key coord, b packed bits/value coord
    turboquant_overflow: str = "error"   # "error" (pure fail-closed) | "fifo" (labeled turboquant_fifo)
    turboquant_seed: int = 20261210      # Deterministic seed for runner-owned Haar R and Gaussian S

    # Attention Matching strict-byte comparator knobs (arXiv:2602.16284v2)
    am_profile: str = "repeat_box_v3"    # "repeat_box_v3" (R3 steelman) or "context_nnls_v2" (R2 historical)
    am_ref_source: Optional[str] = None  # "repeat" or "context" (resolved from am_profile if None)
    am_mass_shift: Optional[str] = None  # "per_row" or "global" (resolved from am_profile if None)
    am_beta_min: Optional[float] = None  # Lower bias bound (-3.0 for repeat_box_v3, None for context_nnls_v2)
    am_beta_max: Optional[float] = None  # Upper bias bound (+3.0 for repeat_box_v3, None for context_nnls_v2)
    am_pg_iters: int = 2                 # Projected gradient updates for bounded mass LS
    am_preserve_prefix: Optional[bool] = None  # Preserve exact chat prefix (True for repeat_box_v3)
    am_prefix_tokens: int = 0            # Planned exact chat prefix length S (37 Qwen, 36 SmolLM2, 0 if none)
    am_use_row_max_arena: Optional[bool] = None  # Include aligned FP32 row_max vector A'=A+align8(4r)
    am_live_tail_window: int = 160       # Exact live-tail slots W reserved for query + decode tokens
    am_max_doc_tokens: int = 4160        # Planned document length bound T_max (4K prompt tolerance bound)
    am_fit_tile_size: int = 512          # Streaming tile size for RMS selection, mass fit, and thin QR
    am_nnls_eps: float = 1e-12           # Positive mass floor for unbounded NNLS beta = log(max(w, eps))

    def __post_init__(self) -> None:
        if self.method not in VALID_METHODS:
            raise ValueError(f"Unsupported method '{self.method}'. Valid: {VALID_METHODS}")
        if self.span_selector not in ("dp", "greedy", "fixed_grid"):
            raise ValueError(f"Unsupported span_selector '{self.span_selector}'")
        if self.state_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"Unsupported state_dtype '{self.state_dtype}'")
        if self.boltz_kv_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"Unsupported boltz_kv_dtype '{self.boltz_kv_dtype}'")
        if self.head_selection_mode not in ("model_consensus", "per_kv_head", "layer_shared"):
            raise ValueError(f"Unsupported head_selection_mode '{self.head_selection_mode}'")
        if not (0.0 <= self.consensus_surprisal_weight <= 1.0):
            raise ValueError(f"consensus_surprisal_weight must be in [0.0, 1.0], got {self.consensus_surprisal_weight}")
        if self.surprise_scorer not in SURPRISE_SCORERS:
            raise ValueError(f"Unsupported surprise_scorer '{self.surprise_scorer}'")
        if self.snapkv_pool_type not in ("maxpool", "avgpool"):
            raise ValueError(f"Unsupported snapkv_pool_type '{self.snapkv_pool_type}'")
        if self.boltz_num_prototypes < 0:
            raise ValueError(f"boltz_num_prototypes must be >= 0, got {self.boltz_num_prototypes}")
        if not (0.05 <= self.boltz_proto_fraction <= 0.90):
            raise ValueError(f"boltz_proto_fraction must be in [0.05, 0.90], got {self.boltz_proto_fraction}")
        if self.local_attn_delta_min < 1:
            raise ValueError(f"local_attn_delta_min must be >= 1, got {self.local_attn_delta_min}")
        if self.quest_skip_first_k_layers < 0:
            raise ValueError(f"quest_skip_first_k_layers must be >= 0")
        if self.page_size < 1:
            raise ValueError(f"page_size must be >= 1, got {self.page_size}")
        if self.span_len < 1 or self.span_len > self.page_size:
            raise ValueError(f"span_len must be in [1, page_size], got {self.span_len}")
        if self.n_sink < 0 or self.window < 0 or self.sparse_cap < 0:
            raise ValueError("n_sink, window, sparse_cap must be non-negative")
        if not (0.0 <= self.sharp_gate <= 0.99):
            raise ValueError(f"sharp_gate must be in [0.0, 0.99], got {self.sharp_gate}")
        if not (0.0 <= self.gamma_fold <= 10.0):
            raise ValueError(f"gamma_fold must be in [0.0, 10.0], got {self.gamma_fold}")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0.0, 1.0], got {self.alpha}")
        if not (0.0 <= self.beta <= 2.0):
            raise ValueError(f"beta must be in [0.0, 2.0], got {self.beta}")
        if self.v2_surprisal_mode not in ("proxy_b2", "exact"):
            raise ValueError(f"Unsupported v2_surprisal_mode '{self.v2_surprisal_mode}'")
        if not (0.10 <= self.v2_core_fraction <= 0.95):
            raise ValueError(f"v2_core_fraction must be in [0.10, 0.95], got {self.v2_core_fraction}")
        if self.v2_window_hot < 16:
            raise ValueError(f"v2_window_hot must be >= 16, got {self.v2_window_hot}")
        if self.v2_tape_ring_tokens < 128:
            raise ValueError(f"v2_tape_ring_tokens must be >= 128, got {self.v2_tape_ring_tokens}")
        if self.v2_replay_max_pages < 0:
            raise ValueError(f"v2_replay_max_pages must be >= 0")
        if self.v2_replay_warmup < 0:
            raise ValueError(f"v2_replay_warmup must be >= 0")
        if int(self.turboquant_mse_bits) not in (2, 3):
            raise ValueError(f"turboquant_mse_bits must be 2 or 3, got {self.turboquant_mse_bits}")
        self.turboquant_mse_bits = int(self.turboquant_mse_bits)
        if self.method in ("turboquant_fifo", "turboquant_l0_bf16_fifo"):
            self.turboquant_overflow = "fifo"
        if self.turboquant_overflow not in ("error", "fifo"):
            raise ValueError(f"turboquant_overflow must be 'error' or 'fifo', got {self.turboquant_overflow!r}")
        if self.am_profile not in ("repeat_box_v3", "context_nnls_v2"):
            raise ValueError(f"am_profile must be 'repeat_box_v3' or 'context_nnls_v2', got {self.am_profile!r}")
        if self.am_profile == "repeat_box_v3":
            if self.am_ref_source is None:
                self.am_ref_source = "repeat"
            if self.am_mass_shift is None:
                self.am_mass_shift = "per_row"
            if self.am_beta_min is None:
                self.am_beta_min = -3.0
            if self.am_beta_max is None:
                self.am_beta_max = 3.0
            if self.am_preserve_prefix is None:
                self.am_preserve_prefix = True
            if self.am_use_row_max_arena is None:
                self.am_use_row_max_arena = True
        else:
            if self.am_ref_source is None:
                self.am_ref_source = "context"
            if self.am_mass_shift is None:
                self.am_mass_shift = "global"
            if self.am_preserve_prefix is None:
                self.am_preserve_prefix = False
            if self.am_use_row_max_arena is None:
                self.am_use_row_max_arena = False
        if self.am_ref_source not in ("repeat", "context"):
            raise ValueError(f"am_ref_source must be 'repeat' or 'context', got {self.am_ref_source!r}")
        if self.am_mass_shift not in ("per_row", "global"):
            raise ValueError(f"am_mass_shift must be 'per_row' or 'global', got {self.am_mass_shift!r}")
        if self.am_beta_min is not None and self.am_beta_max is not None and float(self.am_beta_min) > float(self.am_beta_max):
            raise ValueError(f"am_beta_min ({self.am_beta_min}) > am_beta_max ({self.am_beta_max})")
        if int(self.am_pg_iters) < 0:
            raise ValueError(f"am_pg_iters must be >= 0, got {self.am_pg_iters}")
        if int(self.am_prefix_tokens) < 0:
            raise ValueError(f"am_prefix_tokens must be >= 0, got {self.am_prefix_tokens}")
        if int(self.am_live_tail_window) < 1:
            raise ValueError(f"am_live_tail_window must be >= 1, got {self.am_live_tail_window}")
        if int(self.am_max_doc_tokens) < 1:
            raise ValueError(f"am_max_doc_tokens must be >= 1, got {self.am_max_doc_tokens}")
        if int(self.am_fit_tile_size) < 1:
            raise ValueError(f"am_fit_tile_size must be >= 1, got {self.am_fit_tile_size}")
        if float(self.am_nnls_eps) <= 0.0:
            raise ValueError(f"am_nnls_eps must be > 0, got {self.am_nnls_eps}")
        self.am_pg_iters = int(self.am_pg_iters)
        self.am_prefix_tokens = int(self.am_prefix_tokens)
        self.am_live_tail_window = int(self.am_live_tail_window)
        self.am_max_doc_tokens = int(self.am_max_doc_tokens)
        self.am_fit_tile_size = int(self.am_fit_tile_size)
        self.am_nnls_eps = float(self.am_nnls_eps)

    @property
    def is_v2(self) -> bool:
        return self.method in V2_METHODS

    @property
    def is_cf2_safe(self) -> bool:
        return self.method in CF2_SAFE_METHODS

    @property
    def is_cf2_pure_ward(self) -> bool:
        return self.method == "cf2_int8_pure_ward"

    @property
    def is_cf2_unified(self) -> bool:
        return self.method in CF2_UNIFIED_METHODS

    @property
    def is_cf2_cycle2(self) -> bool:
        return (
            self.method in CF2_CYCLE2_METHODS
            or self.method in CF2_CYCLE2_ABLATION_METHODS
            or self.method in CF3_METHODS
        )

    @property
    def is_cf2_c2_elastic(self) -> bool:
        return self.method == "cf2_c2a_elastic"

    @property
    def is_cf2_c2_unified(self) -> bool:
        return self.method in (
            "cf2_c2b_unified",
            "cf2_c2c_calibrated",
            "cf2_c2c_surp",
            "cf2_c2c_no_replay",
            "cf2_c2c_logn_only",
            "cf2_c2c_countonly",
            "cf2_c2c_countonly_realloc",
            "cf2_c2c_countonly_realloc_no_replay",
            "cf3_count_witness_l0",
            "cf3_count_witness_l0_value",
        )

    @property
    def is_cf2_replay_only(self) -> bool:
        return self.method == "cf2_replay_only"

    @property
    def uses_c2_calibrated_kappa(self) -> bool:
        return self.method in ("cf2_c2c_calibrated", "cf2_c2c_surp", "cf2_c2c_no_replay")

    @property
    def uses_c2_logn_only(self) -> bool:
        return self.method == "cf2_c2c_logn_only"

    @property
    def uses_c2_countonly(self) -> bool:
        return self.method in (
            "cf2_c2c_countonly",
            "cf2_c2c_countonly_realloc",
            "cf2_c2c_countonly_realloc_no_replay",
            "cf3_count_witness_l0",
            "cf3_count_witness_l0_value",
        )

    @property
    def uses_c2_countonly_realloc(self) -> bool:
        return self.method in (
            "cf2_c2c_countonly_realloc",
            "cf2_c2c_countonly_realloc_no_replay",
            "cf3_count_witness_l0",
            "cf3_count_witness_l0_value",
        )

    @property
    def uses_cf3_witness_l0(self) -> bool:
        return self.method in ("cf3_count_witness_l0", "cf3_count_witness_l0_value")

    @property
    def uses_cf3_value_res_l0(self) -> bool:
        return self.method == "cf3_count_witness_l0_value"

    @property
    def uses_c2_surp(self) -> bool:
        return self.method == "cf2_c2c_surp"

    @property
    def uses_uint24_tape(self) -> bool:
        if self.method in ("cf2_c2c_no_replay", "cf2_c2c_countonly_realloc_no_replay"):
            return False
        return self.is_cf2_safe or self.is_cf2_unified or self.is_cf2_cycle2 or self.method == "h2o_q4_replay"

    @property
    def uses_rht_q4(self) -> bool:
        if self.method == "cf2_replay_only":
            return False
        return (
            self.method in ("v2_rht_q4", "h2o_q4", "h2o_q4_replay", "v2_full")
            or self.is_cf2_unified
            or self.is_cf2_cycle2
        )

    @property
    def uses_tape_replay(self) -> bool:
        if self.method in ("cf2_c2c_no_replay", "cf2_c2c_countonly_realloc_no_replay"):
            return False
        return (
            self.method in ("v2_tape_replay", "v2_full", "h2o_q4_replay")
            or self.is_cf2_safe
            or self.is_cf2_unified
            or self.is_cf2_cycle2
        )

    @property
    def is_hybrid(self) -> bool:
        return self.method in HYBRID_METHODS

    @property
    def is_boltzmann(self) -> bool:
        return self.method == "hybrid_novel" and self.novel_variant in BOLTZMANN_VARIANTS

    @property
    def is_context_folding(self) -> bool:
        return self.method in CONTEXT_FOLDING_METHODS

    @property
    def state_dtype_bytes(self) -> int:
        return 4 if self.state_dtype == "float32" else 2

    @property
    def boltz_kv_dtype_bytes(self) -> int:
        return 4 if self.boltz_kv_dtype == "float32" else 2

    def resolved_surprise_scorer(self) -> str:
        """Resolve 'auto' to the concrete surprise scorer for this policy."""
        if self.method in STRICT_PHYSICAL_BYTE_METHODS:
            return "none"
        if self.surprise_scorer != "auto":
            return self.surprise_scorer
        if self.method in (
            "sparse_only",
            "token_topk_surprise",
            "fixed_grid_ablation",
            "quest_fixed_block",
            "hybrid_mean",
            "hybrid_stein",
            "hybrid_delta",
            "hybrid_novel",
        ):
            if self.head_selection_mode == "model_consensus":
                return "model_consensus"
            return "local_attn_salience"
        return "v_norm"

    def uses_model_consensus(self) -> bool:
        if self.is_v2:
            return True
        if self.method not in (
            "sparse_only",
            "token_topk_surprise",
            "fixed_grid_ablation",
            "quest_fixed_block",
            "hybrid_mean",
            "hybrid_stein",
            "hybrid_delta",
            "hybrid_novel",
        ):
            return False
        if self.surprise_scorer not in (
            "auto",
            "model_consensus",
            "causal_surprisal",
            "local_attn_salience",
            "local_attn_peak",
        ):
            return False
        return self.head_selection_mode == "model_consensus"

    def uses_local_attn_salience(self) -> bool:
        if self.is_v2 or self.is_cf2_safe or self.is_cf2_unified or self.is_cf2_cycle2:
            return False
        if self.method in (
            "full_kv",
            "streaming_llm",
            "streaming_rerotated",
            "h2o_online",
            "h2o_age_norm",
            "h2o_q4",
            "h2o_q4_replay",
            "kvmerger_cosine",
            "d2o_merge",
            "kivi_2bit",
            "snapkv_pooled",
            "snapkv_maxpool5",
            "quest_query_aware",
            "fold_only",
        ):
            return False
        if self.uses_model_consensus():
            return self.consensus_surprisal_weight < 1.0 and self.resolved_surprise_scorer() != "causal_surprisal"
        return self.resolved_surprise_scorer() in ("local_attn_salience", "local_attn_peak", "local_attn_blend")

    def effective_span_len_raw(self) -> int:
        if self.is_v2 or self.is_cf2_safe or self.is_cf2_unified or self.is_cf2_cycle2 or self.method in ("h2o_q4", "h2o_q4_replay"):
            return 1
        if self.method == "token_topk_surprise":
            return 1
        if self.method in ("fixed_grid_ablation", "quest_fixed_block"):
            return max(1, min(self.span_len, self.page_size))
        if self.method in ("fold_only", "streaming_llm", "streaming_rerotated", "full_kv"):
            return 0
        if self.method in ("h2o_online", "h2o_age_norm", "kvmerger_cosine", "d2o_merge", "kivi_2bit", "snapkv_pooled", "snapkv_maxpool5"):
            return 1
        if self.method == "quest_query_aware":
            return max(1, self.quest_block_size)
        return max(1, min(self.span_len, self.page_size))


def _resolve_boltzmann_m_c(
    cfg: FoldPolicyConfig,
    eff_window: int,
    kv_dtype_bytes: int,
) -> int:
    """Resolve effective Boltzmann prototype count M_c (explicit or proportional auto-sizing)."""
    if not cfg.is_boltzmann:
        return 0
    if cfg.boltz_num_prototypes > 0:
        return int(cfg.boltz_num_prototypes)
    non_local = (
        max(0, int(cfg.target_budget_tokens) - cfg.n_sink - eff_window)
        if cfg.target_budget_tokens is not None
        else int(cfg.sparse_cap)
    )
    if non_local <= 0:
        return 16
    dtype_ratio = float(cfg.boltz_kv_dtype_bytes) / float(max(1, kv_dtype_bytes))
    raw_m = int(round((cfg.boltz_proto_fraction * float(non_local)) / max(1.0, dtype_ratio)))
    # Round to clean multiple of 16 within [32, 640], never exceeding 75% of non_local budget
    max_feasible = max(16, int((0.75 * float(non_local)) / max(1.0, dtype_ratio)))
    clamped = max(16, min(raw_m, 640, max_feasible))
    if clamped >= 32:
        clamped = (clamped // 16) * 16
    return max(16, clamped)


def _local_attn_buffer_bytes_per_layer(
    cfg: FoldPolicyConfig,
    num_kv_heads: int,
    eff_window: int,
) -> int:
    """Exact bytes of persistent local_attn_{score, peak, exp} + local_surprisal buffers."""
    if eff_window <= 0:
        return 0
    total = 0
    if cfg.uses_local_attn_salience():
        # local_attn_score [H_kv, W] + local_attn_peak [H_kv, W] + local_attn_exp [1, W]
        total += (2 * num_kv_heads + 1) * eff_window * 4
    if cfg.uses_model_consensus():
        # local_surprisal [1, W] FP32
        total += eff_window * 4
    return total


def _folded_state_bytes_per_layer(
    cfg: FoldPolicyConfig,
    num_kv_heads: int,
    head_dim: int,
    eff_m_c: int,
    eff_window: int,
    kv_dtype_bytes: int,
) -> int:
    """Exact per-layer byte footprint of folded associative & moment state (matches live tensor census!)."""
    if cfg.method not in HYBRID_METHODS:
        return 0

    s_bytes = cfg.state_dtype_bytes
    f32 = 4
    scorer = cfg.resolved_surprise_scorer()
    # Base scalars always present on FoldedBulkState: n_eff (f32), folded_count (i32), var_v_sum (f32), sal_sq_ema (f32)
    base_scalars = num_kv_heads * 4 * f32

    if cfg.method == "hybrid_mean":
        # mu_k, mu_v, var_k [H_kv, d_h] (+ var_v if kv_mahalanobis) + 4 base + 4 radius scalars (r_k, r_v, r_k_seen, r_v_seen)
        n_vecs = 4 if scorer == "kv_mahalanobis" else 3
        return num_kv_heads * (n_vecs * head_dim * f32) + base_scalars + num_kv_heads * 4 * f32

    if cfg.method == "hybrid_stein":
        mat_bytes = num_kv_heads * head_dim * head_dim * s_bytes
        n_vecs = 4 if scorer == "kv_mahalanobis" else 3
        mom_bytes = num_kv_heads * (n_vecs * head_dim * f32) + base_scalars + num_kv_heads * 4 * f32
        return mat_bytes + mom_bytes

    if cfg.method in ("hybrid_delta", "fold_only"):
        mat_bytes = num_kv_heads * head_dim * head_dim * s_bytes
        n_vecs = 5 if scorer == "kv_mahalanobis" else 4  # mu_k, mu_v, var_k, z_norm (+ var_v)
        mom_bytes = num_kv_heads * (n_vecs * head_dim * f32) + base_scalars + num_kv_heads * 4 * f32
        return mat_bytes + mom_bytes

    if cfg.method == "hybrid_novel":
        if cfg.is_boltzmann:
            b_bytes = cfg.boltz_kv_dtype_bytes
            proto_kv_bytes = 2 * num_kv_heads * eff_m_c * head_dim * b_bytes
            proto_scalar_bytes = 3 * num_kv_heads * eff_m_c * f32  # proto_n, proto_k2_low, proto_k2_hi
            if scorer == "kv_mahalanobis":
                mom_vecs = 4 * num_kv_heads * head_dim * f32  # mu_k, mu_v, var_k, var_v
            elif scorer in ("v_norm", "local_attn_blend"):
                mom_vecs = 1 * num_kv_heads * head_dim * f32  # mu_v only
            else:
                mom_vecs = 0  # pure local_attn_salience needs zero d_h moment vectors!
            return proto_kv_bytes + proto_scalar_bytes + mom_vecs + base_scalars

        # Matrix spectral-RoPE variants
        n_mats = 2 if cfg.novel_variant in ("dual_state", "dual_bank", "spectral_dual") else 1
        mat_bytes = n_mats * num_kv_heads * head_dim * head_dim * s_bytes
        has_z = cfg.novel_variant != "spectral_stein"
        n_vecs = (4 if has_z else 3) + (1 if scorer == "kv_mahalanobis" else 0)
        if cfg.novel_variant == "hybrid_pre_rope_delta":
            n_vecs += 2  # mu_k_pre, var_k_pre
            # Also count duplicate local_k_pre buffer honestly
            mat_bytes += num_kv_heads * eff_window * head_dim * kv_dtype_bytes
        # 4 base + 4 radius + 2 pos (mean_pos, var_pos) = 10 scalars/head
        mom_bytes = num_kv_heads * (n_vecs * head_dim * f32) + base_scalars + num_kv_heads * 6 * f32
        return mat_bytes + mom_bytes

    return 0


def _metadata_bytes_per_sparse_slot(
    cfg: FoldPolicyConfig,
    num_kv_heads: int,
    head_dim: int = 128,
    kv_dtype_bytes: int = 2,
) -> int:
    """Exact per-layer metadata bytes per sparse KV slot."""
    heads_factor = 1 if cfg.head_selection_mode == "model_consensus" else num_kv_heads
    if cfg.method in (
        "sparse_only",
        "hybrid_mean",
        "hybrid_stein",
        "hybrid_delta",
        "hybrid_novel",
        "token_topk_surprise",
        "fixed_grid_ablation",
        "quest_fixed_block",
    ):
        # sp_pos (int32, 4B) + sp_score (float32, 4B) + sp_hit (uint32, 4B) = 12B per head (or shared)
        extra_pre = (num_kv_heads * head_dim * kv_dtype_bytes) if (
            cfg.method == "hybrid_novel" and cfg.novel_variant == "hybrid_pre_rope_delta"
        ) else 0
        return 12 * heads_factor + extra_pre
    if cfg.method in ("h2o_online", "kvmerger_cosine", "d2o_merge"):
        # cum_score (float32, 4B) per KV head (sinks & local also have cum_score, accounted in aux)
        return 4 * num_kv_heads
    if cfg.method == "h2o_age_norm":
        # cum_score (float32, 4B/head) + exposure_steps (int32, 4B/head)
        return 8 * num_kv_heads
    if cfg.method in ("snapkv_pooled", "snapkv_maxpool5"):
        return 0
    if cfg.method == "quest_query_aware":
        return 0
    return 0


def _aux_running_bytes_per_layer(
    cfg: FoldPolicyConfig,
    num_kv_heads: int,
    head_dim: int,
    eff_window: int,
) -> int:
    """Exact auxiliary persistent buffers per layer (matches live tensor census to the byte!)."""
    if cfg.method in ("sparse_only", "token_topk_surprise", "fixed_grid_ablation", "quest_fixed_block"):
        scorer = cfg.resolved_surprise_scorer()
        base_scalars = num_kv_heads * 4 * 4  # n_eff, folded_count (i32), var_v_sum, sal_sq_ema
        if scorer == "kv_mahalanobis":
            mom_vecs = 4 * num_kv_heads * head_dim * 4
        elif scorer in ("v_norm", "local_attn_blend"):
            mom_vecs = 1 * num_kv_heads * head_dim * 4
        else:
            mom_vecs = 0
        local_attn_b = _local_attn_buffer_bytes_per_layer(cfg, num_kv_heads, eff_window)
        return base_scalars + mom_vecs + local_attn_b

    if cfg.method in HYBRID_METHODS:
        return _local_attn_buffer_bytes_per_layer(cfg, num_kv_heads, eff_window)

    if cfg.method in ("h2o_online", "kvmerger_cosine", "d2o_merge"):
        # cum_score on sink + local slots (4B * H_kv each)
        return (cfg.n_sink + eff_window) * 4 * num_kv_heads
    if cfg.method == "h2o_age_norm":
        # cum_score (4B * H_kv) + exposure_steps (4B * H_kv) on sink + local slots
        return (cfg.n_sink + eff_window) * 8 * num_kv_heads

    return 0


def _compute_kivi_2bit_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
    group_size: int = 128,
) -> dict[str, Any]:
    """Exact byte-accounted ledger for KIVI 2-bit asymmetric KV quantization (Liu et al., 2024).

    Keys: per-channel 2-bit asymmetric quantization in token blocks of G=128 (packed 4/byte + FP16 min/scale).
    Values: per-token 2-bit asymmetric quantization across head_dim (packed 4/byte + FP16 min/scale).
    Residual: BF16 local buffer up to res_cap tokens (flushed at G=128 or on budget cap).
    """
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    g = int(group_size)
    # Per G-token quantized block bytes:
    # K: uint8 [H_kv, G//4, d_h] + fp16 scale [H_kv, d_h] + fp16 zero [H_kv, d_h]
    k_block_bytes = num_kv_heads * ((g // 4) * head_dim + 4 * head_dim)
    # V: uint8 [H_kv, G, d_h//4] + fp16 scale [H_kv, G] + fp16 zero [H_kv, G]
    v_block_bytes = num_kv_heads * (g * (head_dim // 4) + 4 * g)
    block_bytes = k_block_bytes + v_block_bytes

    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (cfg.n_sink + cfg.window + cfg.sparse_cap)
    )
    target_bytes_per_layer = int(target_toks) * bytes_per_kv_token
    res_reserve_toks = min(32, max(0, target_toks // 16))
    rem_for_blocks = max(0, target_bytes_per_layer - res_reserve_toks * bytes_per_kv_token)
    max_blocks = rem_for_blocks // block_bytes if block_bytes > 0 else 0
    max_quant_tokens = max_blocks * g
    # Remaining headroom after max_blocks can hold BF16 residual tokens cleanly inside cap
    actual_res_cap = max(0, (target_bytes_per_layer - max_blocks * block_bytes) // bytes_per_kv_token)
    total_per_layer = max_blocks * block_bytes + actual_res_cap * bytes_per_kv_token
    token_equiv = total_per_layer / float(bytes_per_kv_token) if bytes_per_kv_token > 0 else 0.0

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "meta_bytes_per_sparse_slot": 0,
        "storage_complexity": "O(1)",
        "effective_n_sink": 0,
        "effective_window": actual_res_cap,
        "effective_page_size": g,
        "effective_sparse_cap": max_quant_tokens,
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": 0,
        "resolved_surprise_scorer": "none",
        "kivi_group_size": g,
        "kivi_block_bytes": block_bytes,
        "kivi_max_blocks": max_blocks,
        "kivi_res_cap": actual_res_cap,
        "sink_kv_bytes_per_layer": 0,
        "local_kv_bytes_per_layer": actual_res_cap * bytes_per_kv_token,
        "sparse_kv_bytes_per_layer": max_blocks * block_bytes,
        "sparse_metadata_bytes_per_layer": 0,
        "folded_state_bytes_per_layer": 0,
        "total_retained_bytes_per_layer": total_per_layer,
        "token_equiv_per_layer": token_equiv,
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": 0,
        "local_kv_bytes": actual_res_cap * bytes_per_kv_token * num_layers,
        "sparse_kv_bytes": max_blocks * block_bytes * num_layers,
        "sparse_metadata_bytes": 0,
        "folded_state_bytes": 0,
        "total_retained_bytes": total_per_layer * num_layers,
        "target_budget_bytes": target_bytes_per_layer * num_layers,
        "budget_satisfied": total_per_layer <= target_bytes_per_layer,
    }


def _compute_v2_or_h2oq4_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
    hidden_size: Optional[int] = None,
) -> dict[str, Any]:
    """Exact byte-accounted memory ledger for Context Folding 2.0 arms and h2o_q4 control."""
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    q4_kv_per_slot = num_kv_heads * (head_dim + 4)

    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (cfg.n_sink + cfg.window + cfg.sparse_cap)
    )
    target_bytes_per_layer = (
        int(cfg.target_budget_tokens) * bytes_per_kv_token
        if cfg.target_budget_tokens is not None
        else None
    )
    budget_cap_per_layer = (
        target_bytes_per_layer if (target_bytes_per_layer is not None and cfg.strict_byte_match)
        else target_toks * bytes_per_kv_token
    )

    # Resolve Tier-0 hot local window W_hot (default 128, clamped safely for small unit-test budgets)
    req_hot = min(int(cfg.window), int(cfg.v2_window_hot))
    max_hot_toks = max(32, ((max(48, target_toks - cfg.n_sink) * 2) // 5 // 16) * 16)
    eff_window = max(32, min(req_hot, max_hot_toks))
    eff_fold_page = min(int(cfg.page_size), max(32, eff_window // 2))
    replay_page_size = max(eff_fold_page, int(cfg.page_size))
    if replay_page_size % eff_fold_page != 0:
        replay_page_size = 2 * eff_fold_page

    # Shared model-wide Token-ID ring + optional Proxy B2 boundary hidden row (charged once model-wide)
    tape_ring_bytes = (int(cfg.v2_tape_ring_tokens) * 4 + 16) if cfg.uses_tape_replay else 0
    boundary_hidden_bytes = (
        int(hidden_size) * int(kv_dtype_bytes)
        if (cfg.is_v2 and cfg.v2_surprisal_mode == "proxy_b2" and hidden_size is not None and int(hidden_size) > 0)
        else 0
    )
    shared_model_bytes = tape_ring_bytes + boundary_hidden_bytes
    tape_share_per_layer = (shared_model_bytes + num_layers - 1) // max(1, num_layers) if shared_model_bytes > 0 else 0

    if cfg.method in ("h2o_q4", "h2o_q4_replay"):
        is_replay = cfg.method == "h2o_q4_replay"
        eff_tape_tokens = _resolve_cf2_c2_tape_tokens(cfg, target_toks) if is_replay else 0
        h2o_tape_bytes = (eff_tape_tokens * 3 + 16) if is_replay else 0
        h2o_tape_share = (h2o_tape_bytes + num_layers - 1) // max(1, num_layers) if (is_replay and num_layers > 0) else 0

        def _build_h2oq4_spec(use_q4: bool) -> dict[str, Any]:
            sink_kv = cfg.n_sink * bytes_per_kv_token
            loc_kv = eff_window * bytes_per_kv_token
            # cum_score (FP32, 4B) + exposure_steps (int32, 4B) on sink + local
            tier0_aux = (cfg.n_sink + eff_window) * 8 * num_kv_heads
            rem = max(0, budget_cap_per_layer - sink_kv - loc_kv - tier0_aux - h2o_tape_share)
            kv_slot = q4_kv_per_slot if use_q4 else bytes_per_kv_token
            # h2o_q4_replay also stores int16 hh_pos_tag (2B/head) for Atoms-Win deduplication
            meta_slot = (10 if is_replay else 8) * num_kv_heads
            per_slot = kv_slot + meta_slot
            hh_cap = rem // per_slot if per_slot > 0 else 0
            sp_kv = hh_cap * kv_slot
            sp_meta = hh_cap * meta_slot + tier0_aux
            tot = sink_kv + loc_kv + sp_kv + sp_meta
            return {
                "use_q4": use_q4,
                "hh_cap": int(hh_cap),
                "kv_slot_bytes": int(kv_slot),
                "meta_slot_bytes": int(meta_slot),
                "sink_kv_bytes": int(sink_kv),
                "local_kv_bytes": int(loc_kv),
                "sparse_kv_bytes": int(sp_kv),
                "sparse_meta_bytes": int(sp_meta),
                "folded_state_bytes": 0,
                "total_bytes": int(tot),
            }

        std_use_q4 = True
        l0_use_q4 = not bool(cfg.v2_protect_layer0_bf16)
        std_spec = _build_h2oq4_spec(std_use_q4)
        l0_spec = _build_h2oq4_spec(l0_use_q4) if num_layers > 0 else std_spec

        if is_replay:
            r_cap_hi = 384 if target_toks >= 1536 else 256
            replay_max_tokens = min(
                r_cap_hi,
                std_spec["hh_cap"] // 4,
                int(l0_spec["hh_cap"] * 0.75) if l0_spec["hh_cap"] > 0 else 0,
            )
            if replay_max_tokens <= 0 and min(std_spec["hh_cap"], l0_spec["hh_cap"]) >= 2:
                replay_max_tokens = min(std_spec["hh_cap"], l0_spec["hh_cap"]) // 2
        else:
            replay_max_tokens = 0

        n_std = max(0, num_layers - 1)
        tot_sink = (l0_spec["sink_kv_bytes"] + n_std * std_spec["sink_kv_bytes"]) if num_layers > 0 else 0
        tot_loc = (l0_spec["local_kv_bytes"] + n_std * std_spec["local_kv_bytes"]) if num_layers > 0 else 0
        tot_sp_kv = (l0_spec["sparse_kv_bytes"] + n_std * std_spec["sparse_kv_bytes"]) if num_layers > 0 else 0
        tot_sp_meta = (
            (l0_spec["sparse_meta_bytes"] + n_std * std_spec["sparse_meta_bytes"] + h2o_tape_bytes)
            if num_layers > 0
            else 0
        )
        tot_ret = tot_sink + tot_loc + tot_sp_kv + tot_sp_meta
        tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
        sat = True if tgt_total is None else (
            tot_ret <= tgt_total
            and (l0_spec["total_bytes"] + h2o_tape_share) <= target_bytes_per_layer
            and (std_spec["total_bytes"] + h2o_tape_share) <= target_bytes_per_layer
        )
        return {
            "method": cfg.method,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "kv_dtype_bytes": kv_dtype_bytes,
            "bytes_per_kv_token": bytes_per_kv_token,
            "bytes_per_sparse_slot": std_spec["kv_slot_bytes"],
            "meta_bytes_per_sparse_slot": std_spec["meta_slot_bytes"],
            "storage_complexity": "O(1)",
            "effective_n_sink": cfg.n_sink,
            "effective_window": eff_window,
            "effective_page_size": eff_fold_page,
            "effective_sparse_cap": std_spec["hh_cap"],
            "effective_span_len": 1,
            "effective_spans_per_page": 0,
            "keep_per_page": 0,
            "effective_boltz_m_c": 0,
            "resolved_surprise_scorer": "local_attn_salience",
            "v2_std_spec": std_spec,
            "v2_layer0_spec": l0_spec,
            "v2_tape_ring_bytes": int(h2o_tape_bytes),
            "effective_tape_tokens": int(eff_tape_tokens),
            "cf2_replay_max_tokens": int(replay_max_tokens),
            "sink_kv_bytes_per_layer": std_spec["sink_kv_bytes"],
            "local_kv_bytes_per_layer": std_spec["local_kv_bytes"],
            "sparse_kv_bytes_per_layer": std_spec["sparse_kv_bytes"],
            "sparse_metadata_bytes_per_layer": std_spec["sparse_meta_bytes"] + h2o_tape_share,
            "folded_state_bytes_per_layer": 0,
            "total_retained_bytes_per_layer": std_spec["total_bytes"] + h2o_tape_share,
            "token_equiv_per_layer": (tot_ret / float(max(1, num_layers) * bytes_per_kv_token)),
            "target_budget_bytes_per_layer": target_bytes_per_layer,
            "sink_kv_bytes": tot_sink,
            "local_kv_bytes": tot_loc,
            "sparse_kv_bytes": tot_sp_kv,
            "sparse_metadata_bytes": tot_sp_meta,
            "folded_state_bytes": 0,
            "total_retained_bytes": tot_ret,
            "target_budget_bytes": tgt_total,
            "budget_satisfied": sat,
        }

    # V2 Context Folding arms: v2_bf16, v2_rht_q4, v2_tape_replay, v2_full
    def _build_v2_layer_spec(use_q4: bool) -> dict[str, Any]:
        sink_kv = cfg.n_sink * bytes_per_kv_token
        loc_kv = eff_window * bytes_per_kv_token
        # local_surprisal [1, W] FP32 + local_hh_score [H_kv, W] FP32 + local_hh_exp [H_kv, W] int32
        # + local_page_q2 [8, H_kv, d_h] FP16 + local_page_qcnt [8] int32
        q2_ring_slots = 8
        loc_aux = (
            eff_window * (4 + 8 * num_kv_heads)
            + q2_ring_slots * num_kv_heads * head_dim * 2
            + q2_ring_slots * 4
        )
        non_local_budget = max(0, budget_cap_per_layer - sink_kv - loc_kv - loc_aux - tape_share_per_layer)

        # Size Tier-2 folded prototypes + detachable page bases cleanly within <= 38% of non_local_budget
        has_pages = cfg.uses_tape_replay
        m_pages_max = (int(cfg.v2_tape_ring_tokens) + replay_page_size - 1) // replay_page_size if has_pages else 0
        if cfg.boltz_num_prototypes > 0:
            req_act = max(8, int(cfg.boltz_num_prototypes))
            req_cold = 0
        elif has_pages:
            req_act = 24 if use_q4 else 16
            req_cold = 48 if use_q4 else 0
        else:
            req_act = 32 if use_q4 else 48
            req_cold = 96 if use_q4 else 0

        # Cached fold-invariant cumulants: cached_log_nc [H_kv, m_tot] FP32 (4B) + cached_r_band [H_kv, m_tot, 4] FP16 (8B) = 12B/proto/head
        cache_per_proto = num_kv_heads * 12
        head_stat_bytes = num_kv_heads * (14 * head_dim + 16)
        act_per_proto = num_kv_heads * (8 * head_dim + 20) + cache_per_proto
        cold_per_proto = (num_kv_heads * (head_dim + 24) + cache_per_proto) if use_q4 else 0
        page_per_slot = (
            (num_kv_heads * (head_dim + 24) + 4 + cache_per_proto)
            if use_q4
            else (num_kv_heads * (2 * head_dim * kv_dtype_bytes + 20) + 4 + cache_per_proto)
        )

        # Ensure Tier-2 leaves >= 58% of non_local_budget for Tier-1 exact slots
        tier2_cap = int(non_local_budget * 0.42)
        m_pages = m_pages_max
        while m_pages > 0 and (head_stat_bytes + m_pages * page_per_slot + 8 * act_per_proto > tier2_cap):
            m_pages = max(0, m_pages - 4)
        rem_t2 = max(0, tier2_cap - head_stat_bytes - m_pages * page_per_slot)
        m_act = min(req_act, max(4, rem_t2 // max(1, act_per_proto)))
        rem_t2_cold = max(0, rem_t2 - m_act * act_per_proto)
        m_cold = min(req_cold, rem_t2_cold // max(1, cold_per_proto)) if (use_q4 and cold_per_proto > 0) else 0

        m_tot = m_act + m_cold + m_pages
        folded_bytes = (
            head_stat_bytes
            + m_act * num_kv_heads * (8 * head_dim + 20)
            + m_cold * num_kv_heads * (head_dim + 24)
            + (
                m_pages * (num_kv_heads * (head_dim + 24) + 4)
                if use_q4
                else m_pages * (num_kv_heads * (2 * head_dim * kv_dtype_bytes + 20) + 4)
            )
            + m_tot * cache_per_proto
        )

        rem_tier1 = max(0, non_local_budget - folded_bytes)
        kv_slot = q4_kv_per_slot if use_q4 else bytes_per_kv_token
        core_meta_slot = 12  # core_pos (i32) + core_prio (f32) + core_gid (i32)
        hh_meta_slot = 12 * num_kv_heads  # hh_pos (i32) + hh_cum_score (f32) + hh_exposure (i32)
        core_slot_total = kv_slot + core_meta_slot
        hh_slot_total = kv_slot + hh_meta_slot

        hh_budget = int(rem_tier1 * (1.0 - float(cfg.v2_core_fraction)))
        hh_cap = hh_budget // hh_slot_total if hh_slot_total > 0 else 0
        core_budget = rem_tier1 - hh_cap * hh_slot_total
        core_cap = core_budget // core_slot_total if core_slot_total > 0 else 0

        sp_kv = (core_cap + hh_cap) * kv_slot
        sp_meta = core_cap * core_meta_slot + hh_cap * hh_meta_slot + loc_aux
        tot = sink_kv + loc_kv + sp_kv + sp_meta + folded_bytes
        return {
            "use_q4": use_q4,
            "core_cap": int(core_cap),
            "hh_cap": int(hh_cap),
            "total_tier1_cap": int(core_cap + hh_cap),
            "m_act": int(m_act),
            "m_cold": int(m_cold),
            "m_pages": int(m_pages),
            "m_tot": int(m_tot),
            "kv_slot_bytes": int(kv_slot),
            "core_slot_total_bytes": int(core_slot_total),
            "hh_slot_total_bytes": int(hh_slot_total),
            "sink_kv_bytes": int(sink_kv),
            "local_kv_bytes": int(loc_kv),
            "local_aux_bytes": int(loc_aux),
            "sparse_kv_bytes": int(sp_kv),
            "sparse_meta_bytes": int(sp_meta),
            "folded_state_bytes": int(folded_bytes),
            "total_bytes": int(tot),
        }

    std_use_q4 = cfg.uses_rht_q4
    l0_use_q4 = std_use_q4 and (not bool(cfg.v2_protect_layer0_bf16))
    std_spec = _build_v2_layer_spec(std_use_q4)
    l0_spec = _build_v2_layer_spec(l0_use_q4) if num_layers > 0 else std_spec

    n_std = max(0, num_layers - 1)
    tot_sink = (l0_spec["sink_kv_bytes"] + n_std * std_spec["sink_kv_bytes"]) if num_layers > 0 else 0
    tot_loc = (l0_spec["local_kv_bytes"] + n_std * std_spec["local_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_kv = (l0_spec["sparse_kv_bytes"] + n_std * std_spec["sparse_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_meta = (
        (l0_spec["sparse_meta_bytes"] + n_std * std_spec["sparse_meta_bytes"] + shared_model_bytes)
        if num_layers > 0
        else 0
    )
    tot_fold = (l0_spec["folded_state_bytes"] + n_std * std_spec["folded_state_bytes"]) if num_layers > 0 else 0
    tot_ret = tot_sink + tot_loc + tot_sp_kv + tot_sp_meta + tot_fold

    tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    sat = True
    if tgt_total is not None:
        sat = (
            tot_ret <= tgt_total
            and (l0_spec["total_bytes"] + tape_share_per_layer) <= target_bytes_per_layer
            and (std_spec["total_bytes"] + tape_share_per_layer) <= target_bytes_per_layer
        )

    keep_per_page = min(eff_fold_page, max(8, (eff_fold_page * 3) // 5))
    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": std_spec["kv_slot_bytes"],
        "meta_bytes_per_sparse_slot": 12,
        "storage_complexity": "O(1)",
        "effective_n_sink": cfg.n_sink,
        "effective_window": eff_window,
        "effective_page_size": eff_fold_page,
        "v2_replay_page_size": replay_page_size,
        "effective_sparse_cap": std_spec["total_tier1_cap"],
        "effective_core_cap": std_spec["core_cap"],
        "effective_hh_cap": std_spec["hh_cap"],
        "effective_span_len": 1,
        "effective_spans_per_page": keep_per_page,
        "keep_per_page": keep_per_page,
        "effective_boltz_m_c": std_spec["m_tot"],
        "resolved_surprise_scorer": "model_consensus",
        "v2_std_spec": std_spec,
        "v2_layer0_spec": l0_spec,
        "v2_tape_ring_bytes": tape_ring_bytes,
        "v2_boundary_hidden_bytes": boundary_hidden_bytes,
        "sink_kv_bytes_per_layer": std_spec["sink_kv_bytes"],
        "local_kv_bytes_per_layer": std_spec["local_kv_bytes"],
        "sparse_kv_bytes_per_layer": std_spec["sparse_kv_bytes"],
        "sparse_metadata_bytes_per_layer": std_spec["sparse_meta_bytes"] + tape_share_per_layer,
        "folded_state_bytes_per_layer": std_spec["folded_state_bytes"],
        "total_retained_bytes_per_layer": std_spec["total_bytes"] + tape_share_per_layer,
        "token_equiv_per_layer": (tot_ret / float(max(1, num_layers) * bytes_per_kv_token)),
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": tot_sink,
        "local_kv_bytes": tot_loc,
        "sparse_kv_bytes": tot_sp_kv,
        "sparse_metadata_bytes": tot_sp_meta,
        "folded_state_bytes": tot_fold,
        "total_retained_bytes": tot_ret,
        "target_budget_bytes": tgt_total,
        "budget_satisfied": sat,
        "byte_budget_scope": "kv_and_tape_excluding_static_router_luts",
        "router_static_bytes_per_vocab_entry": 6,
    }


def _compute_cf2_safe_int8_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact byte-accounted ledger for Fable's 48/48 real-head winner `cf2_safe_int8`."""
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (cfg.n_sink + cfg.cf2_window_tokens + cfg.cf2_page_reserve_tokens + 240)
    )
    target_bytes_per_layer = (
        int(cfg.target_budget_tokens) * bytes_per_kv_token
        if cfg.target_budget_tokens is not None
        else None
    )
    budget_cap_per_layer = (
        target_bytes_per_layer
        if (target_bytes_per_layer is not None and cfg.strict_byte_match)
        else target_toks * bytes_per_kv_token
    )

    # 3 B/token lossless uint24 TokenTape (4096 * 3 + 16 = 12,304 B = 12.0 KiB)
    tape_ring_bytes = int(cfg.cf2_tape_tokens) * 3 + 16
    tape_share_per_layer = (tape_ring_bytes + num_layers - 1) // max(1, num_layers) if num_layers > 0 else 0

    if cfg.is_cf2_pure_ward:
        eff_n_sink = 48 if target_toks >= 160 else min(48, max(16, target_toks // 4))
        sink_kv = eff_n_sink * bytes_per_kv_token
        eff_non_sink_toks = max(
            32,
            (budget_cap_per_layer - sink_kv - tape_share_per_layer) // max(1, bytes_per_kv_token + 6 * num_kv_heads),
        )
        req_base = 160
        req_reserve = 160
        max_idle_ratio = 0.55 if target_toks < 600 else 0.60
        max_idle = max(32, int(eff_non_sink_toks * max_idle_ratio))
        if req_base + req_reserve > max_idle:
            scale = float(max_idle) / float(req_base + req_reserve)
            base_win = max(16, (int(req_base * scale) // 16) * 16)
            page_reserve = max(16, max_idle - base_win)
        else:
            base_win = req_base
            page_reserve = req_reserve
        idle_win = base_win + page_reserve
    else:
        eff_n_sink = cfg.n_sink
        non_sink_toks = max(48, target_toks - eff_n_sink)
        base_win = min(int(cfg.cf2_window_tokens), max(32, (int(non_sink_toks * 0.45) // 16) * 16))
        page_reserve = min(int(cfg.cf2_page_reserve_tokens), max(16, int(non_sink_toks * 0.18)))
        idle_win = base_win + page_reserve
        sink_kv = eff_n_sink * bytes_per_kv_token

    loc_kv = idle_win * bytes_per_kv_token
    # local_score [H_kv, idle_win] FP32 (4B) + local_exp [H_kv, idle_win] uint16 (2B) = 6B/tok/head
    loc_aux = idle_win * 6 * num_kv_heads

    rem_after_win = max(0, budget_cap_per_layer - sink_kv - loc_kv - loc_aux - tape_share_per_layer)

    # INT8 v1 Boltzmann prototypes split into Ward overflow + detachable resident blocks covering the TokenTape!
    # proto_k_i8 [d_h] + proto_v_i8 [d_h] + n/k2_low/k2_hi (12B) + scales (4*d_h B/head) + block_id [m_block] (4B/block)
    proto_per_slot = num_kv_heads * (2 * head_dim + 12)
    proto_scale_bytes = num_kv_heads * 4 * head_dim
    replay_block_size = min(52, max(16, page_reserve // 2))
    max_proto_cap = max(8 * proto_per_slot + proto_scale_bytes, int(rem_after_win * 0.34))
    if cfg.is_cf2_pure_ward:
        max_proto_fit = max(0, (rem_after_win - proto_scale_bytes) // max(1, proto_per_slot))
        m_proto = min(
            int(cfg.cf2_num_protos),
            max(8, (max_proto_cap - proto_scale_bytes) // max(1, proto_per_slot)),
            max_proto_fit,
        )
        if m_proto <= 0:
            proto_scale_bytes = 0
        m_block = 0
        m_ward = m_proto
    else:
        m_block_max = (int(cfg.cf2_tape_tokens) + replay_block_size - 1) // max(1, replay_block_size)
        m_proto = min(
            int(cfg.cf2_num_protos),
            max(8, (max_proto_cap - proto_scale_bytes) // max(1, proto_per_slot)),
        )
        m_block = min(m_block_max, (m_proto * 2) // 3)
        m_ward = max(1, m_proto - m_block)
        m_block = max(0, m_proto - m_ward)
    block_id_bytes = m_block * 4
    folded_bytes = m_proto * proto_per_slot + proto_scale_bytes + block_id_bytes

    # INT8 per-head H2O atoms: atom_k_i8 [d_h] + atom_v_i8 [d_h] + score (FP32, 4B) + exp (uint16, 2B) + pos_tag (uint16, 2B)
    atom_scale_bytes = num_kv_heads * 4 * head_dim
    atom_kv_slot = num_kv_heads * 2 * head_dim
    atom_meta_slot = num_kv_heads * 8
    atom_slot_total = atom_kv_slot + atom_meta_slot
    rem_atoms = max(0, rem_after_win - folded_bytes - atom_scale_bytes)
    atom_cap = rem_atoms // max(1, atom_slot_total)
    if atom_cap == 0:
        atom_scale_bytes = 0

    sp_kv = atom_cap * atom_kv_slot + atom_scale_bytes
    sp_meta = atom_cap * atom_meta_slot + loc_aux
    per_layer_no_tape = sink_kv + loc_kv + sp_kv + sp_meta + folded_bytes
    tot_ret = per_layer_no_tape * num_layers + (tape_ring_bytes if num_layers > 0 else 0)
    tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    sat = True
    if tgt_total is not None:
        sat = (tot_ret <= tgt_total) and ((per_layer_no_tape + tape_share_per_layer) <= target_bytes_per_layer)

    spec = {
        "base_win": int(base_win),
        "page_reserve": int(page_reserve),
        "idle_win": int(idle_win),
        "m_proto": int(m_proto),
        "m_ward": int(m_ward),
        "m_block": int(m_block),
        "replay_block_size": int(replay_block_size),
        "atom_cap": int(atom_cap),
        "atom_kv_slot_bytes": int(atom_kv_slot),
        "atom_meta_slot_bytes": int(atom_meta_slot),
        "sink_kv_bytes": int(sink_kv),
        "local_kv_bytes": int(loc_kv),
        "local_aux_bytes": int(loc_aux),
        "sparse_kv_bytes": int(sp_kv),
        "sparse_meta_bytes": int(sp_meta),
        "folded_state_bytes": int(folded_bytes),
        "total_bytes": int(per_layer_no_tape),
    }

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": atom_kv_slot,
        "meta_bytes_per_sparse_slot": atom_meta_slot,
        "storage_complexity": "O(1)",
        "effective_n_sink": eff_n_sink,
        "effective_window": idle_win,
        "cf2_base_window": base_win,
        "cf2_page_reserve": page_reserve,
        "effective_page_size": min(int(cfg.page_size), max(32, base_win // 2)),
        "effective_sparse_cap": atom_cap,
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": m_proto,
        "resolved_surprise_scorer": "local_attn_salience",
        "cf2_spec": spec,
        "v2_tape_ring_bytes": tape_ring_bytes,
        "sink_kv_bytes_per_layer": sink_kv,
        "local_kv_bytes_per_layer": loc_kv,
        "sparse_kv_bytes_per_layer": sp_kv,
        "sparse_metadata_bytes_per_layer": sp_meta + tape_share_per_layer,
        "folded_state_bytes_per_layer": folded_bytes,
        "total_retained_bytes_per_layer": per_layer_no_tape + tape_share_per_layer,
        "token_equiv_per_layer": (tot_ret / float(max(1, num_layers) * bytes_per_kv_token)),
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": sink_kv * num_layers,
        "local_kv_bytes": loc_kv * num_layers,
        "sparse_kv_bytes": sp_kv * num_layers,
        "sparse_metadata_bytes": sp_meta * num_layers + (tape_ring_bytes if num_layers > 0 else 0),
        "folded_state_bytes": folded_bytes * num_layers,
        "total_retained_bytes": tot_ret,
        "target_budget_bytes": tgt_total,
        "budget_satisfied": sat,
        "byte_budget_scope": "kv_and_tape_excluding_static_router_luts",
        "router_static_bytes_per_vocab_entry": 6,
    }


def _compute_cf2_q4_unified_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact byte-accounted ledger for Cycle 1 `cf2_q4_unified` and `cf2_q4_ward_heavy`."""
    is_ward_heavy = cfg.method == "cf2_q4_ward_heavy"
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    q4_kv_per_slot = num_kv_heads * (head_dim + 4)

    req_base = 128
    req_reserve = 160 if is_ward_heavy else 192
    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (48 + req_base + req_reserve + 246)
    )
    target_bytes_per_layer = (
        int(cfg.target_budget_tokens) * bytes_per_kv_token
        if cfg.target_budget_tokens is not None
        else None
    )
    budget_cap_per_layer = (
        target_bytes_per_layer
        if (target_bytes_per_layer is not None and cfg.strict_byte_match)
        else target_toks * bytes_per_kv_token
    )

    eff_n_sink = 48 if target_toks >= 160 else min(48, max(16, target_toks // 4))
    tape_ring_bytes = int(cfg.cf2_tape_tokens) * 3 + 16
    tape_share_per_layer = (tape_ring_bytes + num_layers - 1) // max(1, num_layers) if num_layers > 0 else 0

    sink_kv = eff_n_sink * bytes_per_kv_token
    eff_non_sink_toks = max(
        32,
        (budget_cap_per_layer - sink_kv - tape_share_per_layer) // max(1, bytes_per_kv_token + 6 * num_kv_heads),
    )
    max_idle_ratio = 0.55 if target_toks < 600 else 0.60
    max_idle = max(32, int(eff_non_sink_toks * max_idle_ratio))
    if req_base + req_reserve > max_idle:
        scale = float(max_idle) / float(req_base + req_reserve)
        base_win = max(16, (int(req_base * scale) // 16) * 16)
        page_reserve = max(16, max_idle - base_win)
    else:
        base_win = req_base
        page_reserve = req_reserve
    idle_win = base_win + page_reserve

    tier2_frac = 0.52 if is_ward_heavy else 0.38
    req_act = 48 if is_ward_heavy else 32
    req_cold_q4 = 192 if is_ward_heavy else 128
    evict_batch = min(128, max(32, base_win))

    def _build_unified_layer_spec(use_q4: bool) -> dict[str, Any]:
        loc_kv = idle_win * bytes_per_kv_token
        # local_score [H_kv, idle_win] FP32 (4B) + local_exp [H_kv, idle_win] uint16 (2B) = 6B/tok/head
        loc_aux = idle_win * 6 * num_kv_heads
        rem_after_win = max(0, budget_cap_per_layer - sink_kv - loc_kv - loc_aux - tape_share_per_layer)

        # Tier 2: Pure Operator-Norm Ward + Plane-Bessel Prototypes (m_pages = 0!)
        cache_per_proto = num_kv_heads * 12
        head_stat_bytes = num_kv_heads * (14 * head_dim + 16)
        act_per_proto = num_kv_heads * (8 * head_dim + 20) + cache_per_proto
        cold_per_proto = (num_kv_heads * (head_dim + 24) + cache_per_proto) if use_q4 else 0

        tier2_cap = int(rem_after_win * tier2_frac)
        max_act_fit = max(0, (rem_after_win - head_stat_bytes) // max(1, act_per_proto))
        if max_act_fit <= 0:
            m_act = 0
            m_cold = 0
            m_tot = 0
            folded_bytes = 0
        else:
            rem_t2 = max(0, tier2_cap - head_stat_bytes)
            m_act = min(req_act, max(min(4, max_act_fit), rem_t2 // max(1, act_per_proto)), max_act_fit)
            if use_q4 and cold_per_proto > 0:
                rem_t2_cold = max(0, tier2_cap - head_stat_bytes - m_act * act_per_proto)
                max_cold_fit = max(0, (rem_after_win - head_stat_bytes - m_act * act_per_proto) // max(1, cold_per_proto))
                m_cold = min(req_cold_q4, rem_t2_cold // max(1, cold_per_proto), max_cold_fit)
            else:
                m_cold = 0
            m_tot = m_act + m_cold
            folded_bytes = (
                head_stat_bytes
                + m_act * num_kv_heads * (8 * head_dim + 20)
                + m_cold * num_kv_heads * (head_dim + 24)
                + m_tot * cache_per_proto
            )

        # Tier 1: Exact RHT-Q4 (or Layer-0 BF16) Age-Normalized H2O Atoms
        # atom_score FP32 (4B) + atom_exp uint16 (2B) + atom_pos_tag uint16 (2B) = 8 * H_kv B/slot
        atom_kv_slot = q4_kv_per_slot if use_q4 else bytes_per_kv_token
        atom_meta_slot = 8 * num_kv_heads
        atom_slot_total = atom_kv_slot + atom_meta_slot
        rem_atoms = max(0, rem_after_win - folded_bytes)
        atom_cap = rem_atoms // max(1, atom_slot_total)

        sp_kv = atom_cap * atom_kv_slot
        sp_meta = atom_cap * atom_meta_slot + loc_aux
        tot = sink_kv + loc_kv + sp_kv + sp_meta + folded_bytes
        return {
            "use_q4": bool(use_q4),
            "base_win": int(base_win),
            "page_reserve": int(page_reserve),
            "idle_win": int(idle_win),
            "evict_batch": int(evict_batch),
            "atom_cap": int(atom_cap),
            "atom_kv_slot_bytes": int(atom_kv_slot),
            "atom_meta_slot_bytes": int(atom_meta_slot),
            "m_act": int(m_act),
            "m_cold": int(m_cold),
            "m_pages": 0,
            "m_tot": int(m_tot),
            "sink_kv_bytes": int(sink_kv),
            "local_kv_bytes": int(loc_kv),
            "local_aux_bytes": int(loc_aux),
            "sparse_kv_bytes": int(sp_kv),
            "sparse_meta_bytes": int(sp_meta),
            "folded_state_bytes": int(folded_bytes),
            "total_bytes": int(tot),
        }

    std_use_q4 = True
    l0_use_q4 = not bool(cfg.v2_protect_layer0_bf16)
    std_spec = _build_unified_layer_spec(std_use_q4)
    l0_spec = _build_unified_layer_spec(l0_use_q4) if num_layers > 0 else std_spec

    n_std = max(0, num_layers - 1)
    tot_sink = (l0_spec["sink_kv_bytes"] + n_std * std_spec["sink_kv_bytes"]) if num_layers > 0 else 0
    tot_loc = (l0_spec["local_kv_bytes"] + n_std * std_spec["local_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_kv = (l0_spec["sparse_kv_bytes"] + n_std * std_spec["sparse_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_meta = (
        (l0_spec["sparse_meta_bytes"] + n_std * std_spec["sparse_meta_bytes"] + tape_ring_bytes)
        if num_layers > 0
        else 0
    )
    tot_fold = (l0_spec["folded_state_bytes"] + n_std * std_spec["folded_state_bytes"]) if num_layers > 0 else 0
    tot_ret = tot_sink + tot_loc + tot_sp_kv + tot_sp_meta + tot_fold

    tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    sat = True
    if tgt_total is not None:
        sat = (
            tot_ret <= tgt_total
            and (l0_spec["total_bytes"] + tape_share_per_layer) <= target_bytes_per_layer
            and (std_spec["total_bytes"] + tape_share_per_layer) <= target_bytes_per_layer
        )

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": std_spec["atom_kv_slot_bytes"],
        "meta_bytes_per_sparse_slot": std_spec["atom_meta_slot_bytes"],
        "storage_complexity": "O(1)",
        "effective_n_sink": int(eff_n_sink),
        "effective_window": int(idle_win),
        "cf2_base_window": int(base_win),
        "cf2_page_reserve": int(page_reserve),
        "effective_page_size": int(evict_batch),
        "effective_sparse_cap": int(std_spec["atom_cap"]),
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": int(std_spec["m_tot"]),
        "resolved_surprise_scorer": "local_attn_salience",
        "v2_std_spec": std_spec,
        "v2_layer0_spec": l0_spec,
        "cf2_spec": std_spec,
        "v2_tape_ring_bytes": int(tape_ring_bytes),
        "sink_kv_bytes_per_layer": std_spec["sink_kv_bytes"],
        "local_kv_bytes_per_layer": std_spec["local_kv_bytes"],
        "sparse_kv_bytes_per_layer": std_spec["sparse_kv_bytes"],
        "sparse_metadata_bytes_per_layer": std_spec["sparse_meta_bytes"] + tape_share_per_layer,
        "folded_state_bytes_per_layer": std_spec["folded_state_bytes"],
        "total_retained_bytes_per_layer": std_spec["total_bytes"] + tape_share_per_layer,
        "token_equiv_per_layer": (tot_ret / float(max(1, num_layers) * bytes_per_kv_token)),
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": tot_sink,
        "local_kv_bytes": tot_loc,
        "sparse_kv_bytes": tot_sp_kv,
        "sparse_metadata_bytes": tot_sp_meta,
        "folded_state_bytes": tot_fold,
        "total_retained_bytes": tot_ret,
        "target_budget_bytes": tgt_total,
        "budget_satisfied": sat,
        "byte_budget_scope": "kv_and_tape_excluding_static_router_luts",
        "router_static_bytes_per_vocab_entry": 6,
    }


def _resolve_cf2_c2_tape_tokens(cfg: FoldPolicyConfig, target_toks: int) -> int:
    """Dynamic-length uint24 TokenTape capacity scaling cleanly past 4,096 to 16K/32K+."""
    base = int(cfg.cf2_tape_tokens)
    if cfg.cf2_max_seq_len is not None and int(cfg.cf2_max_seq_len) > 0:
        return max(base, int(cfg.cf2_max_seq_len))
    if base > 4096:
        return base
    if target_toks >= 3072:
        return 32768
    if target_toks >= 1536:
        return 16384
    return 4096


def _compute_cf2_c2a_elastic_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact byte-accounted ledger for Cycle 2 Rung 1 `cf2_c2a_elastic` (page_reserve=0, alpha=1.0, FP16 Ward)."""
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    q4_kv_per_slot = num_kv_heads * (head_dim + 4)

    target_toks = int(cfg.target_budget_tokens) if cfg.target_budget_tokens is not None else 614
    target_bytes_per_layer = (
        int(cfg.target_budget_tokens) * bytes_per_kv_token
        if cfg.target_budget_tokens is not None
        else None
    )
    budget_cap_per_layer = (
        target_bytes_per_layer
        if (target_bytes_per_layer is not None and cfg.strict_byte_match)
        else target_toks * bytes_per_kv_token
    )

    eff_n_sink = 48 if target_toks >= 160 else min(48, max(16, target_toks // 4))
    eff_tape_tokens = _resolve_cf2_c2_tape_tokens(cfg, target_toks)
    tape_ring_bytes = eff_tape_tokens * 3 + 16
    tape_share_per_layer = (tape_ring_bytes + num_layers - 1) // max(1, num_layers) if num_layers > 0 else 0

    sink_kv = eff_n_sink * bytes_per_kv_token
    eff_non_sink_toks = max(
        16,
        (budget_cap_per_layer - sink_kv - tape_share_per_layer) // max(1, bytes_per_kv_token + 6 * num_kv_heads),
    )
    req_win = 256 if target_toks >= 1536 else 128
    max_win = max(16, (int(eff_non_sink_toks * 0.45) // 16) * 16) if target_toks < 320 else req_win
    base_win = min(req_win, max_win)
    page_reserve = 0
    hysteresis = min(64, max(16, base_win // 2))

    req_m_proto = 384 if target_toks >= 3072 else (256 if target_toks >= 1536 else 96)

    def _build_elastic_layer_spec(use_q4: bool) -> dict[str, Any]:
        loc_kv = base_win * bytes_per_kv_token
        loc_aux = base_win * 6 * num_kv_heads
        rem_after_win = max(0, budget_cap_per_layer - sink_kv - loc_kv - loc_aux - tape_share_per_layer)

        # Tier 2: All-Active FP16 Additive Coherent-RoPE + Value Ward (m_cold = 0, m_pages = 0)
        # Per-head stats include online document-only kappa_h (4 B/head): 14 * d_h + 20 B/head
        head_stat_bytes = num_kv_heads * (14 * head_dim + 20)
        proto_per_slot = num_kv_heads * (4 * head_dim + 32)
        tier2_cap = int(rem_after_win * 0.35)
        max_fit = max(0, (rem_after_win - head_stat_bytes) // max(1, proto_per_slot))
        if max_fit <= 0:
            m_proto = 0
            folded_bytes = 0
        else:
            rem_t2 = max(0, tier2_cap - head_stat_bytes)
            m_proto = min(req_m_proto, max(min(4, max_fit), rem_t2 // max(1, proto_per_slot)), max_fit)
            folded_bytes = head_stat_bytes + m_proto * proto_per_slot

        # Tier 1: Elastic RHT-Q4 (or Layer-0 BF16) Value-Weighted Cohesive H2O Atoms
        atom_kv_slot = q4_kv_per_slot if use_q4 else bytes_per_kv_token
        atom_meta_slot = 8 * num_kv_heads
        atom_slot_total = atom_kv_slot + atom_meta_slot
        rem_atoms = max(0, rem_after_win - folded_bytes)
        atom_cap = rem_atoms // max(1, atom_slot_total)

        sp_kv = atom_cap * atom_kv_slot
        sp_meta = atom_cap * atom_meta_slot + loc_aux
        tot = sink_kv + loc_kv + sp_kv + sp_meta + folded_bytes
        return {
            "use_q4": bool(use_q4),
            "base_win": int(base_win),
            "page_reserve": 0,
            "idle_win": int(base_win),
            "hysteresis": int(hysteresis),
            "atom_cap": int(atom_cap),
            "atom_kv_slot_bytes": int(atom_kv_slot),
            "atom_meta_slot_bytes": int(atom_meta_slot),
            "m_proto": int(m_proto),
            "m_act": int(m_proto),
            "m_cold": 0,
            "m_pages": 0,
            "m_tot": int(m_proto),
            "sink_kv_bytes": int(sink_kv),
            "local_kv_bytes": int(loc_kv),
            "local_aux_bytes": int(loc_aux),
            "sparse_kv_bytes": int(sp_kv),
            "sparse_meta_bytes": int(sp_meta),
            "folded_state_bytes": int(folded_bytes),
            "total_bytes": int(tot),
        }

    std_spec = _build_elastic_layer_spec(True)
    l0_spec = _build_elastic_layer_spec(not bool(cfg.v2_protect_layer0_bf16)) if num_layers > 0 else std_spec

    r_cap_hi = 384 if target_toks >= 1536 else 256
    replay_max_tokens = min(
        r_cap_hi,
        std_spec["atom_cap"] // 4,
        int(l0_spec["atom_cap"] * 0.75) if l0_spec["atom_cap"] > 0 else 0,
    )
    if replay_max_tokens <= 0 and min(std_spec["atom_cap"], l0_spec["atom_cap"]) >= 2:
        replay_max_tokens = min(std_spec["atom_cap"], l0_spec["atom_cap"]) // 2

    n_std = max(0, num_layers - 1)
    tot_sink = (l0_spec["sink_kv_bytes"] + n_std * std_spec["sink_kv_bytes"]) if num_layers > 0 else 0
    tot_loc = (l0_spec["local_kv_bytes"] + n_std * std_spec["local_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_kv = (l0_spec["sparse_kv_bytes"] + n_std * std_spec["sparse_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_meta = (
        (l0_spec["sparse_meta_bytes"] + n_std * std_spec["sparse_meta_bytes"] + tape_ring_bytes)
        if num_layers > 0
        else 0
    )
    tot_fold = (l0_spec["folded_state_bytes"] + n_std * std_spec["folded_state_bytes"]) if num_layers > 0 else 0
    tot_ret = tot_sink + tot_loc + tot_sp_kv + tot_sp_meta + tot_fold

    tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    sat = True
    if tgt_total is not None:
        sat = (
            tot_ret <= tgt_total
            and (l0_spec["total_bytes"] + tape_share_per_layer) <= target_bytes_per_layer
            and (std_spec["total_bytes"] + tape_share_per_layer) <= target_bytes_per_layer
        )

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": std_spec["atom_kv_slot_bytes"],
        "meta_bytes_per_sparse_slot": std_spec["atom_meta_slot_bytes"],
        "storage_complexity": "O(1)",
        "effective_n_sink": int(eff_n_sink),
        "effective_window": int(base_win),
        "cf2_base_window": int(base_win),
        "cf2_page_reserve": 0,
        "cf2_replay_max_tokens": int(replay_max_tokens),
        "effective_tape_tokens": int(eff_tape_tokens),
        "effective_page_size": int(base_win),
        "effective_sparse_cap": int(std_spec["atom_cap"]),
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": int(std_spec["m_proto"]),
        "resolved_surprise_scorer": "vw_cohesive_h2o",
        "v2_std_spec": std_spec,
        "v2_layer0_spec": l0_spec,
        "cf2_spec": std_spec,
        "v2_tape_ring_bytes": int(tape_ring_bytes),
        "boundary_state_bytes": 0,
        "sink_kv_bytes_per_layer": std_spec["sink_kv_bytes"],
        "local_kv_bytes_per_layer": std_spec["local_kv_bytes"],
        "sparse_kv_bytes_per_layer": std_spec["sparse_kv_bytes"],
        "sparse_metadata_bytes_per_layer": std_spec["sparse_meta_bytes"] + tape_share_per_layer,
        "folded_state_bytes_per_layer": std_spec["folded_state_bytes"],
        "total_retained_bytes_per_layer": std_spec["total_bytes"] + tape_share_per_layer,
        "token_equiv_per_layer": (tot_ret / float(max(1, num_layers) * bytes_per_kv_token)),
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": tot_sink,
        "local_kv_bytes": tot_loc,
        "sparse_kv_bytes": tot_sp_kv,
        "sparse_metadata_bytes": tot_sp_meta,
        "folded_state_bytes": tot_fold,
        "total_retained_bytes": tot_ret,
        "target_budget_bytes": tgt_total,
        "budget_satisfied": sat,
        "byte_budget_scope": "kv_and_tape_excluding_static_router_luts",
        "router_static_bytes_per_vocab_entry": 6,
    }


def _compute_cf2_c2_unified_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
    hidden_size: Optional[int] = None,
) -> dict[str, Any]:
    """Exact byte-accounted ledger for Cycle 2 Unified Mass Store & CFv3 (`cf2_c2b_unified`, `cf2_c2c_*`, `cf3_*`)."""
    is_countonly = cfg.uses_c2_countonly
    drop_phase_meta = cfg.uses_c2_countonly_realloc
    drop_unused_count_stats = drop_phase_meta
    uses_witness_l0 = cfg.uses_cf3_witness_l0
    uses_value_res_l0 = cfg.uses_cf3_value_res_l0
    is_calibrated = cfg.uses_c2_calibrated_kappa or is_countonly
    is_logn_only = cfg.uses_c2_logn_only
    uses_surp = cfg.uses_c2_surp
    has_tape = cfg.uses_uint24_tape
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    q4_kv_per_slot = num_kv_heads * (head_dim + 4)
    v_res_bytes_per_head = (head_dim // 8) + 2 if (head_dim % 8 == 0) else 0

    target_toks = int(cfg.target_budget_tokens) if cfg.target_budget_tokens is not None else 614
    target_bytes_per_layer = (
        int(cfg.target_budget_tokens) * bytes_per_kv_token
        if cfg.target_budget_tokens is not None
        else None
    )
    budget_cap_per_layer = (
        target_bytes_per_layer
        if (target_bytes_per_layer is not None and cfg.strict_byte_match)
        else target_toks * bytes_per_kv_token
    )

    eff_n_sink = 48 if target_toks >= 160 else min(48, max(16, target_toks // 4))
    eff_tape_tokens = _resolve_cf2_c2_tape_tokens(cfg, target_toks) if has_tape else 0
    tape_ring_bytes = (eff_tape_tokens * 3 + 16) if has_tape else 0
    surp_tape_bytes = eff_tape_tokens if (uses_surp and has_tape) else 0
    if uses_surp:
        eff_hidden = int(hidden_size) if (hidden_size is not None and int(hidden_size) > 0) else max(num_kv_heads * head_dim * 4, 2048)
        boundary_bytes = eff_hidden * kv_dtype_bytes
    else:
        boundary_bytes = 0
    shared_model_bytes = tape_ring_bytes + surp_tape_bytes + boundary_bytes
    shared_per_layer = (shared_model_bytes + num_layers - 1) // max(1, num_layers) if num_layers > 0 else 0

    sink_kv = eff_n_sink * bytes_per_kv_token
    eff_non_sink_toks = max(
        16,
        (budget_cap_per_layer - sink_kv - shared_per_layer) // max(1, bytes_per_kv_token + 6 * num_kv_heads),
    )
    req_win = 256 if target_toks >= 1536 else 128
    max_win = max(16, (int(eff_non_sink_toks * 0.45) // 16) * 16) if target_toks < 320 else req_win
    base_win = min(req_win, max_win)
    hysteresis = min(64, max(16, base_win // 2))

    # Fixed per-layer stats:
    #   Full Phase / calibrated: q_energy (4*H*d) + plane_shape (2*H*d) + v_rms2 (4*H) + (kappa_h, beta_h) (8*H) = H*(6*d + 12)
    #   Count-only arms (drop unused plane_shape + kappa_h!): q_energy (4*H*d) + v_rms2 (4*H) + beta_h (4*H) = H*(4*d + 8)
    full_fixed_stat_bytes = num_kv_heads * (6 * head_dim + (12 if is_calibrated else 4))
    fixed_stat_bytes = (
        num_kv_heads * (4 * head_dim + 8)
        if drop_unused_count_stats
        else full_fixed_stat_bytes
    )
    # Fixed-geometry `cf2_c2c_countonly` reserves the Phase stat budget when sizing slot_cap so its slot geometry
    # remains bit-for-bit identical to `cf2_c2c_calibrated`, while allocating only `fixed_stat_bytes` physically!
    cap_fixed_stat_bytes = full_fixed_stat_bytes if (is_countonly and not drop_phase_meta) else fixed_stat_bytes

    def _build_slot_layer_spec(
        use_q4: bool,
        *,
        uses_witness_cert: bool = False,
        uses_value_res: bool = False,
    ) -> dict[str, Any]:
        loc_kv = base_win * bytes_per_kv_token
        loc_aux = base_win * 6 * num_kv_heads
        rem_after_win = max(0, budget_cap_per_layer - sink_kv - loc_kv - loc_aux - shared_per_layer)

        # Unified Slot Store:
        #   Standard: KV + slot_n(4) + pos_tag(2) + pos_spread(2) + r2_band(8) + score(4) + exp(2) = 22 * H_kv B meta
        #   Count-only realloc: drops unused pos_spread(2) + r2_band(8) -> 12 * H_kv B meta (frees 10 B/head/slot!)
        slot_kv = q4_kv_per_slot if use_q4 else bytes_per_kv_token
        slot_meta = (12 if drop_phase_meta else 22) * num_kv_heads
        slot_total = slot_kv + slot_meta

        v_res_cap = 0
        v_res_bytes = 0
        if rem_after_win <= cap_fixed_stat_bytes:
            slot_cap = 0
            folded_bytes = 0
        else:
            folded_bytes = fixed_stat_bytes
            avail_slots = rem_after_win - cap_fixed_stat_bytes
            slot_cap = avail_slots // max(1, slot_total)
            if uses_value_res and v_res_bytes_per_head > 0 and slot_cap > 0:
                # Fit 18-B (d=128) RHT sign-packed value residual bank J = floor(10 * M / res_b_per_head)
                # strictly inside this layer's per-layer budget (`slot_cap * slot_total + J * H * res_b <= avail_slots`).
                avail_exact = rem_after_win - folded_bytes
                m_try = avail_exact // max(1, slot_total)
                while m_try > 0:
                    j_try = min(m_try, (10 * m_try) // v_res_bytes_per_head)
                    cost_try = m_try * slot_total + j_try * num_kv_heads * v_res_bytes_per_head
                    if cost_try <= avail_exact:
                        slot_cap = m_try
                        v_res_cap = j_try
                        v_res_bytes = j_try * num_kv_heads * v_res_bytes_per_head
                        break
                    m_try -= 1
                else:
                    slot_cap = 0
                    v_res_cap = 0
                    v_res_bytes = 0

        sp_kv = slot_cap * slot_kv
        sp_meta = slot_cap * slot_meta + loc_aux + v_res_bytes
        tot = sink_kv + loc_kv + sp_kv + sp_meta + folded_bytes
        return {
            "use_q4": bool(use_q4),
            "base_win": int(base_win),
            "page_reserve": 0,
            "idle_win": int(base_win),
            "hysteresis": int(hysteresis),
            "slot_cap": int(slot_cap),
            "atom_cap": int(slot_cap),
            "slot_kv_bytes": int(slot_kv),
            "slot_meta_bytes": int(slot_meta),
            "v_res_cap": int(v_res_cap),
            "v_res_bytes_per_head": int(v_res_bytes_per_head) if uses_value_res else 0,
            "v_res_bytes": int(v_res_bytes),
            "fixed_stat_bytes": int(folded_bytes),
            "is_calibrated": bool(is_calibrated),
            "is_logn_only": bool(is_logn_only),
            "is_countonly": bool(is_countonly),
            "drop_phase_meta": bool(drop_phase_meta),
            "drop_unused_count_stats": bool(drop_unused_count_stats),
            "uses_witness_cert": bool(uses_witness_cert),
            "uses_value_res": bool(uses_value_res),
            "uses_surp": bool(uses_surp),
            "m_act": 0,
            "m_cold": 0,
            "m_pages": 0,
            "m_tot": int(slot_cap),
            "sink_kv_bytes": int(sink_kv),
            "local_kv_bytes": int(loc_kv),
            "local_aux_bytes": int(loc_aux),
            "sparse_kv_bytes": int(sp_kv),
            "sparse_meta_bytes": int(sp_meta),
            "folded_state_bytes": int(folded_bytes),
            "total_bytes": int(tot),
        }

    std_spec = _build_slot_layer_spec(True, uses_witness_cert=False, uses_value_res=False)
    l0_spec = (
        _build_slot_layer_spec(
            not bool(cfg.v2_protect_layer0_bf16),
            uses_witness_cert=uses_witness_l0,
            uses_value_res=uses_value_res_l0,
        )
        if num_layers > 0
        else std_spec
    )

    if cfg.uses_tape_replay:
        r_cap_hi = 384 if target_toks >= 1536 else 256
        replay_max_tokens = min(
            r_cap_hi,
            std_spec["slot_cap"] // 4,
            int(l0_spec["slot_cap"] * 0.75) if l0_spec["slot_cap"] > 0 else 0,
        )
        if replay_max_tokens <= 0 and min(std_spec["slot_cap"], l0_spec["slot_cap"]) >= 2:
            replay_max_tokens = min(std_spec["slot_cap"], l0_spec["slot_cap"]) // 2
    else:
        replay_max_tokens = 0

    n_std = max(0, num_layers - 1)
    tot_sink = (l0_spec["sink_kv_bytes"] + n_std * std_spec["sink_kv_bytes"]) if num_layers > 0 else 0
    tot_loc = (l0_spec["local_kv_bytes"] + n_std * std_spec["local_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_kv = (l0_spec["sparse_kv_bytes"] + n_std * std_spec["sparse_kv_bytes"]) if num_layers > 0 else 0
    tot_sp_meta = (
        (l0_spec["sparse_meta_bytes"] + n_std * std_spec["sparse_meta_bytes"] + shared_model_bytes)
        if num_layers > 0
        else 0
    )
    tot_fold = (l0_spec["folded_state_bytes"] + n_std * std_spec["folded_state_bytes"]) if num_layers > 0 else 0
    tot_ret = tot_sink + tot_loc + tot_sp_kv + tot_sp_meta + tot_fold

    tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    sat = True
    if tgt_total is not None:
        sat = (
            tot_ret <= tgt_total
            and (l0_spec["total_bytes"] + shared_per_layer) <= target_bytes_per_layer
            and (std_spec["total_bytes"] + shared_per_layer) <= target_bytes_per_layer
        )

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": std_spec["slot_kv_bytes"],
        "meta_bytes_per_sparse_slot": std_spec["slot_meta_bytes"],
        "storage_complexity": "O(1)",
        "effective_n_sink": int(eff_n_sink),
        "effective_window": int(base_win),
        "cf2_base_window": int(base_win),
        "cf2_page_reserve": 0,
        "cf2_replay_max_tokens": int(replay_max_tokens),
        "effective_tape_tokens": int(eff_tape_tokens),
        "effective_page_size": int(base_win),
        "effective_sparse_cap": int(std_spec["slot_cap"]),
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": int(std_spec["slot_cap"]),
        "resolved_surprise_scorer": "proxy_b2_saturated_rd" if uses_surp else "rate_distortion_unified",
        "v2_std_spec": std_spec,
        "v2_layer0_spec": l0_spec,
        "cf2_spec": std_spec,
        "v2_tape_ring_bytes": int(tape_ring_bytes + surp_tape_bytes),
        "boundary_state_bytes": int(boundary_bytes),
        "sink_kv_bytes_per_layer": std_spec["sink_kv_bytes"],
        "local_kv_bytes_per_layer": std_spec["local_kv_bytes"],
        "sparse_kv_bytes_per_layer": std_spec["sparse_kv_bytes"],
        "sparse_metadata_bytes_per_layer": std_spec["sparse_meta_bytes"] + shared_per_layer,
        "folded_state_bytes_per_layer": std_spec["folded_state_bytes"],
        "total_retained_bytes_per_layer": std_spec["total_bytes"] + shared_per_layer,
        "token_equiv_per_layer": (tot_ret / float(max(1, num_layers) * bytes_per_kv_token)),
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": tot_sink,
        "local_kv_bytes": tot_loc,
        "sparse_kv_bytes": tot_sp_kv,
        "sparse_metadata_bytes": tot_sp_meta,
        "folded_state_bytes": tot_fold,
        "total_retained_bytes": tot_ret,
        "target_budget_bytes": tgt_total,
        "budget_satisfied": sat,
        "byte_budget_scope": "kv_and_tape_excluding_static_router_luts",
        "router_static_bytes_per_vocab_entry": 6,
    }


def _compute_keydiff_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact strict-byte ledger for KeyDiff (arXiv:2504.15364v4 §3.2).

    Layout per layer:
      M = 8 bytes (one physically backed int64 next-position counter)
      P = H * (2 * D * s + 8) bytes per retained token (post-RoPE K, V + int64 position)
      C = floor((B - M) / P)
      planned = L * (M + C * P)
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (cfg.n_sink + cfg.window + cfg.sparse_cap)
    )
    target_bytes_per_layer = int(target_toks) * bytes_per_kv_token
    fixed_meta = 8
    meta_per_slot = 8 * num_kv_heads
    slot_bytes = bytes_per_kv_token + meta_per_slot
    capacity = (target_bytes_per_layer - fixed_meta) // slot_bytes
    if capacity < 1:
        raise ValueError(
            f"KeyDiff budget {target_bytes_per_layer} B/layer cannot hold one slot "
            f"(requires >= {fixed_meta + slot_bytes} B/layer)"
        )

    total_per_layer = fixed_meta + capacity * slot_bytes
    total_retained = total_per_layer * num_layers
    target_total = target_bytes_per_layer * num_layers
    token_equiv = total_per_layer / float(bytes_per_kv_token) if bytes_per_kv_token > 0 else 0.0

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": bytes_per_kv_token,
        "meta_bytes_per_sparse_slot": meta_per_slot,
        "storage_complexity": "O(1)",
        "effective_n_sink": 0,
        "effective_window": 0,
        "effective_page_size": 0,
        "effective_sparse_cap": int(capacity),
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": 0,
        "resolved_surprise_scorer": "none",
        "keydiff_capacity": int(capacity),
        "keydiff_slot_bytes": int(slot_bytes),
        "keydiff_meta_fixed_bytes": int(fixed_meta),
        "sink_kv_bytes_per_layer": 0,
        "local_kv_bytes_per_layer": 0,
        "sparse_kv_bytes_per_layer": int(capacity * bytes_per_kv_token),
        "sparse_metadata_bytes_per_layer": int(fixed_meta + capacity * meta_per_slot),
        "folded_state_bytes_per_layer": 0,
        "total_retained_bytes_per_layer": int(total_per_layer),
        "token_equiv_per_layer": float(token_equiv),
        "target_budget_bytes_per_layer": int(target_bytes_per_layer),
        "sink_kv_bytes": 0,
        "local_kv_bytes": 0,
        "sparse_kv_bytes": int(capacity * bytes_per_kv_token * num_layers),
        "sparse_metadata_bytes": int((fixed_meta + capacity * meta_per_slot) * num_layers),
        "folded_state_bytes": 0,
        "total_retained_bytes": int(total_retained),
        "target_budget_bytes": int(target_total),
        "budget_satisfied": bool(total_per_layer <= target_bytes_per_layer and total_retained <= target_total),
    }


def _compute_cf2_replay_only_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact strict-byte ledger for Raw-Token-Log Replay-Only Control (`cf2_replay_only`).

    Uses CFv2's exact lexical CSR router + 64-token warm-up + uint24 token tape + BF16 sinks
    + BF16 local window + dedicated BF16 replay buffer, with ZERO folded slots (`slot_cap = 0`).
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    target_toks = int(cfg.target_budget_tokens) if cfg.target_budget_tokens is not None else 614
    target_bytes_per_layer = (
        int(cfg.target_budget_tokens) * bytes_per_kv_token
        if cfg.target_budget_tokens is not None
        else None
    )
    budget_cap_per_layer = (
        target_bytes_per_layer
        if (target_bytes_per_layer is not None and cfg.strict_byte_match)
        else target_toks * bytes_per_kv_token
    )

    eff_n_sink = 48 if target_toks >= 160 else min(48, max(16, target_toks // 4))
    eff_tape_tokens = _resolve_cf2_c2_tape_tokens(cfg, target_toks)
    tape_ring_bytes = eff_tape_tokens * 3 + 16
    shared_per_layer = (tape_ring_bytes + num_layers - 1) // num_layers

    sink_kv = eff_n_sink * bytes_per_kv_token
    rem_after_sink_tape = max(0, budget_cap_per_layer - sink_kv - shared_per_layer)
    avail_toks = rem_after_sink_tape // max(1, bytes_per_kv_token)
    if avail_toks < 2:
        raise ValueError(
            f"cf2_replay_only budget {budget_cap_per_layer} B/layer cannot hold sinks + local + replay "
            f"(avail_toks={avail_toks} after {eff_n_sink} sinks and {shared_per_layer} B/layer tape)"
        )

    r_cap_hi = 384 if target_toks >= 1536 else 256
    min_local = min(128, max(16, avail_toks // 2))
    replay_cap = min(r_cap_hi, max(1, avail_toks - min_local))
    base_win = avail_toks - replay_cap

    loc_kv = base_win * bytes_per_kv_token
    rep_kv = replay_cap * bytes_per_kv_token
    layer_kv_bytes = sink_kv + loc_kv + rep_kv
    tot_ret = num_layers * layer_kv_bytes + tape_ring_bytes
    tgt_total = target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    per_layer_incl_share = layer_kv_bytes + shared_per_layer
    sat = True
    if tgt_total is not None and target_bytes_per_layer is not None:
        sat = bool(tot_ret <= tgt_total and per_layer_incl_share <= target_bytes_per_layer)

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": bytes_per_kv_token,
        "meta_bytes_per_sparse_slot": 0,
        "storage_complexity": "O(1)",
        "effective_n_sink": int(eff_n_sink),
        "effective_window": int(base_win),
        "cf2_base_window": int(base_win),
        "cf2_page_reserve": 0,
        "cf2_replay_max_tokens": int(replay_cap),
        "effective_tape_tokens": int(eff_tape_tokens),
        "effective_page_size": int(base_win),
        "effective_sparse_cap": 0,
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": 0,
        "resolved_surprise_scorer": "none",
        "v2_tape_ring_bytes": int(tape_ring_bytes),
        "boundary_state_bytes": 0,
        "sink_kv_bytes_per_layer": int(sink_kv),
        "local_kv_bytes_per_layer": int(loc_kv),
        "sparse_kv_bytes_per_layer": int(rep_kv),
        "sparse_metadata_bytes_per_layer": int(shared_per_layer),
        "folded_state_bytes_per_layer": 0,
        "total_retained_bytes_per_layer": int(per_layer_incl_share),
        "token_equiv_per_layer": float(tot_ret / float(num_layers * bytes_per_kv_token)),
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        "sink_kv_bytes": int(sink_kv * num_layers),
        "local_kv_bytes": int(loc_kv * num_layers),
        "sparse_kv_bytes": int(rep_kv * num_layers),
        "sparse_metadata_bytes": int(tape_ring_bytes),
        "folded_state_bytes": 0,
        "total_retained_bytes": int(tot_ret),
        "target_budget_bytes": tgt_total,
        "budget_satisfied": sat,
    }


def _compute_turboquant_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact strict-byte ledger for TurboQuant (arXiv:2504.19874v1 Algorithms 1-2)
    and Layer-0 BF16 steelman (`turboquant_l0_bf16` / `turboquant_l0_bf16_fifo`).

    Standard layout:
      F       = 4 * (2 * D^2 + 2^b)                             shared tables, once per runner
      M       = 8                                               int64 next_pos per layer
      P       = H * (2 * ceil(D*b/8) + ceil(D/8) + 12)          bytes per token per quantized layer
      C       = floor((B - M - ceil(F / L)) / P)                uniform capacity per layer
      planned = F + L * (M + C * P)                             whole-model retained bytes

    Layer-0 BF16 matched layout (`turboquant_l0_bf16`):
      Layer 0 stores C exact BF16 tokens (`P_0 = 2 * H * D * s`), subtracting L0 BF16 bytes
      from the shared whole-model target `L * B` across layers `1..L-1` (each at `P` bytes/token):
      C       = floor((L * B - F - L * M) / (P_0 + (L - 1) * P))
      planned = F + (M + C * P_0) + (L - 1) * (M + C * P) <= L * B
    """
    from .turboquant import turboquant_slot_bytes, turboquant_table_bytes

    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    l0_bf16 = cfg.method in ("turboquant_l0_bf16", "turboquant_l0_bf16_fifo")
    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (cfg.n_sink + cfg.window + cfg.sparse_cap)
    )
    target_bytes_per_layer = int(target_toks) * bytes_per_kv_token
    target_total = target_bytes_per_layer * num_layers
    b = int(cfg.turboquant_mse_bits)
    fixed_meta = 8
    n_quant_layers = (num_layers - 1) if l0_bf16 else num_layers
    table_bytes = turboquant_table_bytes(head_dim, b) if n_quant_layers > 0 else 0
    table_share_per_layer = (table_bytes + num_layers - 1) // num_layers
    slot_bytes = turboquant_slot_bytes(num_kv_heads, head_dim, b)
    norm_meta_per_slot = 12 * num_kv_heads
    payload_per_slot = slot_bytes - norm_meta_per_slot

    if l0_bf16:
        denom_per_token = bytes_per_kv_token + n_quant_layers * slot_bytes
        avail_total = target_total - table_bytes - num_layers * fixed_meta
        capacity = avail_total // denom_per_token
        if capacity < 1:
            raise ValueError(
                f"TurboQuant L0-BF16 (b={b}) budget {target_total} B cannot hold one slot "
                f"(requires >= {table_bytes + num_layers * fixed_meta + denom_per_token} B)"
            )
        l0_layer_max_bytes = fixed_meta + capacity * bytes_per_kv_token
        layer_max_bytes = fixed_meta + capacity * slot_bytes
        planned_total = table_bytes + l0_layer_max_bytes + n_quant_layers * layer_max_bytes
        per_layer_incl_share = (planned_total + num_layers - 1) // num_layers
        sparse_kv_total = capacity * bytes_per_kv_token + n_quant_layers * capacity * payload_per_slot
        sparse_meta_total = table_bytes + num_layers * fixed_meta + n_quant_layers * capacity * norm_meta_per_slot
        comparison_label = "turboquant_l0_bf16_fifo" if cfg.turboquant_overflow == "fifo" else "turboquant_l0_bf16"
    else:
        capacity = (target_bytes_per_layer - fixed_meta - table_share_per_layer) // slot_bytes
        if capacity < 1:
            raise ValueError(
                f"TurboQuant (b={b}) budget {target_bytes_per_layer} B/layer cannot hold one slot "
                f"(requires >= {fixed_meta + table_share_per_layer + slot_bytes} B/layer)"
            )
        l0_layer_max_bytes = fixed_meta + capacity * slot_bytes
        layer_max_bytes = l0_layer_max_bytes
        planned_total = table_bytes + num_layers * layer_max_bytes
        per_layer_incl_share = layer_max_bytes + table_share_per_layer
        sparse_kv_total = capacity * payload_per_slot * num_layers
        sparse_meta_total = table_bytes + num_layers * (fixed_meta + capacity * norm_meta_per_slot)
        comparison_label = "turboquant_fifo" if cfg.turboquant_overflow == "fifo" else "turboquant"

    token_equiv = planned_total / float(num_layers * bytes_per_kv_token) if bytes_per_kv_token > 0 else 0.0

    return {
        "method": cfg.method,
        "comparison_label": comparison_label,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "bytes_per_sparse_slot": int(payload_per_slot),
        "meta_bytes_per_sparse_slot": int(norm_meta_per_slot),
        "storage_complexity": "O(1)",
        "effective_n_sink": 0,
        "effective_window": 0,
        "effective_page_size": 0,
        "effective_sparse_cap": int(capacity),
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": 0,
        "resolved_surprise_scorer": "none",
        "turboquant_mse_bits": b,
        "turboquant_overflow": str(cfg.turboquant_overflow),
        "turboquant_l0_bf16": bool(l0_bf16),
        "turboquant_l0_slot_bytes": int(bytes_per_kv_token if l0_bf16 else slot_bytes),
        "turboquant_l0_layer_max_bytes": int(l0_layer_max_bytes),
        "turboquant_table_bytes": int(table_bytes),
        "turboquant_table_share_per_layer": int(table_share_per_layer),
        "turboquant_slot_bytes": int(slot_bytes),
        "turboquant_meta_fixed_bytes": int(fixed_meta),
        "turboquant_capacity": int(capacity),
        "turboquant_layer_max_bytes": int(layer_max_bytes),
        "sink_kv_bytes_per_layer": 0,
        "local_kv_bytes_per_layer": 0,
        "sparse_kv_bytes_per_layer": int(sparse_kv_total // num_layers),
        "sparse_metadata_bytes_per_layer": int((sparse_meta_total + num_layers - 1) // num_layers),
        "folded_state_bytes_per_layer": 0,
        "total_retained_bytes_per_layer": int(per_layer_incl_share),
        "token_equiv_per_layer": float(token_equiv),
        "target_budget_bytes_per_layer": int(target_bytes_per_layer),
        "sink_kv_bytes": 0,
        "local_kv_bytes": 0,
        "sparse_kv_bytes": int(sparse_kv_total),
        "sparse_metadata_bytes": int(sparse_meta_total),
        "folded_state_bytes": 0,
        "total_retained_bytes": int(planned_total),
        "target_budget_bytes": int(target_total),
        "budget_satisfied": bool(per_layer_incl_share <= target_bytes_per_layer and planned_total <= target_total),
    }


def _align8(x: int) -> int:
    return ((int(x) + 7) // 8) * 8


def attention_matching_arena_bytes(
    c: int,
    r: int,
    head_dim: int,
    kv_dtype_bytes: int,
    *,
    include_row_max: bool = True,
) -> int:
    """Exact 8-byte-aligned reusable fitting arena size A'(c, r) (or legacy A(c, r)) for one KV head."""
    D = int(head_dim)
    s = int(kv_dtype_bytes)
    c_i = int(c)
    r_i = int(r)
    base = (
        _align8(r_i * D * s)     # Sampled Q in model dtype
        + _align8(4 * r_i * D)   # Full-attention target Y in FP32
        + _align8(8 * r_i)       # Log mass logZ in FP64
        + _align8(c_i * D * s)   # Selected K in model dtype
        + _align8(8 * c_i)       # Int64 source index
        + _align8(4 * c_i)       # FP32 selection score
        + _align8(8 * c_i * c_i) # Reusable FP64 Gram / QR factor
        + _align8(8 * c_i * D)   # Transformed value RHS in FP64
        + _align8(64 * c_i)      # Eight FP64 solver vectors
    )
    if include_row_max:
        base += _align8(4 * r_i) # Per-row logit max s_i in FP32
    return base


def _compute_attention_matching_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
    hidden_size: Optional[int] = None,
    num_q_heads: Optional[int] = None,
) -> dict[str, Any]:
    """Exact strict-byte ledger for Attention Matching (arXiv:2602.16284v2 §§3.1-3.3).

    Per layer:
      M = 16                  two int64 fields: [next_pos, phase]
      E = 2 * H * D * s       bytes per exact slot (prefix S + live-tail W)
      P = H * (2 * D * s + 4) bytes per fitted slot (K, fitted V, FP32 beta per head)
    Shared during build (freed before query):
      tape  = 4 * T_max       compact int32 document token tape
      arena = A'(c, r)        one reusable fitting arena for one KV head, r = min(T_max * G, 2 * c)
    Choose largest integer C >= 1 such that:
      serve(C) = L * (M + (S + W) * E + C * P) <= L * B
      build(C) = L * (M + S * E + C * P) + 4 * T_max + A'(C, r) <= L * B
      ledger   = max(serve(C), build(C)) <= L * B
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if num_q_heads is None:
        if hidden_size is not None and int(hidden_size) > 0 and int(head_dim) > 0 and (int(hidden_size) % int(head_dim) == 0):
            eff_q_heads = max(num_kv_heads, int(hidden_size) // int(head_dim))
        else:
            eff_q_heads = int(num_kv_heads)
    else:
        eff_q_heads = int(num_q_heads)
    if eff_q_heads < num_kv_heads or eff_q_heads % num_kv_heads != 0:
        raise ValueError(f"Invalid GQA head geometry: num_q_heads={eff_q_heads}, num_kv_heads={num_kv_heads}")
    G = eff_q_heads // num_kv_heads

    E = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    P = num_kv_heads * (2 * head_dim * kv_dtype_bytes + 4)
    M = 16
    S = int(cfg.am_prefix_tokens) if bool(cfg.am_preserve_prefix) else 0
    W = int(cfg.am_live_tail_window)
    T_max = int(cfg.am_max_doc_tokens)
    include_row_max = bool(cfg.am_use_row_max_arena)

    target_toks = (
        int(cfg.target_budget_tokens)
        if cfg.target_budget_tokens is not None
        else (cfg.n_sink + cfg.window + cfg.sparse_cap)
    )
    B = int(target_toks) * E
    target_total = num_layers * B

    def _eval_c(c_val: int) -> tuple[int, int, int, int]:
        r_val = min(T_max * G, 2 * c_val)
        a_val = attention_matching_arena_bytes(c_val, r_val, head_dim, kv_dtype_bytes, include_row_max=include_row_max)
        serve_val = num_layers * (M + (S + W) * E + c_val * P)
        build_val = num_layers * (M + S * E + c_val * P) + 4 * T_max + a_val
        return r_val, a_val, serve_val, build_val

    # Upper bound from serve(c) <= target_total
    serve_max_c = (B - M - (S + W) * E) // P
    if serve_max_c < 1:
        raise ValueError(
            f"Attention Matching budget {B} B/layer cannot hold S={S} prefix + W={W} live-tail slots + 1 fitted slot "
            f"(requires >= {M + (S + W) * E + P} B/layer)"
        )

    # Binary search largest c in [1, serve_max_c] with max(serve(c), build(c)) <= target_total
    lo, hi = 1, serve_max_c
    best_c = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        _, _, sv, bv = _eval_c(mid)
        if max(sv, bv) <= target_total:
            best_c = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if best_c < 1:
        _, a1, sv1, bv1 = _eval_c(1)
        raise ValueError(
            f"Attention Matching budget {target_total} B total cannot hold even 1 fitted slot "
            f"(c=1 requires max(serve={sv1}, build={bv1}) B with arena={a1} B, tape={4 * T_max} B)"
        )

    r_max, arena_b, serve_b, build_b = _eval_c(best_c)
    ledger_total = max(serve_b, build_b)
    per_layer_ledger = (ledger_total + num_layers - 1) // num_layers
    token_equiv = ledger_total / float(num_layers * E) if E > 0 else 0.0

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "num_q_heads": eff_q_heads,
        "gqa_group_size": G,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": E,
        "bytes_per_sparse_slot": E,
        "meta_bytes_per_sparse_slot": 4 * num_kv_heads,
        "storage_complexity": "O(1)",
        "effective_n_sink": int(S),
        "effective_window": W,
        "effective_page_size": 0,
        "effective_sparse_cap": int(best_c),
        "effective_span_len": 1,
        "effective_spans_per_page": 0,
        "keep_per_page": 0,
        "effective_boltz_m_c": 0,
        "resolved_surprise_scorer": "none",
        "am_profile": str(cfg.am_profile),
        "am_ref_source": str(cfg.am_ref_source),
        "am_mass_shift": str(cfg.am_mass_shift),
        "am_beta_min": None if cfg.am_beta_min is None else float(cfg.am_beta_min),
        "am_beta_max": None if cfg.am_beta_max is None else float(cfg.am_beta_max),
        "am_pg_iters": int(cfg.am_pg_iters),
        "am_preserve_prefix": bool(cfg.am_preserve_prefix),
        "am_prefix_tokens": int(S),
        "am_use_row_max_arena": bool(include_row_max),
        "am_capacity": int(best_c),
        "am_live_tail_window": int(W),
        "am_max_doc_tokens": int(T_max),
        "am_max_ref_queries": int(r_max),
        "am_meta_fixed_bytes": int(M),
        "am_fitted_slot_bytes": int(P),
        "am_tail_slot_bytes": int(E),
        "am_tape_max_bytes": int(4 * T_max),
        "am_arena_bytes": int(arena_b),
        "am_serve_bytes": int(serve_b),
        "am_build_bytes": int(build_b),
        "am_fit_tile_size": int(cfg.am_fit_tile_size),
        "sink_kv_bytes_per_layer": int(S * E),
        "local_kv_bytes_per_layer": int(W * E),
        "sparse_kv_bytes_per_layer": int(best_c * E),
        "sparse_metadata_bytes_per_layer": int(M + best_c * 4 * num_kv_heads),
        "folded_state_bytes_per_layer": 0,
        "total_retained_bytes_per_layer": int(per_layer_ledger),
        "token_equiv_per_layer": float(token_equiv),
        "target_budget_bytes_per_layer": int(B),
        "sink_kv_bytes": int(num_layers * S * E),
        "local_kv_bytes": int(num_layers * W * E),
        "sparse_kv_bytes": int(num_layers * best_c * E),
        "sparse_metadata_bytes": int(num_layers * (M + best_c * 4 * num_kv_heads)),
        "folded_state_bytes": 0,
        "total_retained_bytes": int(ledger_total),
        "target_budget_bytes": int(target_total),
        "budget_satisfied": bool(ledger_total <= target_total and per_layer_ledger <= B),
    }


def compute_memory_budget(
    cfg: FoldPolicyConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype_bytes: int = 2,
    hidden_size: Optional[int] = None,
    num_q_heads: Optional[int] = None,
) -> dict[str, Any]:
    """
    Compute exact per-layer and total-model retained memory bytes and enforce
    strict byte-budget fairness when cfg.strict_byte_match and cfg.target_budget_tokens are set.
    Matches live_retained_bytes() to the exact byte when cache is full!
    """
    if cfg.is_cf2_c2_elastic:
        return _compute_cf2_c2a_elastic_budget(cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes)
    if cfg.is_cf2_c2_unified:
        return _compute_cf2_c2_unified_budget(
            cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes, hidden_size=hidden_size
        )
    if cfg.is_cf2_replay_only:
        return _compute_cf2_replay_only_budget(
            cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes
        )
    if cfg.is_cf2_unified:
        return _compute_cf2_q4_unified_budget(cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes)
    if cfg.is_cf2_safe:
        return _compute_cf2_safe_int8_budget(cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes)
    if cfg.method == "kivi_2bit":
        return _compute_kivi_2bit_budget(cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes)
    if cfg.method == "keydiff":
        return _compute_keydiff_budget(cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes)
    if cfg.method in ("turboquant", "turboquant_fifo", "turboquant_l0_bf16", "turboquant_l0_bf16_fifo"):
        return _compute_turboquant_budget(cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes)
    if cfg.method == "attention_matching":
        return _compute_attention_matching_budget(
            cfg,
            num_layers,
            num_kv_heads,
            head_dim,
            kv_dtype_bytes,
            hidden_size=hidden_size,
            num_q_heads=num_q_heads,
        )
    if cfg.is_v2 or cfg.method in ("h2o_q4", "h2o_q4_replay"):
        return _compute_v2_or_h2oq4_budget(
            cfg, num_layers, num_kv_heads, head_dim, kv_dtype_bytes, hidden_size=hidden_size
        )

    bytes_per_kv_token = 2 * num_kv_heads * head_dim * kv_dtype_bytes
    eff_window = cfg.window
    eff_sparse_cap = cfg.sparse_cap
    target_bytes_per_layer: Optional[int] = None

    if cfg.method == "full_kv":
        storage_complexity = "O(L)"
        eff_sparse_cap = 0
        eff_window = 0
    elif cfg.method == "quest_query_aware":
        storage_complexity = "O(L)"
    elif cfg.method in ("snapkv_pooled", "snapkv_maxpool5"):
        storage_complexity = "O(L)_prefill"
    else:
        storage_complexity = "O(1)"

    if cfg.target_budget_tokens is not None:
        target_bytes_per_layer = int(cfg.target_budget_tokens) * bytes_per_kv_token

    if cfg.method in ("streaming_llm", "streaming_rerotated"):
        eff_sparse_cap = 0
        if cfg.target_budget_tokens is not None and cfg.strict_byte_match:
            eff_window = max(0, int(cfg.target_budget_tokens) - cfg.n_sink)

    # Effective page size guarantees zero unbudgeted local slack: active_local_len <= eff_window ALWAYS!
    if cfg.method in CONTEXT_FOLDING_METHODS or cfg.method in ("token_topk_surprise", "fixed_grid_ablation", "quest_fixed_block"):
        if eff_window >= 128:
            eff_page_size = min(cfg.page_size, max(64, eff_window // 2))
        else:
            eff_page_size = min(cfg.page_size, max(1, eff_window))
    else:
        eff_page_size = cfg.page_size

    eff_span = cfg.effective_span_len_raw()
    if eff_span > eff_page_size and eff_page_size > 0:
        eff_span = eff_page_size

    eff_m_c = _resolve_boltzmann_m_c(cfg, eff_window, kv_dtype_bytes)
    folded_state_per_layer = _folded_state_bytes_per_layer(
        cfg, num_kv_heads, head_dim, eff_m_c, eff_window, kv_dtype_bytes
    )
    aux_meta_per_layer = _aux_running_bytes_per_layer(cfg, num_kv_heads, head_dim, eff_window)
    meta_per_slot = _metadata_bytes_per_sparse_slot(cfg, num_kv_heads, head_dim, kv_dtype_bytes)

    if cfg.method == "fold_only":
        eff_sparse_cap = 0
        if target_bytes_per_layer is not None and cfg.strict_byte_match:
            fixed = cfg.n_sink * bytes_per_kv_token + folded_state_per_layer + aux_meta_per_layer
            rem = max(0, target_bytes_per_layer - fixed)
            max_win = rem // bytes_per_kv_token
            if eff_window > max_win:
                eff_window = max_win
                if eff_window >= 128:
                    eff_page_size = min(cfg.page_size, max(64, eff_window // 2))
                else:
                    eff_page_size = min(cfg.page_size, max(1, eff_window))
    elif cfg.method not in ("full_kv", "streaming_llm", "streaming_rerotated"):
        if target_bytes_per_layer is not None and cfg.strict_byte_match:
            fixed = (
                cfg.n_sink * bytes_per_kv_token
                + eff_window * bytes_per_kv_token
                + folded_state_per_layer
                + aux_meta_per_layer
            )
            rem = max(0, target_bytes_per_layer - fixed)
            per_slot = bytes_per_kv_token + meta_per_slot
            max_slots = rem // per_slot if per_slot > 0 else 0
            if cfg.method in ATOMIC_SPAN_METHODS and eff_span >= 2:
                eff_sparse_cap = (max_slots // eff_span) * eff_span
            elif cfg.method == "quest_query_aware" and eff_span >= 2:
                eff_sparse_cap = (max_slots // eff_span) * eff_span
            else:
                eff_sparse_cap = max_slots

            # Guarantee Hybrid* total bytes <= SparseOnly total bytes <= target_budget_bytes
            if cfg.method in HYBRID_METHODS and cfg.method != "fold_only":
                sp_ref_cfg = FoldPolicyConfig(
                    method="sparse_only",
                    n_sink=cfg.n_sink,
                    window=cfg.window,
                    page_size=cfg.page_size,
                    span_len=cfg.span_len,
                    spans_per_page=cfg.spans_per_page,
                    sparse_cap=cfg.sparse_cap,
                    strict_byte_match=True,
                    target_budget_tokens=cfg.target_budget_tokens,
                    head_selection_mode=cfg.head_selection_mode,
                    surprise_scorer=cfg.surprise_scorer,
                    consensus_surprisal_weight=cfg.consensus_surprisal_weight,
                )
                sp_aux = _aux_running_bytes_per_layer(sp_ref_cfg, num_kv_heads, head_dim, eff_window)
                sp_meta_slot = _metadata_bytes_per_sparse_slot(sp_ref_cfg, num_kv_heads, head_dim, kv_dtype_bytes)
                sp_per_slot = bytes_per_kv_token + sp_meta_slot
                sp_fixed = cfg.n_sink * bytes_per_kv_token + eff_window * bytes_per_kv_token + sp_aux
                sp_rem = max(0, target_bytes_per_layer - sp_fixed)
                sp_max_slots = sp_rem // sp_per_slot if sp_per_slot > 0 else 0
                sp_cap = (sp_max_slots // eff_span) * eff_span if eff_span >= 2 else sp_max_slots
                sp_total = sp_fixed + sp_cap * sp_per_slot
                hyb_total = fixed + eff_sparse_cap * per_slot
                step = eff_span if (cfg.method in ATOMIC_SPAN_METHODS and eff_span >= 2) else 1
                while hyb_total > sp_total and eff_sparse_cap >= step:
                    eff_sparse_cap -= step
                    hyb_total = fixed + eff_sparse_cap * per_slot
        else:
            if cfg.method in ATOMIC_SPAN_METHODS and eff_span >= 2:
                eff_sparse_cap = (cfg.sparse_cap // eff_span) * eff_span
            elif cfg.method == "quest_query_aware" and eff_span >= 2:
                eff_sparse_cap = (cfg.sparse_cap // eff_span) * eff_span

    # Effective per-page keep count (scales proportionally if eff_page_size < cfg.page_size)
    if cfg.method in ("fold_only", "streaming_llm", "streaming_rerotated", "full_kv"):
        eff_spans_per_page = 0
        keep_per_page = 0
    elif cfg.method == "token_topk_surprise":
        raw_keep = max(1, (cfg.spans_per_page * cfg.span_len * eff_page_size) // max(1, cfg.page_size)) if eff_sparse_cap > 0 else 0
        keep_per_page = min(raw_keep, eff_page_size, eff_sparse_cap)
        eff_spans_per_page = keep_per_page
    elif cfg.method in ATOMIC_SPAN_METHODS:
        if eff_sparse_cap <= 0 or eff_span <= 0:
            eff_spans_per_page = 0
            keep_per_page = 0
        else:
            scaled_k = max(1, (cfg.spans_per_page * eff_page_size) // max(1, cfg.page_size))
            max_k_page = eff_page_size // eff_span
            max_k_cap = eff_sparse_cap // eff_span
            eff_spans_per_page = max(0, min(scaled_k, max_k_page, max_k_cap))
            keep_per_page = eff_spans_per_page * eff_span
    else:
        eff_spans_per_page = 0
        keep_per_page = 0

    sink_kv_per_layer = cfg.n_sink * bytes_per_kv_token if cfg.method != "full_kv" else 0
    local_kv_per_layer = eff_window * bytes_per_kv_token if cfg.method != "full_kv" else 0
    sparse_kv_per_layer = eff_sparse_cap * bytes_per_kv_token
    sparse_meta_per_layer = eff_sparse_cap * meta_per_slot + aux_meta_per_layer

    total_per_layer = (
        sink_kv_per_layer
        + local_kv_per_layer
        + sparse_kv_per_layer
        + sparse_meta_per_layer
        + folded_state_per_layer
    )
    token_equiv_per_layer = total_per_layer / float(bytes_per_kv_token) if bytes_per_kv_token > 0 else 0.0

    target_bytes_total = (
        target_bytes_per_layer * num_layers if target_bytes_per_layer is not None else None
    )
    budget_satisfied = True
    if target_bytes_per_layer is not None and cfg.method != "full_kv":
        budget_satisfied = total_per_layer <= target_bytes_per_layer

    return {
        "method": cfg.method,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_dtype_bytes": kv_dtype_bytes,
        "bytes_per_kv_token": bytes_per_kv_token,
        "meta_bytes_per_sparse_slot": meta_per_slot,
        "storage_complexity": storage_complexity,
        # Effective policy geometry
        "effective_n_sink": cfg.n_sink if cfg.method != "full_kv" else 0,
        "effective_window": eff_window,
        "effective_page_size": eff_page_size,
        "effective_sparse_cap": eff_sparse_cap,
        "effective_span_len": eff_span,
        "effective_spans_per_page": eff_spans_per_page,
        "keep_per_page": keep_per_page,
        "effective_boltz_m_c": eff_m_c,
        "resolved_surprise_scorer": cfg.resolved_surprise_scorer(),
        # Per-layer bytes
        "sink_kv_bytes_per_layer": sink_kv_per_layer,
        "local_kv_bytes_per_layer": local_kv_per_layer,
        "sparse_kv_bytes_per_layer": sparse_kv_per_layer,
        "sparse_metadata_bytes_per_layer": sparse_meta_per_layer,
        "folded_state_bytes_per_layer": folded_state_per_layer,
        "total_retained_bytes_per_layer": total_per_layer,
        "token_equiv_per_layer": token_equiv_per_layer,
        "target_budget_bytes_per_layer": target_bytes_per_layer,
        # Total-model bytes (contract keys)
        "sink_kv_bytes": sink_kv_per_layer * num_layers,
        "local_kv_bytes": local_kv_per_layer * num_layers,
        "sparse_kv_bytes": sparse_kv_per_layer * num_layers,
        "sparse_metadata_bytes": sparse_meta_per_layer * num_layers,
        "folded_state_bytes": folded_state_per_layer * num_layers,
        "total_retained_bytes": total_per_layer * num_layers,
        "target_budget_bytes": target_bytes_total,
        "budget_satisfied": budget_satisfied,
    }


def assert_budget_compliance(
    budget: dict[str, Any],
    extra_sparse_tokens: int = 0,
) -> None:
    """
    Assert that retained bytes (optionally perturbed by extra_sparse_tokens for negative-control
    verification) strictly fit inside target_budget_bytes.
    """
    target = budget.get("target_budget_bytes_per_layer")
    if target is None:
        return
    per_slot = int(budget.get("bytes_per_sparse_slot", budget["bytes_per_kv_token"])) + int(
        budget.get("meta_bytes_per_sparse_slot", 0)
    )
    extra_bytes = int(extra_sparse_tokens) * per_slot
    if "target_budget_bytes" in budget and budget["target_budget_bytes"] is not None and int(budget.get("num_layers", 1)) > 0:
        n_l = int(budget["num_layers"])
        actual_tot = int(budget["total_retained_bytes"]) + extra_bytes * n_l
        if actual_tot > int(budget["target_budget_bytes"]):
            raise AssertionError(
                f"Byte-budget violation for {budget['method']}: "
                f"{actual_tot} B > target {budget['target_budget_bytes']} B "
                f"(extra_sparse_tokens={extra_sparse_tokens})"
            )
    actual = int(budget["total_retained_bytes_per_layer"]) + extra_bytes
    if actual > int(target):
        raise AssertionError(
            f"Byte-budget violation for {budget['method']}: "
            f"{actual} B/layer > target {target} B/layer "
            f"(+{actual - target} B/layer; extra_sparse_tokens={extra_sparse_tokens})"
        )
