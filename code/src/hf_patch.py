"""HuggingFace Qwen2 & Llama (SmolLM2) attention patch and ContextFoldingRunner."""

from __future__ import annotations

import math
import time
import types
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama import modeling_llama
from transformers.models.qwen2 import modeling_qwen2

from .attention_matching import AttentionMatchingArena, fit_attention_matching_head
from .baselines import (
    AttentionMatchingLayerState,
    BaseLayerKVState,
    CF2Cycle2ElasticLayerState,
    CF2Cycle2UnifiedLayerState,
    CF2Q4UnifiedLayerState,
    CF2ReplayOnlyLayerState,
    CF2SafeInt8LayerState,
    ContextFoldingLayerState,
    H2OQ4LayerState,
    KeyDiffLayerState,
    SnapKVPooledLayerState,
    TurboQuantLayerState,
    V2ContextFoldingLayerState,
    _causal_chunk_mask,
    _compact,
    _obj_bytes,
    collect_strict_storage_objects,
    create_layer_state,
    unique_storage_bytes,
)
from .config import STRICT_PHYSICAL_BYTE_METHODS, FoldPolicyConfig, compute_memory_budget
from .turboquant import TurboQuantTables, make_turboquant_tables
from .math_core import (
    ProxyB2SurprisalSketch,
    compact_spans_batch,
    route_csr_spans,
    route_tape_pages,
    route_v3_spans,
    select_spans_batch,
    select_viterbi_clauses_batch,
)


def _get_apply_rope_fn(model_type: str):
    if model_type == "qwen2":
        return modeling_qwen2.apply_rotary_pos_emb
    if model_type == "llama":
        return modeling_llama.apply_rotary_pos_emb
    # Fallback compatible with standard HF NeoX half-split RoPE
    return modeling_qwen2.apply_rotary_pos_emb


def _get_eager_fallback(model_type: str):
    if model_type == "qwen2":
        return modeling_qwen2.eager_attention_forward
    if model_type == "llama":
        return modeling_llama.eager_attention_forward
    return modeling_qwen2.eager_attention_forward


DEFAULT_AM_SYSTEM_PROMPT = (
    "You are a precise analytical assistant. Read the provided document carefully and "
    "answer the question concisely and verbatim using only facts from the document."
)
DEFAULT_AM_REPEAT_INSTRUCTION = "Repeat the previous context."


def resolve_am_chat_prefix_and_repeat(
    tokenizer: Any,
    use_chat_template: bool | str = "auto",
) -> tuple[list[int], list[int]]:
    """Return `(chat_prefix_ids, repeat_instr_ids)` matching `benchmarks/tasks.py` wrappers.

    - `chat_prefix_ids`: exact token IDs of the rendered system + user-turn prefix
      (37 tokens on Qwen2.5-3B-Instruct, 36 tokens on SmolLM2-1.7B-Instruct).
    - `repeat_instr_ids`: exact token IDs of the fixed repeat instruction + assistant
      generation wrapper (`"Repeat the previous context." + chat_suffix`).
    """
    if tokenizer is None:
        return [], []
    if use_chat_template == "off" or use_chat_template is False:
        return [], list(tokenizer.encode("\n" + DEFAULT_AM_REPEAT_INSTRUCTION + "\n", add_special_tokens=False))
    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    if not has_tpl:
        return [], list(tokenizer.encode("\n" + DEFAULT_AM_REPEAT_INSTRUCTION + "\n", add_special_tokens=False))

    sentinel = "__CFOLD_USER_BODY_SENTINEL__"
    msgs = [
        {"role": "system", "content": DEFAULT_AM_SYSTEM_PROMPT},
        {"role": "user", "content": sentinel},
    ]
    try:
        try:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    except Exception:
        return [], list(tokenizer.encode("\n" + DEFAULT_AM_REPEAT_INSTRUCTION + "\n", add_special_tokens=False))

    idx = rendered.find(sentinel)
    if idx < 0:
        return [], list(tokenizer.encode("\n" + DEFAULT_AM_REPEAT_INSTRUCTION + "\n", add_special_tokens=False))
    chat_prefix = rendered[:idx]
    chat_suffix = rendered[idx + len(sentinel) :]
    prefix_ids = list(tokenizer.encode(chat_prefix, add_special_tokens=False))
    repeat_instr_ids = list(
        tokenizer.encode(DEFAULT_AM_REPEAT_INSTRUCTION + chat_suffix, add_special_tokens=False)
    )
    return prefix_ids, repeat_instr_ids


class ContextFoldingRunner:
    """
    Reversible attention-level runner for Training-Free Context Folding and matched-budget
    baselines on HuggingFace Qwen2ForCausalLM and LlamaForCausalLM (SmolLM2).
    """

    def __init__(self, model, tokenizer, policy_cfg: FoldPolicyConfig) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = policy_cfg

        # Restore any previous ContextFoldingRunner patch on this model cleanly
        if hasattr(self.model, "_cfold_restore") and callable(self.model._cfold_restore):
            self.model._cfold_restore()

        cfg_m = model.config
        self.model_type = getattr(cfg_m, "model_type", "qwen2")
        self.num_phys_layers = int(cfg_m.num_hidden_layers)
        self.num_loops = int(getattr(cfg_m, "num_loops", 1))
        self.num_layers = self.num_phys_layers * self.num_loops
        self._loop_call_count = [0] * self.num_phys_layers
        self.num_q_heads = int(cfg_m.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg_m, "num_key_value_heads", self.num_q_heads))
        self.head_dim = int(getattr(cfg_m, "head_dim", cfg_m.hidden_size // self.num_q_heads))
        self.device = next(model.parameters()).device
        self.model_dtype = next(model.parameters()).dtype
        self.kv_dtype_bytes = 2 if self.model_dtype in (torch.bfloat16, torch.float16) else 4

        self.budget = compute_memory_budget(
            self.cfg,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_dtype_bytes=self.kv_dtype_bytes,
            hidden_size=int(getattr(cfg_m, "hidden_size", 0)) or None,
            num_q_heads=self.num_q_heads,
        )

        self.layer_states: list[BaseLayerKVState] = [
            create_layer_state(
                layer_idx=i,
                num_kv_heads=self.num_kv_heads,
                num_q_heads=self.num_q_heads,
                head_dim=self.head_dim,
                cfg=self.cfg,
                budget=self.budget,
            )
            for i in range(self.num_layers)
        ]

        # Runner-owned shared TurboQuant tables (counted ONCE across all quantized layers, strict ownership!)
        self._turboquant_tables: Optional[TurboQuantTables] = None
        if self.cfg.method in ("turboquant", "turboquant_fifo", "turboquant_l0_bf16", "turboquant_l0_bf16_fifo"):
            has_quant_layers = any(
                isinstance(st, TurboQuantLayerState) and not st.is_l0_bf16 for st in self.layer_states
            )
            if has_quant_layers:
                self._turboquant_tables = make_turboquant_tables(
                    head_dim=self.head_dim,
                    mse_bits=int(self.cfg.turboquant_mse_bits),
                    seed=int(self.cfg.turboquant_seed),
                    device=self.device,
                )
                for st in self.layer_states:
                    if isinstance(st, TurboQuantLayerState) and not st.is_l0_bf16:
                        st.set_shared_tables(self._turboquant_tables, strict_owner=True)

        # Runner-owned transient document tape & single reusable fitting arena for Attention Matching
        # (both strictly None outside document ingest/fitting!)
        self._am_doc_tape: Optional[torch.Tensor] = None
        self._am_arena: Optional[AttentionMatchingArena] = None
        self._am_fit_sec: float = 0.0
        self._am_peak_build_bytes: int = 0
        self._am_peak_serve_bytes: int = 0
        self._am_repeat_total_seq_len: int = 0

        # Runtime flags read by patched attention modules
        self._is_decode_step = False
        self._current_pos_ids: Optional[torch.Tensor] = None
        self._replay_warm_len: Optional[int] = None
        self._replay_valid_mask: Optional[torch.Tensor] = None
        self._replay_priority_map: Optional[dict[int, int]] = None
        self._orig_forwards: list[Any] = []
        self._norm_hook_handle: Optional[Any] = None
        self._capture_norm_hidden = False
        self._last_norm_hidden: Optional[torch.Tensor] = None
        self._prev_last_hidden: Optional[torch.Tensor] = None
        self._patched = False
        self._uses_model_consensus = self.cfg.uses_model_consensus()
        # Cross-Layer Circuit-Coherent Consensus running state (0 retained tensor bytes post-doc!)
        self._prev_last_logit: Optional[torch.Tensor] = None
        self._cons_surp_sq_ema: float = 0.0
        self._cons_attn_sq_ema: float = 0.0
        self._cons_blend_sq_ema: float = 0.0
        self._cons_pages_seen: int = 0

        # Context Folding 2.0 fast-path Proxy B2 surprisal & optional Token-ID ring
        self._proxy_b2: Optional[ProxyB2SurprisalSketch] = None
        if (
            ((self.cfg.is_v2 and self.cfg.v2_surprisal_mode == "proxy_b2") or self.cfg.uses_c2_surp)
            and hasattr(self.model, "lm_head")
            and hasattr(self.model.lm_head, "weight")
            and hasattr(self.model, "model")
            and hasattr(self.model.model, "norm")
        ):
            self._proxy_b2 = ProxyB2SurprisalSketch(
                self.model.lm_head.weight,
                getattr(self.model.lm_head, "bias", None),
            )

        self._tape_ids: Optional[np.ndarray] = None
        self._tape_lo16: Optional[np.ndarray] = None
        self._tape_hi8: Optional[np.ndarray] = None
        self._tape_surp_u8: Optional[np.ndarray] = None
        self._tape_meta: Optional[np.ndarray] = None
        if self.cfg.uses_uint24_tape:
            cap_cf2 = int(self.budget.get("effective_tape_tokens", self.cfg.cf2_tape_tokens))
            self._tape_lo16 = np.zeros((cap_cf2,), dtype=np.uint16)
            self._tape_hi8 = np.zeros((cap_cf2,), dtype=np.uint8)
            if self.cfg.uses_c2_surp:
                self._tape_surp_u8 = np.full((cap_cf2,), 128, dtype=np.uint8)
            self._tape_meta = np.zeros((4,), dtype=np.int32)
        elif self.cfg.uses_tape_replay:
            self._tape_ids = np.zeros((int(self.cfg.v2_tape_ring_tokens),), dtype=np.int32)
            # [start_pos, valid_len, write_ptr, total_ingested]
            self._tape_meta = np.zeros((4,), dtype=np.int32)

        if self.cfg.uses_c2_surp:
            for st in self.layer_states:
                if isinstance(st, CF2Cycle2UnifiedLayerState):
                    st._surp_tape_reader = self._read_surp_u8_for_positions

        self._local_tok_ids: list[int] = []
        self._tok_cut_cache: dict[int, float] = {}
        self._tok_gram_cache: dict[Any, Any] = {}
        self._last_route_info: dict[str, Any] = {}
        self._post_doc_snapshot: Optional[dict[str, Any]] = None
        self._reuse_snapshot_bytes: int = 0
        self._active_reuse_snapshot_bytes: int = 0

        # Grab rotary inv_freq once for Spectral-RoPE mechanisms (and cache host tuple for zero-sync hot path)
        rotary_emb = getattr(self.model.model, "rotary_emb", None)
        if rotary_emb is None and len(self.model.model.layers) > 0:
            rotary_emb = getattr(self.model.model.layers[0].self_attn, "rotary_emb", None)
        self._inv_freq: Optional[torch.Tensor] = (
            rotary_emb.inv_freq.detach() if (rotary_emb is not None and hasattr(rotary_emb, "inv_freq")) else None
        )
        self._inv_freq_host: Optional[tuple[float, ...]] = (
            tuple(float(x) for x in self._inv_freq.detach().to(dtype=torch.float64, device="cpu").tolist())
            if self._inv_freq is not None
            else None
        )
        for st in self.layer_states:
            if isinstance(st, CF2Cycle2UnifiedLayerState):
                st._inv_freq_host = self._inv_freq_host

        self._apply_rope_fn = _get_apply_rope_fn(self.model_type)
        self._eager_fallback = _get_eager_fallback(self.model_type)

        self._patch_model()

    def _patch_model(self) -> None:
        layers = self.model.model.layers
        self._orig_forwards = [layer.self_attn.forward for layer in layers]
        runner = self

        for layer_idx, layer in enumerate(layers):
            attn = layer.self_attn

            def _make_patched_forward(l_idx: int):
                if runner.model_type == "nanbeige":
                    import sys as _sys

                    def _patched_nanbeige_forward(
                        attn_self,
                        hidden_states: torch.Tensor,
                        attention_mask: Optional[torch.Tensor] = None,
                        position_ids: Optional[torch.LongTensor] = None,
                        past_key_value=None,
                        output_attentions: bool = False,
                        use_cache: bool = False,
                        cache_position=None,
                        **kwargs,
                    ):
                        loop_idx = runner._loop_call_count[l_idx] % runner.num_loops
                        runner._loop_call_count[l_idx] += 1
                        eff_l = loop_idx * runner.num_phys_layers + l_idx

                        input_shape = hidden_states.shape[:-1]
                        hidden_shape = (*input_shape, -1, attn_self.head_dim)

                        q_pre = attn_self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                        k_pre = attn_self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                        v_states = attn_self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                        pos_ids = runner._current_pos_ids
                        if pos_ids is None:
                            q_len = q_pre.shape[2]
                            start = runner.layer_states[eff_l].committed_pos
                            pos_ids = torch.arange(start, start + q_len, device=q_pre.device, dtype=torch.long)
                        pos_2d = position_ids if position_ids is not None else pos_ids.unsqueeze(0)
                        cos, sin = attn_self.rotary_emb(v_states, pos_2d)
                        nb_mod = _sys.modules[type(attn_self).__module__]
                        q_rope, k_rope = nb_mod.apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

                        sdpa_fn = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", runner._eager_fallback)
                        scaling = getattr(attn_self, "scaling", 1.0 / math.sqrt(attn_self.head_dim))
                        st = runner.layer_states[eff_l]
                        if runner._replay_warm_len is not None and isinstance(
                            st,
                            (
                                V2ContextFoldingLayerState,
                                CF2SafeInt8LayerState,
                                CF2Q4UnifiedLayerState,
                                CF2Cycle2ElasticLayerState,
                                CF2Cycle2UnifiedLayerState,
                                CF2ReplayOnlyLayerState,
                                H2OQ4LayerState,
                            ),
                        ):
                            if isinstance(st, (CF2Cycle2ElasticLayerState, CF2Cycle2UnifiedLayerState, CF2ReplayOnlyLayerState, H2OQ4LayerState)):
                                attn_output = st.forward_replay_capture(
                                    q_rope=q_rope,
                                    k_rope=k_rope,
                                    v=v_states,
                                    warm_len=runner._replay_warm_len,
                                    scaling=scaling,
                                    sdpa_fn=sdpa_fn,
                                    attn_module=attn_self,
                                    pos_ids=pos_ids,
                                    valid_rec_mask=runner._replay_valid_mask,
                                    priority_map=runner._replay_priority_map,
                                )
                            elif isinstance(st, (CF2SafeInt8LayerState, CF2Q4UnifiedLayerState)):
                                attn_output = st.forward_replay_capture(
                                    q_rope=q_rope,
                                    k_rope=k_rope,
                                    v=v_states,
                                    warm_len=runner._replay_warm_len,
                                    scaling=scaling,
                                    sdpa_fn=sdpa_fn,
                                    attn_module=attn_self,
                                    pos_ids=pos_ids,
                                )
                            else:
                                attn_output = st.forward_replay_capture(
                                    q_rope=q_rope,
                                    k_rope=k_rope,
                                    v=v_states,
                                    warm_len=runner._replay_warm_len,
                                    scaling=scaling,
                                    sdpa_fn=sdpa_fn,
                                    attn_module=attn_self,
                                )
                        else:
                            attn_output = st.forward_attention(
                                q_rope=q_rope,
                                k_rope=k_rope,
                                v=v_states,
                                q_pre=q_pre,
                                k_pre=k_pre,
                                pos_ids=pos_ids,
                                scaling=scaling,
                                sdpa_fn=sdpa_fn,
                                attn_module=attn_self,
                                attention_mask=None,
                                is_decode=runner._is_decode_step,
                                inv_freq=runner._inv_freq,
                            )
                        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                        attn_output = attn_self.o_proj(attn_output)
                        return attn_output, None, past_key_value

                    return _patched_nanbeige_forward

                def _patched_forward(
                    attn_self,
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: Optional[torch.Tensor],
                    past_key_values=None,
                    **kwargs,
                ):
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, attn_self.head_dim)

                    q_pre = attn_self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    k_pre = attn_self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    v_states = attn_self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    cos, sin = position_embeddings
                    q_rope, k_rope = runner._apply_rope_fn(q_pre, k_pre, cos, sin)

                    sdpa_fn = ALL_ATTENTION_FUNCTIONS.get_interface(
                        attn_self.config._attn_implementation, runner._eager_fallback
                    )
                    st = runner.layer_states[l_idx]
                    if runner._replay_warm_len is not None and isinstance(
                        st,
                        (
                            V2ContextFoldingLayerState,
                            CF2SafeInt8LayerState,
                            CF2Q4UnifiedLayerState,
                            CF2Cycle2ElasticLayerState,
                            CF2Cycle2UnifiedLayerState,
                            CF2ReplayOnlyLayerState,
                            H2OQ4LayerState,
                        ),
                    ):
                        if isinstance(st, (CF2Cycle2ElasticLayerState, CF2Cycle2UnifiedLayerState, CF2ReplayOnlyLayerState, H2OQ4LayerState)):
                            attn_output = st.forward_replay_capture(
                                q_rope=q_rope,
                                k_rope=k_rope,
                                v=v_states,
                                warm_len=runner._replay_warm_len,
                                scaling=attn_self.scaling,
                                sdpa_fn=sdpa_fn,
                                attn_module=attn_self,
                                pos_ids=runner._current_pos_ids,
                                valid_rec_mask=runner._replay_valid_mask,
                                priority_map=runner._replay_priority_map,
                            )
                        elif isinstance(st, (CF2SafeInt8LayerState, CF2Q4UnifiedLayerState)):
                            attn_output = st.forward_replay_capture(
                                q_rope=q_rope,
                                k_rope=k_rope,
                                v=v_states,
                                warm_len=runner._replay_warm_len,
                                scaling=attn_self.scaling,
                                sdpa_fn=sdpa_fn,
                                attn_module=attn_self,
                                pos_ids=runner._current_pos_ids,
                            )
                        else:
                            attn_output = st.forward_replay_capture(
                                q_rope=q_rope,
                                k_rope=k_rope,
                                v=v_states,
                                warm_len=runner._replay_warm_len,
                                scaling=attn_self.scaling,
                                sdpa_fn=sdpa_fn,
                                attn_module=attn_self,
                            )
                    else:
                        pos_ids = runner._current_pos_ids
                        if pos_ids is None:
                            q_len = q_rope.shape[2]
                            start = st.committed_pos
                            pos_ids = torch.arange(start, start + q_len, device=q_rope.device, dtype=torch.long)

                        attn_output = st.forward_attention(
                            q_rope=q_rope,
                            k_rope=k_rope,
                            v=v_states,
                            q_pre=q_pre,
                            k_pre=k_pre,
                            pos_ids=pos_ids,
                            scaling=attn_self.scaling,
                            sdpa_fn=sdpa_fn,
                            attn_module=attn_self,
                            attention_mask=attention_mask,
                            is_decode=runner._is_decode_step,
                            inv_freq=runner._inv_freq,
                        )

                    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                    attn_output = attn_self.o_proj(attn_output)
                    return attn_output, None

                return _patched_forward

            attn.forward = types.MethodType(_make_patched_forward(layer_idx), attn)

        if self._proxy_b2 is not None and hasattr(self.model, "model") and hasattr(self.model.model, "norm"):
            def _norm_hook(_mod, _inp, out):
                if runner._capture_norm_hidden:
                    runner._last_norm_hidden = out.detach()

            self._norm_hook_handle = self.model.model.norm.register_forward_hook(_norm_hook)

        self._patched = True
        self.model._cfold_restore = self.restore

    def restore(self) -> None:
        """Restore original unmodified HuggingFace attention forward methods."""
        if not self._patched:
            return
        if self._norm_hook_handle is not None:
            self._norm_hook_handle.remove()
            self._norm_hook_handle = None
        layers = self.model.model.layers
        for layer, orig_fwd in zip(layers, self._orig_forwards):
            layer.self_attn.forward = orig_fwd
        self._patched = False
        if getattr(self.model, "_cfold_restore", None) == self.restore:
            delattr(self.model, "_cfold_restore")

    def close(self) -> None:
        self.reset_cache()
        self.restore()

    def __enter__(self) -> "ContextFoldingRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reset_cache(self) -> None:
        for st in self.layer_states:
            st.reset()
        self._is_decode_step = False
        self._current_pos_ids = None
        self._replay_warm_len = None
        self._replay_valid_mask = None
        self._replay_priority_map = None
        self._capture_norm_hidden = False
        self._last_norm_hidden = None
        self._prev_last_hidden = None
        self._prev_last_logit = None
        self._cons_surp_sq_ema = 0.0
        self._cons_attn_sq_ema = 0.0
        self._cons_blend_sq_ema = 0.0
        self._cons_pages_seen = 0
        self._loop_call_count = [0] * self.num_phys_layers
        self._local_tok_ids.clear()
        self._last_route_info = {}
        self._post_doc_snapshot = None
        self._reuse_snapshot_bytes = 0
        self._active_reuse_snapshot_bytes = 0
        self._am_doc_tape = None
        self._am_arena = None
        self._am_fit_sec = 0.0
        self._am_peak_build_bytes = 0
        self._am_peak_serve_bytes = 0
        self._am_repeat_total_seq_len = 0
        if self._proxy_b2 is not None:
            self._proxy_b2.reset_doc()
        if self._tape_ids is not None:
            self._tape_ids.fill(0)
        if self._tape_lo16 is not None and self._tape_hi8 is not None:
            self._tape_lo16.fill(0)
            self._tape_hi8.fill(0)
        if self._tape_surp_u8 is not None:
            self._tape_surp_u8.fill(128)
        if self._tape_meta is not None:
            self._tape_meta.fill(0)

    @property
    def _has_tape(self) -> bool:
        return self._tape_meta is not None and (self._tape_ids is not None or self._tape_lo16 is not None)

    def _shared_tape_bytes(self) -> int:
        if self._tape_meta is None:
            return 0
        extra_surp = int(self._tape_surp_u8.nbytes) if self._tape_surp_u8 is not None else 0
        if self._tape_lo16 is not None and self._tape_hi8 is not None:
            return int(self._tape_lo16.nbytes) + int(self._tape_hi8.nbytes) + extra_surp + int(self._tape_meta.nbytes)
        if self._tape_ids is not None:
            return int(self._tape_ids.nbytes) + extra_surp + int(self._tape_meta.nbytes)
        return 0

    def _read_surp_u8_for_positions(self, pos_abs: torch.Tensor) -> torch.Tensor:
        """Read saturated Proxy-B2 surprisal phi = tanh(I/2.5) in [0, 1] from 1 B/tok uint8 tape."""
        if self._tape_surp_u8 is None:
            return torch.full(pos_abs.shape, 0.5, device=pos_abs.device, dtype=torch.float32)
        cap = int(self._tape_surp_u8.shape[0])
        idx_np = np.mod(pos_abs.detach().to("cpu").numpy().astype(np.int64, copy=False), cap)
        vals = self._tape_surp_u8[idx_np].astype(np.float32) * (1.0 / 255.0)
        return torch.from_numpy(vals).to(device=pos_abs.device, dtype=torch.float32)

    def _after_c2_surp_chunk_forward(self, chunk_ids: torch.Tensor, start_pos: int) -> None:
        """Compute saturated Proxy-B2 surprisal tanh(I/2.5) -> uint8 tape, then flush deferred C2-C evictions."""
        q_len = int(chunk_ids.shape[1])
        if self._proxy_b2 is not None and self._last_norm_hidden is not None and self._tape_surp_u8 is not None:
            h_cur = self._last_norm_hidden[0]  # [q_len, D]
            surp = torch.zeros((q_len,), device=chunk_ids.device, dtype=torch.float32)
            if self._prev_last_hidden is not None:
                h_prev_all = torch.cat([self._prev_last_hidden, h_cur[:-1, :]], dim=0)
                surp = self._proxy_b2.compute_surprisal(h_prev_all, chunk_ids[0], causal_block=128)
            elif q_len > 1:
                surp[1:] = self._proxy_b2.compute_surprisal(h_cur[:-1, :], chunk_ids[0, 1:], causal_block=128)
            self._prev_last_hidden = h_cur[-1:, :].detach().contiguous().clone()
            self._last_norm_hidden = None

            phi_u8 = torch.round(torch.tanh(surp / 2.5) * 255.0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
            cap = int(self._tape_surp_u8.shape[0])
            pos_idx = np.mod(np.arange(start_pos, start_pos + q_len, dtype=np.int64), cap)
            self._tape_surp_u8[pos_idx] = phi_u8
        for st in self.layer_states:
            if isinstance(st, CF2Cycle2UnifiedLayerState):
                st.flush_deferred_evict()

    def _append_tape_ids(self, chunk_ids_1d_cpu: list[int]) -> None:
        """Append incoming document token IDs to the strictly bounded O(1) model-wide ring."""
        if not self._has_tape or self._tape_meta is None or not chunk_ids_1d_cpu:
            return
        n = len(chunk_ids_1d_cpu)
        arr = np.asarray(chunk_ids_1d_cpu, dtype=np.int32)
        wptr = int(self._tape_meta[2])
        vlen = int(self._tape_meta[1])
        tot = int(self._tape_meta[3])

        if self._tape_lo16 is not None and self._tape_hi8 is not None:
            cap = int(self._tape_lo16.shape[0])
            lo_arr = (arr & 0xFFFF).astype(np.uint16)
            hi_arr = ((arr >> 16) & 0xFF).astype(np.uint8)
            if n >= cap:
                self._tape_lo16[:] = lo_arr[-cap:]
                self._tape_hi8[:] = hi_arr[-cap:]
                wptr = 0
                vlen = cap
            else:
                rem = cap - wptr
                if n <= rem:
                    self._tape_lo16[wptr : wptr + n] = lo_arr
                    self._tape_hi8[wptr : wptr + n] = hi_arr
                    wptr = (wptr + n) % cap
                else:
                    self._tape_lo16[wptr:] = lo_arr[:rem]
                    self._tape_hi8[wptr:] = hi_arr[:rem]
                    self._tape_lo16[: n - rem] = lo_arr[rem:]
                    self._tape_hi8[: n - rem] = hi_arr[rem:]
                    wptr = n - rem
                vlen = min(cap, vlen + n)
        else:
            assert self._tape_ids is not None
            cap = int(self._tape_ids.shape[0])
            if n >= cap:
                self._tape_ids[:] = arr[-cap:]
                wptr = 0
                vlen = cap
            else:
                rem = cap - wptr
                if n <= rem:
                    self._tape_ids[wptr : wptr + n] = arr
                    wptr = (wptr + n) % cap
                else:
                    self._tape_ids[wptr:] = arr[:rem]
                    self._tape_ids[: n - rem] = arr[rem:]
                    wptr = n - rem
                vlen = min(cap, vlen + n)

        tot += n
        self._tape_meta[0] = tot - vlen  # start_pos
        self._tape_meta[1] = vlen        # valid_len
        self._tape_meta[2] = wptr        # write_ptr
        self._tape_meta[3] = tot         # total_ingested

    def _read_chronological_tape(self) -> tuple[np.ndarray, int]:
        if not self._has_tape or self._tape_meta is None:
            return np.empty((0,), dtype=np.int32), 0
        s_pos = int(self._tape_meta[0])
        vlen = int(self._tape_meta[1])
        wptr = int(self._tape_meta[2])
        if vlen <= 0:
            return np.empty((0,), dtype=np.int32), 0
        if self._tape_lo16 is not None and self._tape_hi8 is not None:
            cap = int(self._tape_lo16.shape[0])
            if vlen < cap:
                lo = self._tape_lo16[:vlen].astype(np.int32)
                hi = self._tape_hi8[:vlen].astype(np.int32)
            else:
                lo = np.concatenate([self._tape_lo16[wptr:], self._tape_lo16[:wptr]]).astype(np.int32)
                hi = np.concatenate([self._tape_hi8[wptr:], self._tape_hi8[:wptr]]).astype(np.int32)
            return (lo | (hi << 16)), s_pos
        assert self._tape_ids is not None
        cap = int(self._tape_ids.shape[0])
        if vlen < cap:
            return self._tape_ids[:vlen].copy(), s_pos
        return np.concatenate([self._tape_ids[wptr:], self._tape_ids[:wptr]]).astype(np.int32, copy=False), s_pos

    def _token_cut_penalty(self, tid: int) -> float:
        cached = self._tok_cut_cache.get(tid)
        if cached is not None:
            return cached
        if self.tokenizer is None:
            val = 0.0
        else:
            s = self.tokenizer.decode([int(tid)])
            if s and (not s[0].isspace()) and (s[0].isalnum() or s[0] in "-_#"):
                val = 4.5
            else:
                val = 0.0
        self._tok_cut_cache[tid] = val
        return val

    def _after_v2_chunk_forward(
        self,
        chunk_ids: torch.Tensor,
        chunk_logits: Optional[torch.Tensor],
    ) -> None:
        """
        Context Folding 2.0 consensus folding step:
          - Uses Proxy B2 fast surprisal (zero [chunk, 152K] lm_head GEMM!) or exact cross-entropy.
          - Runs C++17 2-state Lagrangian Viterbi Hysterbi Clause DP with lexical cut_penalty.
          - Dispatches single-pass Joint Priority Admission + Disjoint Private HH + Batched Fold.
        """
        v2_states = [st for st in self.layer_states if isinstance(st, V2ContextFoldingLayerState)]
        if not v2_states:
            return

        q_len = int(chunk_ids.shape[1])
        device = chunk_ids.device
        surp = torch.zeros((q_len,), device=device, dtype=torch.float32)

        if self._proxy_b2 is not None and self._last_norm_hidden is not None:
            h_cur = self._last_norm_hidden[0]  # [q_len, D]
            if self._prev_last_hidden is not None:
                h_prev_all = torch.cat([self._prev_last_hidden, h_cur[:-1, :]], dim=0)
                tgt_all = chunk_ids[0]
                surp = self._proxy_b2.compute_surprisal(h_prev_all, tgt_all)
            elif q_len > 1:
                surp[1:] = self._proxy_b2.compute_surprisal(h_cur[:-1, :], chunk_ids[0, 1:])
            self._prev_last_hidden = h_cur[-1:, :].detach().contiguous().clone()
            self._last_norm_hidden = None
        elif chunk_logits is not None:
            if self._prev_last_logit is not None:
                surp[0] = F.cross_entropy(
                    self._prev_last_logit.unsqueeze(0).to(torch.float32), chunk_ids[0, :1]
                )
            if q_len > 1:
                surp[1:] = F.cross_entropy(
                    chunk_logits[0, :-1, :].to(torch.float32), chunk_ids[0, 1:], reduction="none"
                )
            self._prev_last_logit = chunk_logits[0, -1, :].detach().contiguous().clone()

        st0 = v2_states[0]
        if st0._last_loc_add > 0:
            loc_ids_cpu = chunk_ids[0, -st0._last_loc_add :].detach().to("cpu").tolist()
            self._local_tok_ids.extend(int(t) for t in loc_ids_cpu)

        for st in v2_states:
            st.append_local_surprisal(surp)

        B = st0.eff_page_size
        if B <= 0 or st0.local_k is None:
            return

        l_min = min(2, max(0, len(v2_states) - 1))
        k_viterbi = min(B, max(8, (B * 3) // 4))

        while st0.local_k is not None and st0.local_k.shape[2] > st0.eff_window and st0.local_k.shape[2] >= B:
            assert st0.local_surprisal is not None
            surp_page = st0.local_surprisal[0, :B].clamp(min=0.0)

            # Pool top-25% head local H2O receptivity across mid/upper layers as gentle tie-breaker
            sal_curves = []
            for st in v2_states[l_min:]:
                sl = st.extract_page_local_salience(B)
                if sl is not None:
                    rms_l = torch.sqrt((sl * sl).mean(dim=-1, keepdim=True) + 1e-12)
                    sal_curves.append(sl / rms_l.clamp(min=1e-6))
            if sal_curves:
                s_all = torch.cat(sal_curves, dim=0)
                k_top = max(1, s_all.shape[0] // 4)
                top_attn = torch.topk(s_all, k=k_top, dim=0).values.mean(dim=0)
            else:
                top_attn = torch.ones((B,), device=device, dtype=torch.float32)

            surp_ms = float((surp_page * surp_page).mean().item())
            attn_ms = float((top_attn * top_attn).mean().item())
            if self._cons_pages_seen == 0:
                surp_rms = math.sqrt(max(surp_ms, 1e-12))
                attn_rms = math.sqrt(max(attn_ms, 1e-12))
                self._cons_surp_sq_ema = max(surp_ms, 1e-12)
                self._cons_attn_sq_ema = max(attn_ms, 1e-12)
            else:
                surp_rms = math.sqrt(max(self._cons_surp_sq_ema, 1e-12))
                attn_rms = math.sqrt(max(self._cons_attn_sq_ema, 1e-12))
                self._cons_surp_sq_ema = 0.98 * self._cons_surp_sq_ema + 0.02 * surp_ms
                self._cons_attn_sq_ema = 0.98 * self._cons_attn_sq_ema + 0.02 * attn_ms

            norm_surp = surp_page / max(surp_rms, 1e-6)
            norm_attn = top_attn / max(attn_rms, 1e-6)
            s_v2 = (0.85 * norm_surp + 0.15 * norm_attn).detach().to("cpu").numpy()

            if len(self._local_tok_ids) >= B:
                page_tids = self._local_tok_ids[:B]
                cut_pen = np.array([self._token_cut_penalty(t) for t in page_tids], dtype=np.float32)
                del self._local_tok_ids[:B]
            else:
                cut_pen = np.zeros((B,), dtype=np.float32)
                self._local_tok_ids.clear()

            _, r_starts, r_lens, r_prios, n_runs = select_viterbi_clauses_batch(
                s_v2[None, :],
                k_budget=k_viterbi,
                cut_penalty=cut_pen,
                beta_open=float(self.cfg.v2_viterbi_beta_open),
                max_clause_len=int(self.cfg.v2_max_clause_len),
            )
            nr = int(n_runs[0])
            rs_1 = r_starts[0, :nr]
            rl_1 = r_lens[0, :nr]
            rp_1 = r_prios[0, :nr]

            for st in v2_states:
                st.apply_v2_consensus_fold_page(B, rs_1, rl_1, rp_1)

            self._cons_pages_seen += 1

    @torch.inference_mode()
    def _run_query_time_tape_replay(self, query_ids: torch.Tensor) -> None:
        """
        Read-time native page/span replay (`cf2_safe_int8`, `v2_tape_replay`, `v2_full`):
          - Uses Fable's `route_v3` Exclusivity Gate (zero anti-majority bias!).
          - `cf2_safe_int8`: pages exact line spans up to `page_reserve` (107 BF16 tokens),
            shrinking the idle window extension and deduplicating INT8 H2O atoms.
          - `v2_tape_replay` / `v2_full`: detaches 1-2 selected 128-token pages and replays
            with 64-token causal left warm-up!
        """
        if not self.cfg.uses_tape_replay or query_ids.numel() == 0:
            return

        tape_slice, tape_start_pos = self._read_chronological_tape()
        if tape_slice.size == 0:
            return
        q_np = query_ids[0].detach().to("cpu").numpy()

        # Path C2: Cycle 2 Complete-Support Router (CSR) + 1:1 Swap + Warmup=64 + Atoms-Win + Batched Forward
        if self.cfg.is_cf2_cycle2 or self.cfg.method == "h2o_q4_replay":
            c2_states = [
                st
                for st in self.layer_states
                if isinstance(st, (CF2Cycle2ElasticLayerState, CF2Cycle2UnifiedLayerState, CF2ReplayOnlyLayerState, H2OQ4LayerState))
            ]
            if not c2_states:
                return
            st0_c2 = c2_states[0]
            local_start_abs = st0_c2.committed_pos - st0_c2.active_local_len
            r_max = int(self.budget.get("cf2_replay_max_tokens", 0))
            if local_start_abs <= st0_c2.n_sink or r_max <= 0:
                self._last_route_info = {
                    "mode": "none",
                    "admitted_grams": [],
                    "n_replayed": 0,
                    "n_widened": 0,
                    "paged_tokens": 0,
                    "selected_spans": [],
                }
                return

            excl_before = max(0, st0_c2.n_sink - tape_start_pos)
            excl_from = max(excl_before, local_start_abs - tape_start_pos)
            spans, route_info = route_csr_spans(
                tape_slice,
                q_np,
                budget_tokens=r_max,
                exclude_from=excl_from,
                exclude_before=excl_before,
                tokenizer=self.tokenizer,
                lut_cache=self._tok_gram_cache,
            )

            prio_spans = route_info.get("priority_spans", spans) if spans else []
            cand_positions: list[int] = []
            seen_pos: set[int] = set()
            for a0, b0 in prio_spans:
                abs_a = max(st0_c2.n_sink, tape_start_pos + int(a0))
                abs_b = min(local_start_abs, tape_start_pos + int(b0))
                if abs_b <= abs_a:
                    continue
                for p in range(abs_a, abs_b):
                    if p not in seen_pos and len(cand_positions) < r_max:
                        seen_pos.add(p)
                        cand_positions.append(p)

            if not cand_positions:
                route_info["selected_spans"] = []
                route_info["paged_tokens"] = 0
                route_info["n_replayed"] = 0
                self._last_route_info = route_info
                return

            # Atoms-Win check across all layers preserving router priority order!
            any_needs_fwd = False
            common_cand = list(cand_positions)
            for st_c2 in c2_states:
                c_ok, need_f = st_c2.check_replay_needed(common_cand)
                common_cand = c_ok
                if need_f:
                    any_needs_fwd = True

            # Carry router priority rank separately from chronological capture order!
            priority_rank_map: dict[int, int] = {int(p): rank for rank, p in enumerate(common_cand)}
            abs_spans: list[tuple[int, int]] = []
            for p in sorted(common_cand):
                if abs_spans and p == abs_spans[-1][1]:
                    abs_spans[-1] = (abs_spans[-1][0], p + 1)
                else:
                    abs_spans.append((p, p + 1))

            route_info["selected_spans"] = abs_spans
            route_info["paged_tokens"] = len(common_cand)
            route_info["n_replayed"] = len(common_cand)
            route_info["atoms_win_skipped_forward"] = not any_needs_fwd
            self._last_route_info = route_info

            if not abs_spans or not any_needs_fwd:
                return

            saved_loops = list(self._loop_call_count)
            saved_decode = self._is_decode_step
            saved_cap = self._capture_norm_hidden
            self._is_decode_step = False
            self._capture_norm_hidden = False
            self._replay_priority_map = priority_rank_map
            try:
                # Cycle 2 causal left warm-up = 64 (0 extra retained KV bytes!)
                warmup = max(0, int(self.cfg.v2_replay_warmup))
                if len(abs_spans) == 1:
                    sa, sb = abs_spans[0]
                    w_start = max(st0_c2.n_sink, tape_start_pos, sa - warmup)
                    warm_len = sa - w_start
                    seg_np = tape_slice[w_start - tape_start_pos : sb - tape_start_pos]
                    seg_ids = torch.from_numpy(seg_np.astype(np.int64, copy=False)).unsqueeze(0).to(self.device)
                    pos_1d = torch.arange(w_start, sb, device=self.device, dtype=torch.long)

                    self._loop_call_count = [0] * self.num_phys_layers
                    self._current_pos_ids = pos_1d
                    self._replay_warm_len = int(warm_len)
                    self._replay_valid_mask = None
                    _ = self._call_model(
                        input_ids=seg_ids,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                else:
                    # Single batched right-padded forward pass across all >= 2 selected spans!
                    B_sp = len(abs_spans)
                    seg_list: list[np.ndarray] = []
                    w_starts: list[int] = []
                    warm_lens: list[int] = []
                    seg_lens: list[int] = []
                    for sa, sb in abs_spans:
                        w_start = max(st0_c2.n_sink, tape_start_pos, sa - warmup)
                        w_starts.append(w_start)
                        warm_lens.append(sa - w_start)
                        seg_np = tape_slice[w_start - tape_start_pos : sb - tape_start_pos]
                        seg_list.append(seg_np)
                        seg_lens.append(int(seg_np.shape[0]))
                    max_seg = max(seg_lens)
                    batch_ids = torch.zeros((B_sp, max_seg), device=self.device, dtype=torch.long)
                    batch_pos = torch.zeros((B_sp, max_seg), device=self.device, dtype=torch.long)
                    valid_mask = torch.zeros((B_sp, max_seg), device=self.device, dtype=torch.bool)
                    for b_i in range(B_sp):
                        sl = seg_lens[b_i]
                        ws = w_starts[b_i]
                        wl = warm_lens[b_i]
                        batch_ids[b_i, :sl] = torch.from_numpy(seg_list[b_i].astype(np.int64, copy=False)).to(self.device)
                        batch_pos[b_i, :] = torch.arange(ws, ws + max_seg, device=self.device, dtype=torch.long)
                        valid_mask[b_i, wl:sl] = True

                    self._loop_call_count = [0] * self.num_phys_layers
                    self._current_pos_ids = batch_pos
                    self._replay_warm_len = 0
                    self._replay_valid_mask = valid_mask
                    _ = self._call_model(
                        input_ids=batch_ids,
                        position_ids=batch_pos,
                        use_cache=False,
                        logits_to_keep=1,
                    )
            finally:
                self._replay_warm_len = None
                self._replay_valid_mask = None
                self._replay_priority_map = None
                self._current_pos_ids = None
                self._loop_call_count = saved_loops
                self._is_decode_step = saved_decode
                self._capture_norm_hidden = saved_cap
            return

        # Path A0: Cycle 1 Unaligned Exact `route_v3` Span Replay + Replay-Time Ward Mass Subtraction
        # (`cf2_q4_unified`, `cf2_q4_ward_heavy`, `cf2_int8_pure_ward`)
        if self.cfg.is_cf2_unified or self.cfg.is_cf2_pure_ward:
            u_states = [st for st in self.layer_states if isinstance(st, (CF2Q4UnifiedLayerState, CF2SafeInt8LayerState))]
            if not u_states:
                return
            st0_u = u_states[0]
            local_start_abs = st0_u.committed_pos - st0_u.active_local_len
            if local_start_abs <= st0_u.n_sink or st0_u.page_reserve <= 0:
                return
            excl_before = max(0, st0_u.n_sink - tape_start_pos)
            excl_from = max(excl_before, local_start_abs - tape_start_pos)
            ctab = self._tok_gram_cache.setdefault("_canon", {})
            ncache = self._tok_gram_cache.setdefault("_nl", {})
            spans, route_info = route_v3_spans(
                tape_slice,
                q_np,
                budget_tokens=st0_u.page_reserve,
                exclude_from=excl_from,
                exclude_before=excl_before,
                max_span=min(96, st0_u.page_reserve),
                tokenizer=self.tokenizer,
                canon_table=ctab,
                nl_cache=ncache,
            )
            # Exact diffuse_hold_bulk guard: hold pure Ward bulk on diffuse aggregate/majority queries!
            if (
                str(route_info.get("mode", "")) in ("strat", "all")
                and int(route_info.get("n_sharp", 0)) == 0
                and int(route_info.get("n_cands", 0)) >= 12
            ):
                spans = []
                route_info["mode"] = "diffuse_hold_bulk"
                route_info["paged_tokens"] = 0

            prio_spans = route_info.get("priority_spans", spans) if spans else []
            cand_positions: list[int] = []
            seen_pos: set[int] = set()
            for a0, b0 in prio_spans:
                abs_a = max(st0_u.n_sink, tape_start_pos + int(a0))
                abs_b = min(local_start_abs, tape_start_pos + int(b0))
                if abs_b <= abs_a:
                    continue
                span_ps = [p for p in range(abs_a, abs_b) if p not in seen_pos]
                if not span_ps:
                    continue
                rem_b = st0_u.page_reserve - len(cand_positions)
                if rem_b <= 0:
                    break
                take = span_ps[:rem_b]
                cand_positions.extend(take)
                seen_pos.update(take)
            cand_positions.sort()

            accepted_sets: list[set[int]] = []
            for st_u in u_states:
                accepted_sets.append(set(st_u.prepare_unaligned_replay_arena(cand_positions)))
            common_accepted = sorted(set.intersection(*accepted_sets)) if accepted_sets else []
            if any(len(s) != len(common_accepted) for s in accepted_sets):
                for st_u in u_states:
                    st_u.prepare_unaligned_replay_arena(common_accepted)

            abs_spans: list[tuple[int, int]] = []
            for p in common_accepted:
                if abs_spans and p == abs_spans[-1][1]:
                    abs_spans[-1] = (abs_spans[-1][0], p + 1)
                else:
                    abs_spans.append((p, p + 1))

            route_info["selected_spans"] = abs_spans
            route_info["paged_tokens"] = len(common_accepted)
            self._last_route_info = route_info

            if not abs_spans:
                return

            saved_loops = list(self._loop_call_count)
            saved_decode = self._is_decode_step
            saved_cap = self._capture_norm_hidden
            self._is_decode_step = False
            self._capture_norm_hidden = False
            try:
                warmup = min(32, int(self.cfg.v2_replay_warmup))
                for sa, sb in abs_spans:
                    w_start = max(st0_u.n_sink, tape_start_pos, sa - warmup)
                    warm_len = sa - w_start
                    i0 = w_start - tape_start_pos
                    i1 = sb - tape_start_pos
                    seg_np = tape_slice[i0:i1]
                    seg_ids = torch.from_numpy(seg_np.astype(np.int64, copy=False)).unsqueeze(0).to(self.device)
                    pos_1d = torch.arange(w_start, sb, device=self.device, dtype=torch.long)

                    self._loop_call_count = [0] * self.num_phys_layers
                    self._current_pos_ids = pos_1d
                    self._replay_warm_len = int(warm_len)
                    _ = self._call_model(
                        input_ids=seg_ids,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=1,
                    )
            finally:
                self._replay_warm_len = None
                self._current_pos_ids = None
                self._loop_call_count = saved_loops
                self._is_decode_step = saved_decode
                self._capture_norm_hidden = saved_cap
            return

        # Path A: Fable CF2-Safe INT8 Span/Block-Level Demand Paging (0 double-counting, 0 local-window overlap!)
        if self.cfg.is_cf2_safe:
            cf2_states = [st for st in self.layer_states if isinstance(st, CF2SafeInt8LayerState)]
            if not cf2_states:
                return
            st0_c = cf2_states[0]
            local_start_abs = st0_c.committed_pos - st0_c.active_local_len
            if local_start_abs <= st0_c.n_sink or st0_c.page_reserve <= 0:
                return
            # Exclude sinks [0..n_sink) AND ALL currently retained local-window tokens [local_start_abs .. doc_end)
            excl_before = max(0, st0_c.n_sink - tape_start_pos)
            excl_from = max(excl_before, local_start_abs - tape_start_pos)
            ctab = self._tok_gram_cache.setdefault("_canon", {})
            ncache = self._tok_gram_cache.setdefault("_nl", {})
            spans, route_info = route_v3_spans(
                tape_slice,
                q_np,
                budget_tokens=st0_c.page_reserve,
                exclude_from=excl_from,
                exclude_before=excl_before,
                max_span=min(96, st0_c.page_reserve),
                tokenizer=self.tokenizer,
                canon_table=ctab,
                nl_cache=ncache,
            )
            # When sharp == 0 and exchangeable class is huge (e.g. 48-record overflow majority / fwe_agg),
            # keep full idle window + INT8 protos instead of replacing them with a tiny biased sample!
            if (
                str(route_info.get("mode", "")) in ("strat", "all")
                and int(route_info.get("n_sharp", 0)) == 0
                and int(route_info.get("n_cands", 0)) >= 12
            ):
                spans = []
                route_info["mode"] = "diffuse_hold_bulk"
                route_info["paged_tokens"] = 0

            # Map priority-ordered spans into provenance-removable positions (exact atoms or resident detachable blocks)
            prio_spans = route_info.get("priority_spans", spans) if spans else []
            cand_positions: list[int] = []
            seen_pos: set[int] = set()
            seen_blocks: set[int] = set()
            for a0, b0 in prio_spans:
                abs_a = tape_start_pos + int(a0)
                abs_b = min(local_start_abs, tape_start_pos + int(b0))
                if abs_b <= abs_a:
                    continue
                span_ps = [p for p in range(abs_a, abs_b) if p >= st0_c.n_sink and p not in seen_pos]
                if not span_ps:
                    continue
                if all(all(st_c.is_exact_atom_in_all_heads(p) for st_c in cf2_states) for p in span_ps):
                    if len(cand_positions) + len(span_ps) <= st0_c.page_reserve:
                        cand_positions.extend(span_ps)
                        seen_pos.update(span_ps)
                elif st0_c.m_block > 0 and st0_c.replay_block_size > 0:
                    b_first = (abs_a - st0_c.n_sink) // st0_c.replay_block_size
                    b_last = (abs_b - 1 - st0_c.n_sink) // st0_c.replay_block_size
                    for bid in range(b_first, b_last + 1):
                        if bid in seen_blocks:
                            continue
                        brng = st0_c.resident_block_range(bid)
                        if brng is None:
                            continue
                        bs, be = brng[0], min(local_start_abs, brng[1])
                        if be <= bs:
                            continue
                        blk_ps = [p for p in range(bs, be) if p not in seen_pos]
                        if len(cand_positions) + len(blk_ps) <= st0_c.page_reserve:
                            cand_positions.extend(blk_ps)
                            seen_pos.update(blk_ps)
                            seen_blocks.add(bid)

            accepted_sets: list[set[int]] = []
            for st_c in cf2_states:
                accepted_sets.append(set(st_c.prepare_cf2_replay_arena(cand_positions)))
            common_accepted = sorted(set.intersection(*accepted_sets)) if accepted_sets else []
            if any(len(s) != len(common_accepted) for s in accepted_sets):
                for st_c in cf2_states:
                    st_c.prepare_cf2_replay_arena(common_accepted)

            abs_spans: list[tuple[int, int]] = []
            for p in common_accepted:
                if abs_spans and p == abs_spans[-1][1]:
                    abs_spans[-1] = (abs_spans[-1][0], p + 1)
                else:
                    abs_spans.append((p, p + 1))

            route_info["selected_spans"] = abs_spans
            route_info["paged_tokens"] = len(common_accepted)
            self._last_route_info = route_info

            if not abs_spans:
                return

            saved_loops = list(self._loop_call_count)
            saved_decode = self._is_decode_step
            saved_cap = self._capture_norm_hidden
            self._is_decode_step = False
            self._capture_norm_hidden = False
            try:
                warmup = min(32, int(self.cfg.v2_replay_warmup))
                for sa, sb in abs_spans:
                    w_start = max(st0_c.n_sink, tape_start_pos, sa - warmup)
                    warm_len = sa - w_start
                    i0 = w_start - tape_start_pos
                    i1 = sb - tape_start_pos
                    seg_np = tape_slice[i0:i1]
                    seg_ids = torch.from_numpy(seg_np.astype(np.int64, copy=False)).unsqueeze(0).to(self.device)
                    pos_1d = torch.arange(w_start, sb, device=self.device, dtype=torch.long)

                    self._loop_call_count = [0] * self.num_phys_layers
                    self._current_pos_ids = pos_1d
                    self._replay_warm_len = int(warm_len)
                    _ = self._call_model(
                        input_ids=seg_ids,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=1,
                    )
            finally:
                self._replay_warm_len = None
                self._current_pos_ids = None
                self._loop_call_count = saved_loops
                self._is_decode_step = saved_decode
                self._capture_norm_hidden = saved_cap
            return

        # Path B: Detachable 128-token Page Replay (`v2_tape_replay`, `v2_full`)
        v2_states = [st for st in self.layer_states if isinstance(st, V2ContextFoldingLayerState)]
        if not v2_states:
            return
        st0 = v2_states[0]
        if st0.fold_watermark <= st0.n_sink:
            return

        min_afford = min(st.max_affordable_replay_pages() for st in v2_states)
        max_k = min(int(self.cfg.v2_replay_max_pages), min_afford)
        if max_k <= 0:
            return

        selected_pages, route_info = route_tape_pages(
            tape_slice,
            tape_start_pos,
            q_np,
            n_sink=st0.n_sink,
            fold_watermark=st0.fold_watermark,
            replay_page_size=st0.replay_page_size,
            max_pages=max_k,
            tokenizer=self.tokenizer,
            tok_cache=self._tok_gram_cache,
        )
        self._last_route_info = route_info
        for st in v2_states:
            st.prepare_replay_arena(selected_pages)

        if not selected_pages:
            return

        saved_loops = list(self._loop_call_count)
        saved_decode = self._is_decode_step
        saved_cap = self._capture_norm_hidden
        self._is_decode_step = False
        self._capture_norm_hidden = False

        try:
            B_rep = st0.replay_page_size
            warmup = int(self.cfg.v2_replay_warmup)
            for p in selected_pages:
                s_p = st0.n_sink + int(p) * B_rep
                e_p = s_p + B_rep
                w_start = max(st0.n_sink, tape_start_pos, s_p - warmup)
                warm_len = s_p - w_start
                i0 = w_start - tape_start_pos
                i1 = e_p - tape_start_pos
                seg_np = tape_slice[i0:i1]
                seg_ids = torch.from_numpy(seg_np.astype(np.int64, copy=False)).unsqueeze(0).to(self.device)
                pos_1d = torch.arange(w_start, e_p, device=self.device, dtype=torch.long)

                self._loop_call_count = [0] * self.num_phys_layers
                self._current_pos_ids = pos_1d
                self._replay_warm_len = int(warm_len)
                _ = self._call_model(
                    input_ids=seg_ids,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=1,
                )
        finally:
            self._replay_warm_len = None
            self._current_pos_ids = None
            self._loop_call_count = saved_loops
            self._is_decode_step = saved_decode
            self._capture_norm_hidden = saved_cap

    def _after_chunk_forward(self, chunk_ids: torch.Tensor, chunk_logits: torch.Tensor) -> None:
        """
        Cross-Layer Circuit-Coherent Consensus folding step executed immediately after each
        chunk/decode forward pass when head_selection_mode == 'model_consensus'.
        1. Computes exact causal next-token Shannon Self-Information I(x_t) = -log p(x_t | x_<t)
           from chunk_logits (100% causal, zero query leakage, zero external model).
        2. Pools Top-25%-Head non-adjacent local attention salience across mid/upper layers.
        3. Runs ONE model-wide 1D K-Disjoint-Intervals DP (S=16) + Atomic Compaction so ALL L
           layers retain coherent atomic span positions sp_pos (full_L = L/L), while EVERY
           (layer, KV-head) folds non-sparse tokens into its own Ward-Boltzmann prototype bank!
        """
        if not self._uses_model_consensus:
            return

        q_len = int(chunk_ids.shape[1])
        device = chunk_ids.device

        # 1. Exact causal next-token Shannon self-information I(x_t) = -log p(x_t | x_<t)
        surp = torch.zeros((q_len,), device=device, dtype=torch.float32)
        if self._prev_last_logit is not None:
            surp[0] = F.cross_entropy(
                self._prev_last_logit.unsqueeze(0).to(torch.float32), chunk_ids[0, :1]
            )
        if q_len > 1:
            surp[1:] = F.cross_entropy(
                chunk_logits[0, :-1, :].to(torch.float32), chunk_ids[0, 1:], reduction="none"
            )
        self._prev_last_logit = chunk_logits[0, -1, :].detach().contiguous().clone()

        cf_states: list[ContextFoldingLayerState] = [
            st for st in self.layer_states if isinstance(st, ContextFoldingLayerState)
        ]
        if not cf_states:
            return

        for st in cf_states:
            st.append_local_surprisal(surp)

        st0 = cf_states[0]
        B = st0.eff_page_size
        if B <= 0 or st0.local_k is None:
            return

        l_min = min(2, max(0, len(cf_states) - 1))
        scorer = self.cfg.resolved_surprise_scorer()
        selector = "fixed_grid" if self.cfg.method in ("fixed_grid_ablation", "quest_fixed_block") else self.cfg.span_selector

        while st0.local_k is not None and st0.local_k.shape[2] > st0.eff_window and st0.local_k.shape[2] >= B:
            next_start = st0.n_sink if st0.fold_watermark == 0 else st0.fold_watermark

            # A. Model-wide compaction if sparse pool would overflow eff_sparse_cap
            if (
                st0.eff_sparse_cap > 0
                and st0.keep_per_page > 0
                and (st0.active_sp_len + st0.keep_per_page > st0.eff_sparse_cap)
            ):
                assert st0.sp_score is not None and st0.sp_pos is not None and st0.sp_hit is not None
                S = st0.eff_span_len
                max_groups = st0.eff_sparse_cap // S
                k_groups = st0.keep_per_page // S
                keep_groups = max(0, max_groups - k_groups)
                compact_keep = keep_groups * S

                keep_mask_1, kept_idx_1 = compact_spans_batch(
                    st0.sp_score,
                    st0.sp_pos,
                    compact_keep=compact_keep,
                    F_ref=next_start,
                    span_len=S,
                    sp_hit=st0.sp_hit,
                    atomic_compaction=self.cfg.atomic_compaction,
                    age_slope=self.cfg.age_slope,
                    sal_lambda=self.cfg.sal_lambda,
                )
                for st in cf_states:
                    st.apply_consensus_compaction(keep_mask_1, kept_idx_1, compact_keep, next_start, self._inv_freq)

            # B. Cross-page boundary stitch signal (shared across all layers)
            prev_edge_active = np.zeros((1,), dtype=np.uint8)
            prev_edge_score = np.zeros((1,), dtype=np.float32)
            if st0.sp_pos is not None and st0.sp_score is not None and st0.sp_pos.shape[1] > 0:
                if int(st0.sp_pos[0, -1]) == (next_start - 1):
                    prev_edge_active[0] = 1
                    prev_edge_score[0] = float(st0.sp_score[0, -1])

            if scorer == "causal_surprisal":
                w_s = 1.0
            elif scorer in ("local_attn_salience", "local_attn_peak"):
                w_s = 0.0
            else:
                w_s = float(self.cfg.consensus_surprisal_weight)

            # C. Top-25%-Head Non-Adjacent Local Attention Salience across mid/upper layers (skipped when w_s == 1.0!)
            if w_s < 1.0:
                norm_head_curves = []
                for st in cf_states[l_min:]:
                    sal_l = st.extract_page_local_salience(B)  # [H_kv, B]
                    if sal_l is None:
                        continue
                    bs = st.bulk_state
                    page_rms = torch.sqrt((sal_l * sal_l).mean(dim=-1, keepdim=True) + 1e-12)
                    if bs is not None and self._cons_pages_seen > 0:
                        hist_h = torch.sqrt(bs.sal_sq_ema.clamp(min=0.0) + 1e-12).unsqueeze(-1)
                        denom_h = torch.where((bs.sal_sq_ema > 1e-12).unsqueeze(-1), hist_h, page_rms)
                    else:
                        denom_h = page_rms
                    norm_head_curves.append(sal_l / denom_h.clamp(min=1e-6))

                if norm_head_curves:
                    s_all = torch.cat(norm_head_curves, dim=0)  # [N_lh, B]
                    k_top = max(1, s_all.shape[0] // 4)
                    top_attn = torch.topk(s_all, k=k_top, dim=0).values.mean(dim=0)  # [B]
                else:
                    top_attn = torch.ones((B,), device=device, dtype=torch.float32)
            else:
                top_attn = torch.ones((B,), device=device, dtype=torch.float32)

            # D. Exact Causal Self-Information I(x_t) for page [0..B)
            assert st0.local_surprisal is not None
            surp_page = st0.local_surprisal[0, :B].clamp(min=0.0)  # [B]

            # Global historical RMS normalization (NEVER page-local Z-score -> preserves dense-needle pages!)
            surp_ms = float((surp_page * surp_page).mean().item())
            attn_ms = float((top_attn * top_attn).mean().item())
            if self._cons_pages_seen == 0:
                surp_rms = math.sqrt(max(surp_ms, 1e-12))
                attn_rms = math.sqrt(max(attn_ms, 1e-12))
                self._cons_surp_sq_ema = max(surp_ms, 1e-12)
                self._cons_attn_sq_ema = max(attn_ms, 1e-12)
            else:
                surp_rms = math.sqrt(max(self._cons_surp_sq_ema, 1e-12))
                attn_rms = math.sqrt(max(self._cons_attn_sq_ema, 1e-12))
                self._cons_surp_sq_ema = 0.98 * self._cons_surp_sq_ema + 0.02 * surp_ms
                self._cons_attn_sq_ema = 0.98 * self._cons_attn_sq_ema + 0.02 * attn_ms

            norm_surp = surp_page / max(surp_rms, 1e-6)
            norm_attn = top_attn / max(attn_rms, 1e-6)
            s_cons = (w_s * norm_surp + (1.0 - w_s) * norm_attn).unsqueeze(0)  # [1, B]
            blend_ms = float((s_cons * s_cons).mean().item())
            if self._cons_pages_seen == 0:
                hist_rms_arr = np.array([math.sqrt(max(blend_ms, 1e-12))], dtype=np.float32)
                hist_valid_arr = np.array([0], dtype=np.uint8)
                self._cons_blend_sq_ema = max(blend_ms, 1e-12)
            else:
                hist_rms_arr = np.array([math.sqrt(max(self._cons_blend_sq_ema, 1e-12))], dtype=np.float32)
                hist_valid_arr = np.array([1], dtype=np.uint8)
                self._cons_blend_sq_ema = 0.98 * self._cons_blend_sq_ema + 0.02 * blend_ms

            # E. ONE model-wide 1D K-Disjoint-Intervals DP (S=16) -> broadcast to ALL L layers!
            scores_1, is_sparse_1, selected_1, n_selected_1 = select_spans_batch(
                s_cons,
                s_cons,
                k_keep=st0.keep_per_page,
                span_len=st0.eff_span_len,
                hit_snap=None,
                hist_rms=hist_rms_arr,
                hist_valid=hist_valid_arr,
                prev_edge_active=prev_edge_active,
                prev_edge_score=prev_edge_score,
                sal_lambda=self.cfg.sal_lambda,
                use_global_sigma_ref=self.cfg.use_global_sigma_ref,
                use_causal_envelope=self.cfg.use_causal_envelope,
                envelope_decay=self.cfg.envelope_decay,
                use_asymmetric_kernel=self.cfg.use_asymmetric_kernel,
                use_page_stitch=self.cfg.use_page_stitch,
                selector=selector,
            )

            for st in cf_states:
                st.apply_consensus_fold_page(B, scores_1, is_sparse_1, selected_1, n_selected_1, self._inv_freq)

            self._cons_pages_seen += 1

    def _default_stop_ids(self, stop_token_ids: Optional[list[int]]) -> set[int]:
        if stop_token_ids is not None:
            return set(int(t) for t in stop_token_ids)
        stops: set[int] = set()
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            eos = self.tokenizer.eos_token_id
            if isinstance(eos, (list, tuple, set)):
                stops.update(int(x) for x in eos)
            else:
                stops.add(int(eos))
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
            eos = gen_cfg.eos_token_id
            if isinstance(eos, (list, tuple, set)):
                stops.update(int(x) for x in eos)
            else:
                stops.add(int(eos))
        return stops

    def _boundary_state_bytes(self) -> int:
        """Bytes of live cross-chunk boundary hidden state (Proxy B2 boundary row)."""
        return _obj_bytes(self._prev_last_hidden)

    def _shared_turboquant_table_bytes(self) -> int:
        """Exact bytes of runner-owned shared TurboQuant tables (F = 4 * (2*D^2 + 2^b)), counted once."""
        return int(self._turboquant_tables.nbytes()) if self._turboquant_tables is not None else 0

    def _shared_am_build_bytes(self) -> tuple[int, int]:
        """Exact bytes of runner-owned Attention Matching document tape and reusable fitting arena."""
        tape_b = _obj_bytes(self._am_doc_tape)
        arena_b = int(self._am_arena.nbytes()) if self._am_arena is not None else 0
        return tape_b, arena_b

    def measure_router_static_bytes(self) -> int:
        """Exact unique NumPy/tensor byte footprint of retained CSR router lookup arrays (`self._tok_gram_cache`)."""
        return unique_storage_bytes(collect_strict_storage_objects(self._tok_gram_cache))

    def measure_static_overhead_bytes(self) -> int:
        """Static method-level overhead (Proxy B2 Gram/probe + RHT/Lloyd tables + CSR router LUTs), reported separately from KV+tape."""
        from .math_core import _HADAMARD_CACHE, _RADEMACHER_CACHE
        from .quant_rht import _BOUNDS_CACHE, _BYTE_LUT_CACHE

        objs: list[Any] = []
        if self._proxy_b2 is not None:
            for k, v in vars(self._proxy_b2).items():
                if k in ("W", "bias"):
                    continue  # Borrowed model weights, not method overhead
                if isinstance(v, (torch.Tensor, np.ndarray)):
                    objs.append(v)
        if self.cfg.uses_rht_q4 or self.cfg.method == "h2o_q4":
            objs.extend(_HADAMARD_CACHE.values())
            objs.extend(_RADEMACHER_CACHE.values())
            objs.extend(_BOUNDS_CACHE.values())
            objs.extend(_BYTE_LUT_CACHE.values())
        objs.extend(collect_strict_storage_objects(self._tok_gram_cache))
        return unique_storage_bytes(objs)

    _HOT_PATH_STRICT_STAGES = frozenset({
        "prefill_block",
        "decode_step",
        "doc_block",
        "ppl_chunk",
        "forward_logits_block",
    })

    @staticmethod
    def _is_valid_transient_scalar_acc(t: Any, *, expected_shape: tuple[int, ...], expected_dtype: torch.dtype, expected_bytes: int) -> bool:
        if not isinstance(t, torch.Tensor):
            return False
        if tuple(t.shape) != expected_shape or t.dtype != expected_dtype:
            return False
        if int(t.untyped_storage().nbytes()) != expected_bytes:
            return False
        return True

    def _strict_layer_storage_objects(
        self,
        st: BaseLayerKVState,
        *,
        allow_transient_telemetry: bool = False,
    ) -> list[Any]:
        """Collect ALL owned tensors/arrays on a strict layer state (including private fields & nested containers)."""
        excl = {id(self.model), id(self.tokenizer), id(self.cfg), id(self.budget), id(st.cfg), id(st.budget)}
        if self._turboquant_tables is not None:
            excl.add(id(self._turboquant_tables))
        if self._inv_freq is not None:
            excl.add(id(self._inv_freq))
        if allow_transient_telemetry:
            fw_t = getattr(st, "fold_weight_sum_t", None)
            if fw_t is not None and self._is_valid_transient_scalar_acc(
                fw_t, expected_shape=(), expected_dtype=torch.float32, expected_bytes=4
            ):
                excl.add(id(fw_t))
            cf3_t = getattr(st, "_cf3_diag_t", None)
            if cf3_t is not None and self._is_valid_transient_scalar_acc(
                cf3_t, expected_shape=(4,), expected_dtype=torch.int64, expected_bytes=32
            ):
                excl.add(id(cf3_t))
        return collect_strict_storage_objects(st, exclude_ids=excl)

    def measure_unique_storage_bytes(self, *, allow_transient_telemetry: bool = False) -> int:
        """Exact unique physical backing-storage bytes across all retained layer states, shared tables/arena/tape, and boundary row."""
        objs: list[Any] = []
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
            for st in self.layer_states:
                objs.extend(self._strict_layer_storage_objects(st, allow_transient_telemetry=allow_transient_telemetry))
            if self._turboquant_tables is not None:
                objs.extend(collect_strict_storage_objects(self._turboquant_tables))
            if self._am_doc_tape is not None:
                objs.extend(collect_strict_storage_objects(self._am_doc_tape))
            if self._am_arena is not None:
                objs.extend(collect_strict_storage_objects(self._am_arena))
        else:
            for st in self.layer_states:
                objs.extend(st.retained_storage_objects())
            if self._turboquant_tables is not None:
                objs.extend(self._turboquant_tables.storage_objects())
        for buf in (
            self._tape_ids,
            self._tape_lo16,
            self._tape_hi8,
            self._tape_surp_u8,
            self._tape_meta,
            self._prev_last_hidden,
        ):
            if buf is not None:
                objs.append(buf)
        return unique_storage_bytes(objs)

    def measure_live_memory_bytes(self, *, allow_transient_telemetry: bool = False) -> dict[str, int]:
        """Exact runtime tensor/array byte census across all layers (+ shared tables/arena/tape/boundary row)."""
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS and not allow_transient_telemetry:
            for st in self.layer_states:
                st.flush_diagnostic_accumulators()
        tape_b = self._shared_tape_bytes()
        boundary_b = self._boundary_state_bytes()
        tq_b = self._shared_turboquant_table_bytes()
        am_tape_b, am_arena_b = self._shared_am_build_bytes()
        am_shared_b = am_tape_b + am_arena_b
        live_retained = (
            sum(st.live_retained_bytes() for st in self.layer_states) + tape_b + boundary_b + tq_b + am_shared_b
        )
        active_read = (
            sum(st.active_read_bytes() for st in self.layer_states) + tape_b + boundary_b + tq_b + am_shared_b
        )
        peak_serve = sum(st.peak_live_bytes for st in self.layer_states) + tape_b + boundary_b + tq_b + am_shared_b
        peak_live = max(peak_serve, int(self._am_peak_build_bytes), int(self._am_peak_serve_bytes))
        unique_b = self.measure_unique_storage_bytes(allow_transient_telemetry=allow_transient_telemetry)
        router_b = self.measure_router_static_bytes()
        static_b = self.measure_static_overhead_bytes()
        reported_snap_b = (
            int(self._active_reuse_snapshot_bytes)
            if self._active_reuse_snapshot_bytes > 0
            else int(self._reuse_snapshot_bytes)
        )
        return {
            "live_retained_bytes": int(live_retained),
            "kv_and_tape_retained_bytes": int(live_retained),
            "live_unique_storage_bytes": int(unique_b),
            "active_read_bytes": int(active_read),
            "peak_prefill_kv_bytes": int(peak_live),
            "am_peak_build_bytes": int(self._am_peak_build_bytes),
            "am_peak_serve_bytes": int(self._am_peak_serve_bytes),
            "live_retained_bytes_per_layer": int(self.layer_states[0].live_retained_bytes()) if self.layer_states else 0,
            "shared_tape_ring_bytes": int(tape_b),
            "shared_turboquant_table_bytes": int(tq_b),
            "am_doc_tape_bytes": int(am_tape_b),
            "am_arena_bytes": int(am_arena_b),
            "boundary_state_bytes": int(boundary_b),
            "router_static_bytes": int(router_b),
            "kv_tape_plus_router_bytes": int(live_retained + router_b),
            "static_overhead_bytes": int(static_b),
            "reuse_snapshot_bytes": int(reported_snap_b),
            "ledger_budget_bytes": int(self.budget["total_retained_bytes"]),
        }

    def verify_strict_byte_invariants(self, stage: str = "runtime") -> dict[str, int]:
        """Enforce runtime physical byte contract (`live == unique == occupancy_formula <= ledger <= target`).

        Active for strict physical-byte comparators (`keydiff`, `turboquant`, `turboquant_fifo`, `attention_matching`).
        Raises RuntimeError immediately on any missing measurement, oversized backing view,
        private/nested unledgered buffer, non-runner-owned table, leftover fit buffer, or over-budget violation.
        """
        is_hot_path = stage in self._HOT_PATH_STRICT_STAGES
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS and not is_hot_path:
            for st in self.layer_states:
                st.flush_diagnostic_accumulators()
        live_mem = self.measure_live_memory_bytes(allow_transient_telemetry=is_hot_path)
        if self.cfg.method not in STRICT_PHYSICAL_BYTE_METHODS:
            return live_mem

        expected_layers_total = 0
        for st in self.layer_states:
            if not hasattr(st, "expected_live_bytes"):
                raise RuntimeError(
                    f"Strict byte enforcement requires expected_live_bytes() on {type(st).__name__} at {stage}"
                )
            if isinstance(st, TurboQuantLayerState) and not st.is_l0_bf16:
                if st._tables is not self._turboquant_tables or not st._require_shared_tables:
                    raise RuntimeError(
                        f"Strict TurboQuant ownership violation at {stage} on layer {st.layer_idx}: "
                        f"layer does not reference the runner-owned shared table instance"
                    )
            exp_l = int(st.expected_live_bytes())
            live_l = int(st.live_retained_bytes())
            uniq_l = unique_storage_bytes(
                self._strict_layer_storage_objects(st, allow_transient_telemetry=is_hot_path)
            )
            if live_l != exp_l or uniq_l != live_l:
                raise RuntimeError(
                    f"Strict layer byte violation at {stage} for {self.cfg.method} layer {st.layer_idx}: "
                    f"live={live_l}, unique={uniq_l}, expected={exp_l}"
                )
            expected_layers_total += exp_l

        tq_b = self._shared_turboquant_table_bytes()
        if self._turboquant_tables is not None:
            exp_tq = int(self.budget["turboquant_table_bytes"])
            uniq_tq = unique_storage_bytes(collect_strict_storage_objects(self._turboquant_tables))
            if tq_b != exp_tq or uniq_tq != exp_tq:
                raise RuntimeError(
                    f"Strict TurboQuant shared-table byte violation at {stage}: "
                    f"nbytes={tq_b}, unique={uniq_tq}, expected={exp_tq}"
                )

        am_tape_b, am_arena_b = self._shared_am_build_bytes()
        if self.cfg.method == "attention_matching":
            if self._am_doc_tape is not None:
                uniq_tape = unique_storage_bytes(collect_strict_storage_objects(self._am_doc_tape))
                if uniq_tape != am_tape_b or am_tape_b > int(self.budget["am_tape_max_bytes"]):
                    raise RuntimeError(
                        f"Strict AM doc-tape byte violation at {stage}: "
                        f"nbytes={am_tape_b}, unique={uniq_tape}, max={self.budget['am_tape_max_bytes']}"
                    )
            if self._am_arena is not None:
                exp_arena = int(self.budget["am_arena_bytes"])
                uniq_arena = unique_storage_bytes(collect_strict_storage_objects(self._am_arena))
                if am_arena_b != exp_arena or uniq_arena != exp_arena:
                    raise RuntimeError(
                        f"Strict AM arena byte violation at {stage}: "
                        f"nbytes={am_arena_b}, unique={uniq_arena}, expected={exp_arena}"
                    )
            if stage in ("doc_end", "prefill_block", "decode_step", "collect_diagnostics"):
                if self._am_doc_tape is not None or self._am_arena is not None:
                    raise RuntimeError(
                        f"Strict AM leftover build buffer alive after finalization at {stage}: "
                        f"tape_bytes={am_tape_b}, arena_bytes={am_arena_b}"
                    )

        tape_b = self._shared_tape_bytes()
        if self.cfg.uses_uint24_tape:
            exp_tape = int(self.budget.get("v2_tape_ring_bytes", 0))
            if tape_b != exp_tape:
                raise RuntimeError(
                    f"Strict {self.cfg.method} tape byte violation at {stage}: tape_b={tape_b}, expected={exp_tape}"
                )
        elif self.cfg.method != "attention_matching" and tape_b != 0:
            raise RuntimeError(
                f"Strict {self.cfg.method} unexpected non-zero tape bytes at {stage}: tape_b={tape_b}"
            )

        expected_total = tape_b + tq_b + am_tape_b + am_arena_b + expected_layers_total
        live = int(live_mem["live_retained_bytes"])
        unique = int(live_mem["live_unique_storage_bytes"])
        ledger = int(self.budget["total_retained_bytes"])
        target = self.budget.get("target_budget_bytes")

        if live <= 0 or unique <= 0:
            raise RuntimeError(
                f"Missing runtime byte measurement at {stage} for {self.cfg.method}: live={live}, unique={unique}"
            )
        if live != expected_total or unique != live:
            raise RuntimeError(
                f"Strict physical byte mismatch at {stage} for {self.cfg.method}: "
                f"live={live}, unique={unique}, expected={expected_total}"
            )
        if unique > ledger:
            raise RuntimeError(
                f"Strict byte ledger exceeded at {stage} for {self.cfg.method}: unique={unique} > ledger={ledger}"
            )
        if target is not None:
            tgt_i = int(target)
            if ledger > tgt_i or unique > tgt_i:
                raise RuntimeError(
                    f"Strict byte target exceeded at {stage} for {self.cfg.method}: "
                    f"unique={unique}, ledger={ledger}, target={tgt_i}"
                )
        elif self.cfg.strict_byte_match:
            raise RuntimeError(f"Missing target_budget_bytes under strict_byte_match for {self.cfg.method} at {stage}")

        if self.cfg.method == "attention_matching":
            is_build_stage = stage.startswith(("doc_block", "fit_"))
            if is_build_stage:
                if live > self._am_peak_build_bytes:
                    self._am_peak_build_bytes = live
            elif stage in ("doc_end", "prefill_block", "decode_step", "collect_diagnostics"):
                if live > self._am_peak_serve_bytes:
                    self._am_peak_serve_bytes = live
        return live_mem

    def _collect_diagnostics(self) -> tuple[int, dict[str, Any]]:
        for st in self.layer_states:
            st.flush_diagnostic_accumulators()
        peak_kv = max((st.peak_kv_tokens for st in self.layer_states), default=0)
        pages_folded = sum(st.pages_folded for st in self.layer_states)
        compactions = sum(st.compactions for st in self.layer_states)
        fw_sum = sum(st.get_fold_weight_sum() for st in self.layer_states)
        fw_steps = sum(st.fold_weight_steps for st in self.layer_states)
        mean_fw = (fw_sum / fw_steps) if fw_steps > 0 else 0.0
        live_mem = self.verify_strict_byte_invariants(stage="collect_diagnostics")
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
            tgt = self.budget.get("target_budget_bytes")
            runtime_budget_ok = (
                live_mem["live_retained_bytes"] > 0
                and live_mem["live_retained_bytes"] == live_mem["live_unique_storage_bytes"]
                and live_mem["live_unique_storage_bytes"] <= live_mem["ledger_budget_bytes"]
                and (tgt is None or live_mem["ledger_budget_bytes"] <= int(tgt))
            )
        else:
            runtime_budget_ok = bool(self.budget["budget_satisfied"])
        diag = {
            "method": self.cfg.method,
            "novel_variant": self.cfg.novel_variant,
            "resolved_surprise_scorer": self.budget["resolved_surprise_scorer"],
            "effective_boltz_m_c": int(self.budget["effective_boltz_m_c"]),
            "effective_page_size": int(self.budget["effective_page_size"]),
            "pages_folded": int(pages_folded),
            "pages_folded_per_layer": int(self.layer_states[0].pages_folded) if self.layer_states else 0,
            "compactions": int(compactions),
            "compactions_per_layer": int(self.layer_states[0].compactions) if self.layer_states else 0,
            "mean_fold_weight": float(mean_fw),
            "storage_complexity": self.budget["storage_complexity"],
            "effective_n_sink": int(self.budget["effective_n_sink"]),
            "effective_window": int(self.budget["effective_window"]),
            "effective_sparse_cap": int(self.budget["effective_sparse_cap"]),
            "token_equiv_per_layer": float(self.budget["token_equiv_per_layer"]),
            "budget_satisfied": bool(runtime_budget_ok),
            "live_retained_bytes": live_mem["live_retained_bytes"],
            "kv_and_tape_retained_bytes": live_mem["kv_and_tape_retained_bytes"],
            "live_unique_storage_bytes": live_mem["live_unique_storage_bytes"],
            "active_read_bytes": live_mem["active_read_bytes"],
            "peak_prefill_kv_bytes": live_mem["peak_prefill_kv_bytes"],
            "boundary_state_bytes": live_mem["boundary_state_bytes"],
            "router_static_bytes": live_mem["router_static_bytes"],
            "kv_tape_plus_router_bytes": live_mem["kv_tape_plus_router_bytes"],
            "static_overhead_bytes": live_mem["static_overhead_bytes"],
            "reuse_snapshot_bytes": live_mem["reuse_snapshot_bytes"],
            "ledger_budget_bytes": live_mem["ledger_budget_bytes"],
            "byte_budget_scope": "kv_and_tape_excluding_static_router_luts",
        }
        if self.cfg.method == "keydiff" and self.layer_states and isinstance(self.layer_states[0], KeyDiffLayerState):
            diag["retained_tokens_per_layer"] = int(self.layer_states[0].occupancy)
            diag["evicted_tokens_per_layer"] = int(self.layer_states[0].evicted_tokens)
            diag["evicted_tokens_total"] = int(
                sum(st.evicted_tokens for st in self.layer_states if isinstance(st, KeyDiffLayerState))
            )
        if self.cfg.method in ("turboquant", "turboquant_fifo", "turboquant_l0_bf16", "turboquant_l0_bf16_fifo") and self.layer_states and isinstance(self.layer_states[0], TurboQuantLayerState):
            diag["turboquant_mse_bits"] = int(self.cfg.turboquant_mse_bits)
            diag["turboquant_overflow"] = str(self.cfg.turboquant_overflow)
            diag["turboquant_l0_bf16"] = bool(self.budget.get("turboquant_l0_bf16", False))
            diag["comparison_label"] = str(self.budget.get("comparison_label", self.cfg.method))
            diag["shared_turboquant_table_bytes"] = int(live_mem["shared_turboquant_table_bytes"])
            diag["retained_tokens_per_layer"] = int(self.layer_states[0].occupancy)
            diag["evicted_tokens_per_layer"] = int(self.layer_states[0].evicted_tokens)
            diag["evicted_tokens_total"] = int(
                sum(st.evicted_tokens for st in self.layer_states if isinstance(st, TurboQuantLayerState))
            )
        if self.cfg.method == "attention_matching" and self.layer_states and isinstance(self.layer_states[0], AttentionMatchingLayerState):
            am_states = [st for st in self.layer_states if isinstance(st, AttentionMatchingLayerState)]
            all_ranks = [r for st in am_states for r in st.effective_ranks]
            status_counts: dict[str, int] = {}
            for st in am_states:
                for s_name in st.mass_fit_statuses:
                    status_counts[s_name] = status_counts.get(s_name, 0) + 1
            diag["am_profile"] = str(self.cfg.am_profile)
            diag["am_ref_source"] = str(self.cfg.am_ref_source)
            diag["am_mass_shift"] = str(self.cfg.am_mass_shift)
            diag["am_beta_min"] = self.cfg.am_beta_min
            diag["am_beta_max"] = self.cfg.am_beta_max
            diag["am_pg_iters"] = int(self.cfg.am_pg_iters)
            diag["am_prefix_slots_per_layer"] = int(am_states[0].prefix_slots)
            diag["am_fitted_slots_per_layer"] = int(am_states[0].fitted_slots)
            diag["am_tail_slots_per_layer"] = int(am_states[0].tail_slots)
            diag["am_tail_evictions_per_layer"] = int(am_states[0].tail_evictions)
            diag["am_tail_evictions_total"] = int(sum(st.tail_evictions for st in am_states))
            diag["am_nnls_all_converged"] = bool(all(st.nnls_converged for st in am_states))
            diag["am_fit_status_counts"] = status_counts
            diag["am_mass_pg_residual_max"] = float(max((st.max_pg_residual for st in am_states), default=0.0))
            diag["am_effective_rank_mean"] = float(sum(all_ranks) / len(all_ranks)) if all_ranks else 0.0
            diag["am_effective_rank_min"] = int(min(all_ranks)) if all_ranks else 0
            diag["am_effective_rank_max"] = int(max(all_ranks)) if all_ranks else 0
            diag["am_fit_sec"] = float(self._am_fit_sec)
            diag["am_repeat_total_seq_len"] = int(self._am_repeat_total_seq_len)
            diag["am_arena_bytes_planned"] = int(self.budget["am_arena_bytes"])
            diag["am_tape_max_bytes_planned"] = int(self.budget["am_tape_max_bytes"])
            diag["am_peak_build_bytes"] = int(self._am_peak_build_bytes)
            diag["am_peak_serve_bytes"] = int(self._am_peak_serve_bytes)
        if self.cfg.uses_tape_replay:
            diag["shared_tape_ring_bytes"] = live_mem["shared_tape_ring_bytes"]
            diag["tape_replay"] = dict(self._last_route_info)
        c2_unified_states = [st for st in self.layer_states if isinstance(st, CF2Cycle2UnifiedLayerState)]
        if c2_unified_states:
            diag["replay_swaps_committed"] = int(sum(st._replay_swaps_committed for st in c2_unified_states))
            diag["replay_truncated"] = int(sum(st._replay_truncated for st in c2_unified_states))
            diag["replay_aborts"] = int(sum(st._replay_aborts for st in c2_unified_states))
            diag["replay_exhaustive_fallbacks"] = int(sum(st._replay_exhaustive_fallbacks for st in c2_unified_states))
            diag["replay_splits_committed"] = int(sum(st._replay_splits_committed for st in c2_unified_states))
            diag["replay_absent_committed"] = int(sum(st._replay_absent_committed for st in c2_unified_states))
            diag["replay_singleton_pins"] = int(sum(st._replay_singleton_pins for st in c2_unified_states))
        return peak_kv, diag

    def _sync_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _reset_vram_stats(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def _peak_vram_bytes(self) -> int:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            return int(torch.cuda.max_memory_allocated(self.device))
        return 0

    def _call_model(self, *, input_ids, position_ids, use_cache: bool = False, logits_to_keep=0):
        if self.model_type == "nanbeige":
            out = self.model(input_ids=input_ids, position_ids=position_ids, use_cache=use_cache)
            if isinstance(logits_to_keep, torch.Tensor):
                out.logits = out.logits[:, logits_to_keep, :]
            elif isinstance(logits_to_keep, int) and logits_to_keep > 0:
                out.logits = out.logits[:, -logits_to_keep:, :]
            return out
        return self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
        )

    @torch.inference_mode()
    def _prefill_chunks(
        self,
        ids: torch.Tensor,
        start_pos: int,
        chunk_size: int,
        need_last_logits: bool = True,
        record_tape: bool = True,
    ) -> Optional[torch.Tensor]:
        """Chunked prefill returning last-token logits [1, vocab] if need_last_logits."""
        L = int(ids.shape[1])
        pos = int(start_pos)
        last_logits: Optional[torch.Tensor] = None
        self._is_decode_step = False
        use_v2_proxy = self.cfg.is_v2 and (self._proxy_b2 is not None)
        eff_chunk = min(chunk_size, max(64, 4 * int(self.budget["effective_page_size"]))) if self.cfg.is_v2 else chunk_size

        for off in range(0, L, eff_chunk):
            end = min(L, off + eff_chunk)
            if record_tape and self._has_tape:
                self._append_tape_ids(ids[0, off:end].detach().to("cpu").tolist())
            chunk = ids[:, off:end].to(self.device, non_blocking=True)
            q_len = end - off
            pos_1d = torch.arange(pos, pos + q_len, device=self.device, dtype=torch.long)
            self._current_pos_ids = pos_1d

            if self.cfg.is_v2:
                self._capture_norm_hidden = use_v2_proxy
                ltk = 1 if use_v2_proxy else 0
                out = self._call_model(
                    input_ids=chunk,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=ltk,
                )
                self._capture_norm_hidden = False
                self._after_v2_chunk_forward(chunk, None if use_v2_proxy else out.logits)
            elif self.cfg.uses_c2_surp and self._proxy_b2 is not None:
                self._capture_norm_hidden = True
                for st in self.layer_states:
                    if isinstance(st, CF2Cycle2UnifiedLayerState):
                        st._defer_evict = True
                out = self._call_model(
                    input_ids=chunk,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=1,
                )
                self._capture_norm_hidden = False
                for st in self.layer_states:
                    if isinstance(st, CF2Cycle2UnifiedLayerState):
                        st._defer_evict = False
                self._after_c2_surp_chunk_forward(chunk, pos)
            else:
                out = self._call_model(
                    input_ids=chunk,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=0 if self._uses_model_consensus else 1,
                )
                if self._uses_model_consensus:
                    self._after_chunk_forward(chunk, out.logits)
            if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
                self.verify_strict_byte_invariants(stage="prefill_block")
            if need_last_logits and end == L:
                last_logits = out.logits[:, -1, :]
            pos += q_len

        self._current_pos_ids = None
        return last_logits

    @torch.inference_mode()
    def _greedy_decode_from_logits(
        self,
        first_logits: torch.Tensor,
        start_pos: int,
        max_new_tokens: int,
        stop_ids: set[int],
    ) -> tuple[list[int], float]:
        """Greedy (T=0) decoding starting from prefill's final-token logits."""
        output_ids: list[int] = []
        if max_new_tokens <= 0:
            return output_ids, 0.0

        next_tok = int(torch.argmax(first_logits, dim=-1).item())
        if next_tok in stop_ids:
            return output_ids, 0.0
        output_ids.append(next_tok)

        self._sync_cuda()
        t_dec0 = time.perf_counter()
        self._is_decode_step = True
        pos = int(start_pos)

        for _ in range(1, max_new_tokens):
            inp = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
            pos_1d = torch.tensor([pos], device=self.device, dtype=torch.long)
            self._current_pos_ids = pos_1d
            use_v2_proxy = self.cfg.is_v2 and (self._proxy_b2 is not None)
            self._capture_norm_hidden = use_v2_proxy
            out = self._call_model(
                input_ids=inp,
                position_ids=pos_1d.unsqueeze(0),
                use_cache=False,
                logits_to_keep=1,
            )
            self._capture_norm_hidden = False
            if self.cfg.is_v2:
                self._after_v2_chunk_forward(inp, None if use_v2_proxy else out.logits)
            elif self._uses_model_consensus:
                self._after_chunk_forward(inp, out.logits)
            if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
                self.verify_strict_byte_invariants(stage="decode_step")
            pos += 1
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            if next_tok in stop_ids:
                break
            output_ids.append(next_tok)

        self._is_decode_step = False
        self._current_pos_ids = None
        self._sync_cuda()
        decode_sec = time.perf_counter() - t_dec0
        return output_ids, decode_sec

    @torch.inference_mode()
    def _finalize_attention_matching_doc(
        self,
        *,
        need_last_logits: bool = False,
    ) -> Optional[torch.Tensor]:
        """Cache-free, document-only teacher pass fitting one layer and one KV head at a time.

        Supports both `repeat_box_v3` (exact chat prefix preservation + on-policy repeat-prefill
        reference queries + per-row logit-shifted bounded mass LS) and `context_nnls_v2`
        (context-prefill ablation). Preallocates each layer's final banks once and projects K/V
        in tiles so no full-layer Q/K/V projections, head lists, or stack duplicates survive
        across checkpoints. Drops the int32 document tape and single reusable fitting arena
        BEFORE any query token enters the model.
        """
        if self._am_doc_tape is None:
            raise RuntimeError("Attention Matching finalization called without staged document tape")

        t_fit0 = time.perf_counter()
        T = int(self._am_doc_tape.numel())
        C = int(self.budget["am_capacity"])
        r_max = int(self.budget["am_max_ref_queries"])
        tile_size = int(self.cfg.am_fit_tile_size)
        nnls_eps = float(self.cfg.am_nnls_eps)
        ref_source = str(self.cfg.am_ref_source)
        mass_shift = str(self.cfg.am_mass_shift)
        beta_min = self.cfg.am_beta_min
        beta_max = self.cfg.am_beta_max
        pg_iters = int(self.cfg.am_pg_iters)
        include_row_max = bool(self.budget.get("am_use_row_max_arena", True))
        planned_prefix = int(self.budget.get("am_prefix_tokens", 0))
        H_kv = self.num_kv_heads
        G = self.num_q_heads // H_kv
        D = self.head_dim

        # Determine exact matched chat prefix length S_actual (strictly <= planned_prefix)
        doc_ids_list = self._am_doc_tape.detach().to("cpu", dtype=torch.int64).tolist()
        chat_pref_ids, repeat_instr_ids = resolve_am_chat_prefix_and_repeat(self.tokenizer, "auto")
        if bool(self.cfg.am_preserve_prefix) and planned_prefix > 0:
            if chat_pref_ids:
                if len(chat_pref_ids) <= planned_prefix and doc_ids_list[: len(chat_pref_ids)] == chat_pref_ids:
                    S_actual = len(chat_pref_ids)
                else:
                    S_actual = 0
            else:
                # Tokenizer-less unit tests with explicit planned am_prefix_tokens
                S_actual = min(planned_prefix, max(0, T - 1))
        else:
            S_actual = 0

        T_body = T - S_actual
        c_fit = min(C, T_body)
        is_exact_doc = bool(T_body <= C)

        self._am_arena = AttentionMatchingArena(
            capacity=C,
            max_ref_queries=r_max,
            head_dim=D,
            kv_dtype=self.model_dtype,
            device=self.device,
            include_row_max=include_row_max,
        )
        self.verify_strict_byte_invariants(stage="fit_arena_alloc")

        # Embed original document tokens at positions 0..T-1 and immediately free tape_ids
        tape_ids = self._am_doc_tape.to(device=self.device, dtype=torch.long).unsqueeze(0)  # [1, T]
        pos_doc = torch.arange(T, device=self.device, dtype=torch.long).unsqueeze(0)
        hidden_doc = self.model.model.embed_tokens(tape_ids)
        del tape_ids

        rotary_emb = getattr(self.model.model, "rotary_emb", None)
        if rotary_emb is None:
            rotary_emb = getattr(self.model.model.layers[0].self_attn, "rotary_emb")
        pe_doc = rotary_emb(hidden_doc, pos_doc)
        cos_doc, sin_doc = pe_doc

        # Build document-only synthetic repeat continuation when ref_source == "repeat" and compression applies
        hidden_rep: Optional[torch.Tensor] = None
        pos_rep: Optional[torch.Tensor] = None
        pe_rep: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        cos_rep: Optional[torch.Tensor] = None
        sin_rep: Optional[torch.Tensor] = None
        T_rep = 0
        if ref_source == "repeat" and not is_exact_doc:
            rep_id_list = list(repeat_instr_ids) + doc_ids_list[S_actual:T]
            max_pos_emb = int(getattr(self.model.config, "max_position_embeddings", 0) or 0)
            if max_pos_emb > 0 and T + len(rep_id_list) > max_pos_emb:
                avail = max_pos_emb - T
                if avail <= 0:
                    raise RuntimeError(
                        f"Attention Matching repeat-prefill exceeds max_position_embeddings={max_pos_emb} "
                        f"with document length T={T}"
                    )
                rep_id_list = rep_id_list[:avail]
            T_rep = len(rep_id_list)
            self._am_repeat_total_seq_len = T + T_rep
            rep_ids_t = torch.tensor([rep_id_list], dtype=torch.long, device=self.device)
            pos_rep = torch.arange(T, T + T_rep, device=self.device, dtype=torch.long).unsqueeze(0)
            hidden_rep = self.model.model.embed_tokens(rep_ids_t)
            del rep_ids_t, rep_id_list
            pe_rep = rotary_emb(hidden_rep, pos_rep)
            cos_rep, sin_rep = pe_rep
        else:
            self._am_repeat_total_seq_len = T
        del doc_ids_list, chat_pref_ids, repeat_instr_ids

        attn_impl = getattr(self.model.config, "_attn_implementation", "sdpa")
        teacher_mask = (
            _causal_chunk_mask(T, 0, self.device, self.model_dtype)
            if (attn_impl == "eager" and T > 1)
            else None
        )

        def _tile_ckpt(tile_stage: str) -> None:
            self.verify_strict_byte_invariants(stage=tile_stage)

        def _apply_rope_1head(x_2d: torch.Tensor, cos_slice: torch.Tensor, sin_slice: torch.Tensor) -> torch.Tensor:
            # x_2d: [n, D], cos_slice/sin_slice: [1, n, D] -> returns [n, D] via exact model RoPE fn
            x4 = x_2d.unsqueeze(0).unsqueeze(0)
            rot, _ = self._apply_rope_fn(x4, x4, cos_slice, sin_slice)
            return rot[0, 0]

        layers = self.model.model.layers
        last_logits: Optional[torch.Tensor] = None
        try:
            for l_idx, layer in enumerate(layers):
                attn = layer.self_attn
                st = self.layer_states[l_idx]
                assert isinstance(st, AttentionMatchingLayerState)

                # Preallocate layer's final prefix + fitted banks ONCE (zero head lists / stack duplicates!)
                st.allocate_build_banks(
                    prefix_len=S_actual,
                    fitted_len=c_fit,
                    kv_dtype=self.model_dtype,
                    device=self.device,
                    doc_len=T,
                    is_exact_doc=is_exact_doc,
                )

                normed_doc = layer.input_layernorm(hidden_doc)
                normed_rep = layer.input_layernorm(hidden_rep) if hidden_rep is not None else None
                scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(D)))

                # Exact prefix projection (0..S_actual) written directly into st.prefix_k / st.prefix_v
                if S_actual > 0:
                    assert st.prefix_k is not None and st.prefix_v is not None
                    nd_pref = normed_doc[:, :S_actual, :]
                    k_pref_pre = attn.k_proj(nd_pref).view(1, S_actual, H_kv, D).transpose(1, 2)
                    v_pref = attn.v_proj(nd_pref).view(1, S_actual, H_kv, D).transpose(1, 2)
                    _, k_pref_rope = self._apply_rope_fn(
                        k_pref_pre, k_pref_pre, cos_doc[:, :S_actual, :], sin_doc[:, :S_actual, :]
                    )
                    st.prefix_k.copy_(k_pref_rope)
                    st.prefix_v.copy_(v_pref)
                    del nd_pref, k_pref_pre, v_pref, k_pref_rope

                # Borrowed non-owning parameter views for per-head tiled projections
                wq = attn.q_proj.weight
                bq = attn.q_proj.bias
                wk = attn.k_proj.weight
                bk = attn.k_proj.bias
                wv = attn.v_proj.weight
                bv = attn.v_proj.bias

                layer_conv = True
                layer_statuses: list[str] = []
                layer_ranks: list[int] = []
                layer_pg_max = 0.0

                if c_fit > 0:
                    assert st.doc_k is not None and st.doc_v is not None and st.doc_beta is not None
                    use_rep_q = (normed_rep is not None) and (T_rep > 0) and (not is_exact_doc)
                    ref_src_normed = normed_rep if use_rep_q else normed_doc
                    ref_src_cos = cos_rep if use_rep_q else cos_doc
                    ref_src_sin = sin_rep if use_rep_q else sin_doc
                    ref_offset = 0 if use_rep_q else S_actual
                    T_ref_eff = T_rep if use_rep_q else T_body

                    for h_idx in range(H_kv):
                        wk_h = wk[h_idx * D : (h_idx + 1) * D]
                        bk_h = None if bk is None else bk[h_idx * D : (h_idx + 1) * D]
                        wv_h = wv[h_idx * D : (h_idx + 1) * D]
                        bv_h = None if bv is None else bv[h_idx * D : (h_idx + 1) * D]

                        def _sample_q(
                            g_local: int,
                            pos_list: list[int],
                            _h_idx: int = h_idx,
                            _ref_n: torch.Tensor = ref_src_normed,
                            _ref_c: torch.Tensor = ref_src_cos,
                            _ref_s: torch.Tensor = ref_src_sin,
                            _ref_off: int = ref_offset,
                        ) -> torch.Tensor:
                            qh = _h_idx * G + g_local
                            wq_g = wq[qh * D : (qh + 1) * D]
                            bq_g = None if bq is None else bq[qh * D : (qh + 1) * D]
                            idx_t = torch.tensor([_ref_off + p for p in pos_list], dtype=torch.long, device=self.device)
                            x_sel = _ref_n[0].index_select(0, idx_t)
                            q_pre_2d = F.linear(x_sel, wq_g, bq_g)
                            c_sel = _ref_c.index_select(1, idx_t)
                            s_sel = _ref_s.index_select(1, idx_t)
                            return _apply_rope_1head(q_pre_2d, c_sel, s_sel)

                        def _kv_tile(
                            j0: int,
                            j1: int,
                            _wk_h: torch.Tensor = wk_h,
                            _bk_h: Optional[torch.Tensor] = bk_h,
                            _wv_h: torch.Tensor = wv_h,
                            _bv_h: Optional[torch.Tensor] = bv_h,
                        ) -> tuple[torch.Tensor, torch.Tensor]:
                            x_tile = normed_doc[0, S_actual + j0 : S_actual + j1]
                            k_pre_2d = F.linear(x_tile, _wk_h, _bk_h)
                            v_2d = F.linear(x_tile, _wv_h, _bv_h)
                            c_tile = cos_doc[:, S_actual + j0 : S_actual + j1, :]
                            s_tile = sin_doc[:, S_actual + j0 : S_actual + j1, :]
                            return _apply_rope_1head(k_pre_2d, c_tile, s_tile), v_2d

                        _, _, _, fit_info = fit_attention_matching_head(
                            capacity=C,
                            scaling=scaling,
                            arena=self._am_arena,
                            tile_size=tile_size,
                            nnls_eps=nnls_eps,
                            mass_shift=mass_shift,
                            beta_min=beta_min,
                            beta_max=beta_max,
                            pg_iters=pg_iters,
                            checkpoint_fn=_tile_ckpt,
                            sample_q_fn=_sample_q,
                            kv_tile_fn=_kv_tile,
                            ref_len=T_ref_eff,
                            doc_len=T_body,
                            gqa_group=G,
                            out_k=st.doc_k[0, h_idx],
                            out_v=st.doc_v[0, h_idx],
                            out_beta=st.doc_beta[h_idx],
                        )
                        layer_conv = layer_conv and bool(fit_info["nnls_converged"])
                        layer_statuses.append(str(fit_info.get("mass_fit_status", "unknown")))
                        layer_ranks.append(int(fit_info.get("effective_rank", 0)))
                        layer_pg_max = max(layer_pg_max, float(fit_info.get("mass_pg_residual", 0.0)))
                        del _sample_q, _kv_tile, wk_h, bk_h, wv_h, bv_h, fit_info

                st.finalize_build_banks(
                    nnls_converged=layer_conv,
                    mass_fit_statuses=layer_statuses,
                    effective_ranks=layer_ranks,
                    max_pg_residual=layer_pg_max,
                )
                del normed_doc, normed_rep, wq, bq, wk, bk, wv, bv
                self.verify_strict_byte_invariants(stage=f"fit_layer_{l_idx}")

                # Advance dense causal document teacher stream (original cache-free layer forward)
                if (l_idx + 1 < len(layers)) or need_last_logits:
                    patched_fwd = attn.forward
                    attn.forward = self._orig_forwards[l_idx]
                    try:
                        layer_out = layer(
                            hidden_doc,
                            attention_mask=teacher_mask,
                            position_ids=pos_doc,
                            position_embeddings=pe_doc,
                            use_cache=False,
                        )
                        hidden_doc = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    finally:
                        attn.forward = patched_fwd

                # Advance synthetic repeat stream ON-POLICY against already-fitted lower-layer bank `st`
                # using a nonmutating attention read (never mutates serving tail!)
                if hidden_rep is not None and (l_idx + 1 < len(layers)):
                    assert pos_rep is not None and pe_rep is not None
                    patched_fwd = attn.forward

                    def _readonly_repeat_attn(
                        hidden_states: torch.Tensor,
                        position_embeddings: tuple[torch.Tensor, torch.Tensor],
                        attention_mask: Optional[torch.Tensor],
                        past_key_values: Any = None,
                        cache_position: Optional[torch.LongTensor] = None,
                        _attn: torch.nn.Module = attn,
                        _st: AttentionMatchingLayerState = st,
                        _sc: float = scaling,
                        **kwargs: Any,
                    ):
                        inp_shape = hidden_states.shape[:-1]
                        h_shape = (*inp_shape, -1, _attn.head_dim)
                        q_p = _attn.q_proj(hidden_states).view(h_shape).transpose(1, 2)
                        k_p = _attn.k_proj(hidden_states).view(h_shape).transpose(1, 2)
                        v_s = _attn.v_proj(hidden_states).view(h_shape).transpose(1, 2)
                        c_r, s_r = position_embeddings
                        q_r, k_r = self._apply_rope_fn(q_p, k_p, c_r, s_r)
                        del q_p, k_p
                        a_out = _st.forward_attention_readonly(q_r, k_r, v_s, scaling=_sc)
                        del q_r, k_r, v_s
                        a_out = a_out.reshape(*inp_shape, -1).contiguous()
                        return _attn.o_proj(a_out), None

                    attn.forward = _readonly_repeat_attn
                    try:
                        rep_out = layer(
                            hidden_rep,
                            attention_mask=None,
                            position_ids=pos_rep,
                            position_embeddings=pe_rep,
                            use_cache=False,
                        )
                        hidden_rep = rep_out[0] if isinstance(rep_out, tuple) else rep_out
                    finally:
                        attn.forward = patched_fwd
                        del _readonly_repeat_attn

            if need_last_logits:
                normed_final = self.model.model.norm(hidden_doc[:, -1:, :])
                last_logits = self.model.lm_head(normed_final)[:, -1, :]
        finally:
            # Always drop transient teacher/repeat activations, arena, and doc tape BEFORE returning!
            del hidden_doc, pe_doc, cos_doc, sin_doc, pos_doc, teacher_mask
            del hidden_rep, pe_rep, cos_rep, sin_rep, pos_rep
            self._am_arena = None
            self._am_doc_tape = None

        self._am_fit_sec = time.perf_counter() - t_fit0
        return last_logits

    @torch.inference_mode()
    def forward_logits(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Run chunked forward pass and return full sequence logits [1, L, vocab]."""
        if self.cfg.method == "attention_matching":
            raise ValueError("attention_matching requires doc_then_query protocol via prefill_doc_then_query()")
        self.reset_cache()
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        L = int(input_ids.shape[1])
        pos = 0
        logit_chunks = []
        self._is_decode_step = False
        eff_chunk = min(chunk_size, max(64, 4 * int(self.budget["effective_page_size"]))) if self.cfg.is_v2 else chunk_size

        for off in range(0, L, eff_chunk):
            end = min(L, off + eff_chunk)
            if self._has_tape:
                self._append_tape_ids(input_ids[0, off:end].detach().to("cpu").tolist())
            chunk = input_ids[:, off:end].to(self.device, non_blocking=True)
            q_len = end - off
            pos_1d = torch.arange(pos, pos + q_len, device=self.device, dtype=torch.long)
            self._current_pos_ids = pos_1d
            use_v2_proxy = self.cfg.is_v2 and (self._proxy_b2 is not None)
            self._capture_norm_hidden = use_v2_proxy
            out = self._call_model(
                input_ids=chunk,
                position_ids=pos_1d.unsqueeze(0),
                use_cache=False,
                logits_to_keep=0,
            )
            self._capture_norm_hidden = False
            if self.cfg.is_v2:
                self._after_v2_chunk_forward(chunk, None if use_v2_proxy else out.logits)
            elif self._uses_model_consensus:
                self._after_chunk_forward(chunk, out.logits)
            if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
                self.verify_strict_byte_invariants(stage="forward_logits_block")
            logit_chunks.append(out.logits)
            pos += q_len

        self._current_pos_ids = None
        return logit_chunks[0] if len(logit_chunks) == 1 else torch.cat(logit_chunks, dim=1)

    @torch.inference_mode()
    def generate_from_ids(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        chunk_size: int = 512,
        stop_token_ids: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """
        Ingests input_ids via chunked prefill (online folding as position advances)
        and decodes greedily (T=0).
        """
        if self.cfg.method == "attention_matching":
            raise ValueError("attention_matching requires doc_then_query protocol via prefill_doc_then_query()")
        self.reset_cache()
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prompt_len = int(input_ids.shape[1])
        stop_ids = self._default_stop_ids(stop_token_ids)

        self._reset_vram_stats()
        t0 = time.perf_counter()
        last_logits = self._prefill_chunks(input_ids, start_pos=0, chunk_size=chunk_size, need_last_logits=True)
        self._sync_cuda()
        ttft_sec = time.perf_counter() - t0

        assert last_logits is not None
        output_ids, decode_sec = self._greedy_decode_from_logits(
            last_logits, start_pos=prompt_len, max_new_tokens=max_new_tokens, stop_ids=stop_ids
        )
        output_text = (
            self.tokenizer.decode(output_ids, skip_special_tokens=True) if self.tokenizer is not None else ""
        )
        peak_vram = self._peak_vram_bytes()
        peak_kv, diag = self._collect_diagnostics()
        live_mem = self.measure_live_memory_bytes()

        return {
            "output_ids": output_ids,
            "output_text": output_text,
            "prompt_len": prompt_len,
            "gen_len": len(output_ids),
            "ttft_sec": float(ttft_sec),
            "decode_sec": float(decode_sec),
            "peak_vram_bytes": int(peak_vram),
            "retained_budget_bytes": int(live_mem["live_retained_bytes"]),
            "live_retained_bytes": int(live_mem["live_retained_bytes"]),
            "active_read_bytes": int(live_mem["active_read_bytes"]),
            "peak_prefill_kv_bytes": int(live_mem["peak_prefill_kv_bytes"]),
            "peak_kv_tokens_per_layer": int(peak_kv),
            "diagnostics": diag,
        }

    def clear_post_doc_snapshot(self) -> None:
        """Release any stored post-document reuse snapshot and zero its ledger field."""
        self._post_doc_snapshot = None
        self._reuse_snapshot_bytes = 0
        self._active_reuse_snapshot_bytes = 0

    def snapshot_post_doc(self, *, store: bool = True) -> dict[str, Any]:
        """Capture an immutable, bit-exact post-document snapshot with exact counted `reuse_snapshot_bytes`.

        Supports `CF2Cycle2UnifiedLayerState` (and any layer state implementing `snapshot_post_doc()`).
        Snapshot memory is explicitly tracked in `reuse_snapshot_bytes` rather than hidden off-ledger.
        """
        layer_snaps: list[dict[str, Any]] = []
        layer_snap_bytes = 0
        for st in self.layer_states:
            if not hasattr(st, "snapshot_post_doc"):
                raise NotImplementedError(
                    f"Layer state {type(st).__name__} (method={self.cfg.method}) does not implement snapshot_post_doc()"
                )
            ls = st.snapshot_post_doc()
            layer_snaps.append(ls)
            layer_snap_bytes += int(ls["snapshot_bytes"])

        def _np_copy(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
            return None if arr is None else arr.copy()

        def _t_copy(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.detach().clone()

        runner_bufs = {
            "_tape_ids": _np_copy(self._tape_ids),
            "_tape_lo16": _np_copy(self._tape_lo16),
            "_tape_hi8": _np_copy(self._tape_hi8),
            "_tape_surp_u8": _np_copy(self._tape_surp_u8),
            "_tape_meta": _np_copy(self._tape_meta),
            "_prev_last_hidden": _t_copy(self._prev_last_hidden),
            "_prev_last_logit": _t_copy(self._prev_last_logit),
        }
        runner_snap_bytes = unique_storage_bytes([b for b in runner_bufs.values() if b is not None])
        total_snap_bytes = int(layer_snap_bytes + runner_snap_bytes)
        doc_len = int(self.layer_states[0].committed_pos) if self.layer_states else 0
        snap = {
            "method": str(self.cfg.method),
            "doc_len": doc_len,
            "layer_snapshots": layer_snaps,
            "runner_bufs": runner_bufs,
            "runner_scalars": {
                "_local_tok_ids": list(self._local_tok_ids),
                "_last_route_info": dict(self._last_route_info),
                "_loop_call_count": list(self._loop_call_count),
                "_cons_surp_sq_ema": float(self._cons_surp_sq_ema),
                "_cons_attn_sq_ema": float(self._cons_attn_sq_ema),
                "_cons_blend_sq_ema": float(self._cons_blend_sq_ema),
                "_cons_pages_seen": int(self._cons_pages_seen),
            },
            "layer_snapshot_bytes": int(layer_snap_bytes),
            "runner_snapshot_bytes": int(runner_snap_bytes),
            "reuse_snapshot_bytes": int(total_snap_bytes),
        }
        if store:
            self._post_doc_snapshot = snap
            self._reuse_snapshot_bytes = int(total_snap_bytes)
        return snap

    def restore_post_doc(self, snapshot: Optional[dict[str, Any]] = None) -> float:
        """Restore bit-exact post-document state across all layers and runner tape/router state.

        Returns elapsed restore wall time in seconds (CUDA-synchronized when on GPU).
        """
        snap = self._post_doc_snapshot if snapshot is None else snapshot
        if snap is None:
            raise RuntimeError("restore_post_doc() called with no snapshot available")
        self._sync_cuda()
        t0 = time.perf_counter()
        layer_snaps = snap["layer_snapshots"]
        if len(layer_snaps) != len(self.layer_states):
            raise ValueError(f"Snapshot has {len(layer_snaps)} layers != runner's {len(self.layer_states)} layers")
        for st, ls in zip(self.layer_states, layer_snaps):
            if isinstance(st, CF2Cycle2UnifiedLayerState):
                st.restore_post_doc(ls, inv_freq=self._inv_freq)
            else:
                st.restore_post_doc(ls)
                if hasattr(st, "_last_inv_freq") and self._inv_freq is not None:
                    st._last_inv_freq = self._inv_freq
        self._active_reuse_snapshot_bytes = int(snap.get("reuse_snapshot_bytes", 0))

        for name, buf in snap["runner_bufs"].items():
            if buf is None:
                setattr(self, name, None)
            elif isinstance(buf, np.ndarray):
                setattr(self, name, buf.copy())
            elif isinstance(buf, torch.Tensor):
                setattr(self, name, buf.detach().clone())

        sc = snap["runner_scalars"]
        self._local_tok_ids = list(sc["_local_tok_ids"])
        self._last_route_info = dict(sc["_last_route_info"])
        self._loop_call_count = list(sc["_loop_call_count"])
        self._cons_surp_sq_ema = float(sc["_cons_surp_sq_ema"])
        self._cons_attn_sq_ema = float(sc["_cons_attn_sq_ema"])
        self._cons_blend_sq_ema = float(sc["_cons_blend_sq_ema"])
        self._cons_pages_seen = int(sc["_cons_pages_seen"])
        self._is_decode_step = False
        self._current_pos_ids = None
        self._replay_warm_len = None
        self._replay_valid_mask = None
        self._replay_priority_map = None
        self._capture_norm_hidden = False
        self._last_norm_hidden = None
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
            self.verify_strict_byte_invariants(stage="restore_post_doc")
        self._sync_cuda()
        return float(time.perf_counter() - t0)

    @torch.inference_mode()
    def prefill_doc_only(
        self,
        doc_ids: torch.Tensor,
        chunk_size: int = 512,
        *,
        take_snapshot: bool = True,
    ) -> dict[str, Any]:
        """Stage 1 only: query-blind document prefill + `on_doc_end()`, optionally taking a counted reuse snapshot."""
        self.reset_cache()
        if doc_ids.ndim == 1:
            doc_ids = doc_ids.unsqueeze(0)
        doc_len = int(doc_ids.shape[1])

        self._reset_vram_stats()
        t0 = time.perf_counter()
        _ = self._prefill_chunks(
            doc_ids,
            start_pos=0,
            chunk_size=chunk_size,
            need_last_logits=False,
            record_tape=True,
        )
        for st in self.layer_states:
            st.on_doc_end()
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
            self.verify_strict_byte_invariants(stage="doc_end")
        self._prev_last_logit = None
        self._prev_last_hidden = None
        self._sync_cuda()
        doc_prefill_sec = time.perf_counter() - t0

        snap_sec = 0.0
        if take_snapshot:
            t_s0 = time.perf_counter()
            self.snapshot_post_doc(store=True)
            self._sync_cuda()
            snap_sec = time.perf_counter() - t_s0

        peak_vram = self._peak_vram_bytes()
        peak_kv, diag = self._collect_diagnostics()
        live_mem = self.measure_live_memory_bytes()
        return {
            "doc_len": doc_len,
            "doc_prefill_sec": float(doc_prefill_sec),
            "snapshot_sec": float(snap_sec),
            "reuse_snapshot_bytes": int(self._reuse_snapshot_bytes),
            "peak_vram_bytes": int(peak_vram),
            "live_retained_bytes": int(live_mem["live_retained_bytes"]),
            "peak_kv_tokens_per_layer": int(peak_kv),
            "diagnostics": diag,
        }

    @torch.inference_mode()
    def query_from_post_doc(
        self,
        query_ids: torch.Tensor,
        max_new_tokens: int = 64,
        chunk_size: int = 512,
        stop_token_ids: Optional[list[int]] = None,
        *,
        snapshot: Optional[dict[str, Any]] = None,
        restore: bool = True,
    ) -> dict[str, Any]:
        """Stage 2 only: restore counted post-doc snapshot (optional), run query replay + prefill + greedy decode."""
        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        query_len = int(query_ids.shape[1])
        stop_ids = self._default_stop_ids(stop_token_ids)

        self._reset_vram_stats()
        t0 = time.perf_counter()
        restore_sec = self.restore_post_doc(snapshot) if restore else 0.0
        doc_len = int(self.layer_states[0].committed_pos) if self.layer_states else 0
        prompt_len = doc_len + query_len

        if self.cfg.uses_tape_replay and query_len > 0:
            self._run_query_time_tape_replay(query_ids)
        last_logits = self._prefill_chunks(
            query_ids,
            start_pos=doc_len,
            chunk_size=chunk_size,
            need_last_logits=True,
            record_tape=False,
        )
        self._sync_cuda()
        query_ttft_sec = time.perf_counter() - t0

        assert last_logits is not None
        output_ids, decode_sec = self._greedy_decode_from_logits(
            last_logits, start_pos=prompt_len, max_new_tokens=max_new_tokens, stop_ids=stop_ids
        )
        output_text = (
            self.tokenizer.decode(output_ids, skip_special_tokens=True) if self.tokenizer is not None else ""
        )
        peak_vram = self._peak_vram_bytes()
        peak_kv, diag = self._collect_diagnostics()
        live_mem = self.measure_live_memory_bytes()
        return {
            "output_ids": output_ids,
            "output_text": output_text,
            "doc_len": doc_len,
            "query_len": query_len,
            "prompt_len": prompt_len,
            "gen_len": len(output_ids),
            "restore_sec": float(restore_sec),
            "ttft_sec": float(query_ttft_sec),
            "decode_sec": float(decode_sec),
            "peak_vram_bytes": int(peak_vram),
            "reuse_snapshot_bytes": int(live_mem["reuse_snapshot_bytes"]),
            "retained_budget_bytes": int(live_mem["live_retained_bytes"]),
            "live_retained_bytes": int(live_mem["live_retained_bytes"]),
            "kv_and_tape_retained_bytes": int(live_mem["kv_and_tape_retained_bytes"]),
            "router_static_bytes": int(live_mem["router_static_bytes"]),
            "kv_tape_plus_router_bytes": int(live_mem["kv_tape_plus_router_bytes"]),
            "active_read_bytes": int(live_mem["active_read_bytes"]),
            "peak_prefill_kv_bytes": int(live_mem["peak_prefill_kv_bytes"]),
            "peak_kv_tokens_per_layer": int(peak_kv),
            "diagnostics": diag,
            "last_logits": last_logits.detach().cpu(),
        }

    @torch.inference_mode()
    def prefill_doc_then_query(
        self,
        doc_ids: torch.Tensor,
        query_ids: torch.Tensor,
        max_new_tokens: int = 64,
        chunk_size: int = 512,
        stop_token_ids: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """
        Two-stage constant-memory serving protocol:
          1) Prefills & compresses doc_ids BEFORE query_ids are ever seen
             (for snapkv_pooled, compresses strictly at the end of doc_ids).
          2) Prefills query_ids against the compressed state and decodes greedily (T=0).
        """
        self.reset_cache()
        if doc_ids.ndim == 1:
            doc_ids = doc_ids.unsqueeze(0)
        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        doc_len = int(doc_ids.shape[1])
        query_len = int(query_ids.shape[1])
        prompt_len = doc_len + query_len
        stop_ids = self._default_stop_ids(stop_token_ids)

        self._reset_vram_stats()
        t0 = time.perf_counter()

        # Stage 1: Prefill document (strictly query-blind!)
        if self.cfg.method == "attention_matching":
            max_doc = int(self.budget["am_max_doc_tokens"])
            if doc_len > max_doc:
                raise RuntimeError(
                    f"Attention Matching document length {doc_len} exceeds planned am_max_doc_tokens={max_doc}"
                )
            for off in range(0, doc_len, chunk_size):
                end = min(doc_len, off + chunk_size)
                blk_i32 = doc_ids[0, off:end].to(device=self.device, dtype=torch.int32).contiguous()
                if self._am_doc_tape is None:
                    self._am_doc_tape = _compact(blk_i32)
                else:
                    self._am_doc_tape = _compact(torch.cat([self._am_doc_tape, blk_i32], dim=0))
                self.verify_strict_byte_invariants(stage="doc_block")
            doc_last_logits = self._finalize_attention_matching_doc(need_last_logits=(query_len == 0))
        else:
            doc_last_logits = self._prefill_chunks(
                doc_ids,
                start_pos=0,
                chunk_size=chunk_size,
                need_last_logits=(query_len == 0),
                record_tape=True,
            )
        for st in self.layer_states:
            st.on_doc_end()
        if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
            self.verify_strict_byte_invariants(stage="doc_end")
        self._prev_last_logit = None
        self._prev_last_hidden = None

        # Stage 2: Prefill query against compressed document state (+ read-time tape replay if enabled!)
        if query_len > 0:
            if self.cfg.uses_tape_replay:
                self._run_query_time_tape_replay(query_ids)
            last_logits = self._prefill_chunks(
                query_ids,
                start_pos=doc_len,
                chunk_size=chunk_size,
                need_last_logits=True,
                record_tape=False,
            )
        else:
            last_logits = doc_last_logits

        self._sync_cuda()
        ttft_sec = time.perf_counter() - t0

        assert last_logits is not None
        output_ids, decode_sec = self._greedy_decode_from_logits(
            last_logits, start_pos=prompt_len, max_new_tokens=max_new_tokens, stop_ids=stop_ids
        )
        output_text = (
            self.tokenizer.decode(output_ids, skip_special_tokens=True) if self.tokenizer is not None else ""
        )
        peak_vram = self._peak_vram_bytes()
        peak_kv, diag = self._collect_diagnostics()
        live_mem = self.measure_live_memory_bytes()

        return {
            "output_ids": output_ids,
            "output_text": output_text,
            "prompt_len": prompt_len,
            "gen_len": len(output_ids),
            "ttft_sec": float(ttft_sec),
            "decode_sec": float(decode_sec),
            "peak_vram_bytes": int(peak_vram),
            "retained_budget_bytes": int(live_mem["live_retained_bytes"]),
            "live_retained_bytes": int(live_mem["live_retained_bytes"]),
            "active_read_bytes": int(live_mem["active_read_bytes"]),
            "peak_prefill_kv_bytes": int(live_mem["peak_prefill_kv_bytes"]),
            "peak_kv_tokens_per_layer": int(peak_kv),
            "diagnostics": diag,
        }

    @torch.inference_mode()
    def evaluate_perplexity(
        self,
        input_ids: torch.Tensor,
        eval_start: int,
        chunk_size: int = 256,
    ) -> dict[str, Any]:
        """
        Online chunked forward pass across input_ids [0 .. L-1] with online folding active,
        computing exact cross-entropy NLL on targets input_ids[:, eval_start:L] from
        logits[:, eval_start-1:L-1].
        """
        if self.cfg.method == "attention_matching":
            raise ValueError("attention_matching is a doc_then_query compressor and does not support streaming perplexity")
        self.reset_cache()
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        L = int(input_ids.shape[1])
        if eval_start < 1 or eval_start >= L:
            raise ValueError(f"eval_start must be in [1, L-1], got eval_start={eval_start}, L={L}")

        self._reset_vram_stats()
        t0 = time.perf_counter()
        self._is_decode_step = False

        token_nlls: list[float] = []
        ids_cpu = input_ids[0].to("cpu")
        eff_chunk = min(chunk_size, max(64, 4 * int(self.budget["effective_page_size"]))) if self.cfg.is_v2 else chunk_size

        for off in range(0, L - 1, eff_chunk):
            # Process tokens [off .. end) where end <= L - 1 (last token L-1 is only a target)
            end = min(L - 1, off + eff_chunk)
            chunk = input_ids[:, off:end].to(self.device, non_blocking=True)
            q_len = end - off
            pos_1d = torch.arange(off, end, device=self.device, dtype=torch.long)
            self._current_pos_ids = pos_1d

            # Logits at position p predict token at p + 1.
            # We need positions p in [eval_start - 1, L - 2] -> slice within [off, end).
            eval_p0 = max(off, eval_start - 1)
            eval_p1 = end  # exclusive

            if self._has_tape:
                self._append_tape_ids(ids_cpu[off:end].tolist())

            use_v2_proxy = self.cfg.is_v2 and (self._proxy_b2 is not None)
            use_c2_surp = self.cfg.uses_c2_surp and (self._proxy_b2 is not None)
            if self.cfg.is_v2 and use_v2_proxy:
                self._capture_norm_hidden = True
                if eval_p0 < eval_p1:
                    local_s = eval_p0 - off
                    local_e = eval_p1 - off
                    keep_idx = torch.arange(local_s, local_e, device=self.device, dtype=torch.long)
                    out = self._call_model(
                        input_ids=chunk,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=keep_idx,
                    )
                    self._capture_norm_hidden = False
                    logits_eval = out.logits[0].to(torch.float32)
                    targets = ids_cpu[eval_p0 + 1 : eval_p1 + 1].to(self.device, dtype=torch.long)
                    nlls = F.cross_entropy(logits_eval, targets, reduction="none")
                    token_nlls.extend(nlls.cpu().tolist())
                else:
                    _ = self._call_model(
                        input_ids=chunk,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    self._capture_norm_hidden = False
                self._after_v2_chunk_forward(chunk, None)
            elif use_c2_surp:
                self._capture_norm_hidden = True
                for st in self.layer_states:
                    if isinstance(st, CF2Cycle2UnifiedLayerState):
                        st._defer_evict = True
                if eval_p0 < eval_p1:
                    local_s = eval_p0 - off
                    local_e = eval_p1 - off
                    keep_idx = torch.arange(local_s, local_e, device=self.device, dtype=torch.long)
                    out = self._call_model(
                        input_ids=chunk,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=keep_idx,
                    )
                    self._capture_norm_hidden = False
                    logits_eval = out.logits[0].to(torch.float32)
                    targets = ids_cpu[eval_p0 + 1 : eval_p1 + 1].to(self.device, dtype=torch.long)
                    nlls = F.cross_entropy(logits_eval, targets, reduction="none")
                    token_nlls.extend(nlls.cpu().tolist())
                else:
                    _ = self._call_model(
                        input_ids=chunk,
                        position_ids=pos_1d.unsqueeze(0),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    self._capture_norm_hidden = False
                for st in self.layer_states:
                    if isinstance(st, CF2Cycle2UnifiedLayerState):
                        st._defer_evict = False
                self._after_c2_surp_chunk_forward(chunk, off)
            elif self.cfg.is_v2 or self._uses_model_consensus:
                out = self._call_model(
                    input_ids=chunk,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=0,
                )
                if eval_p0 < eval_p1:
                    local_s = eval_p0 - off
                    local_e = eval_p1 - off
                    logits_eval = out.logits[0, local_s:local_e, :].to(torch.float32)
                    targets = ids_cpu[eval_p0 + 1 : eval_p1 + 1].to(self.device, dtype=torch.long)
                    nlls = F.cross_entropy(logits_eval, targets, reduction="none")
                    token_nlls.extend(nlls.cpu().tolist())
                if self.cfg.is_v2:
                    self._after_v2_chunk_forward(chunk, out.logits)
                else:
                    self._after_chunk_forward(chunk, out.logits)
            elif eval_p0 < eval_p1:
                local_s = eval_p0 - off
                local_e = eval_p1 - off
                keep_idx = torch.arange(local_s, local_e, device=self.device, dtype=torch.long)
                out = self._call_model(
                    input_ids=chunk,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=keep_idx,
                )
                logits_eval = out.logits[0].to(torch.float32)  # [n_eval_chunk, vocab]
                targets = ids_cpu[eval_p0 + 1 : eval_p1 + 1].to(self.device, dtype=torch.long)
                nlls = F.cross_entropy(logits_eval, targets, reduction="none")
                token_nlls.extend(nlls.cpu().tolist())
            else:
                self._call_model(
                    input_ids=chunk,
                    position_ids=pos_1d.unsqueeze(0),
                    use_cache=False,
                    logits_to_keep=1,
                )

            # For SnapKV streaming perplexity: compress at eval boundary & periodically to stay within budget
            if self.cfg.method in ("snapkv_pooled", "snapkv_maxpool5"):
                for st in self.layer_states:
                    if isinstance(st, SnapKVPooledLayerState):
                        st.compress_for_eval()
            if self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS:
                self.verify_strict_byte_invariants(stage="ppl_chunk")

        self._current_pos_ids = None
        self._sync_cuda()
        wall_sec = time.perf_counter() - t0

        mean_nll = sum(token_nlls) / float(len(token_nlls))
        ppl = math.exp(min(mean_nll, 80.0))
        peak_vram = self._peak_vram_bytes()
        peak_kv, diag = self._collect_diagnostics()
        live_mem = self.measure_live_memory_bytes()

        return {
            "ppl": float(ppl),
            "mean_nll": float(mean_nll),
            "token_nlls": token_nlls,
            "num_eval_tokens": len(token_nlls),
            "retained_budget_bytes": int(live_mem["live_retained_bytes"]),
            "live_retained_bytes": int(live_mem["live_retained_bytes"]),
            "active_read_bytes": int(live_mem["active_read_bytes"]),
            "peak_prefill_kv_bytes": int(live_mem["peak_prefill_kv_bytes"]),
            "peak_vram_bytes": int(peak_vram),
            "wall_sec": float(wall_sec),
            "diagnostics": diag,
        }
