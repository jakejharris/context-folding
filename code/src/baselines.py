"""Per-layer KV cache engines for Context Folding and all matched-budget baselines.

Implements:
  - FullKVLayerState            ("full_kv")
  - StreamingLLMLayerState      ("streaming_llm": native RoPE positions)
  - StreamingRerotatedLayerState("streaming_rerotated": Xiao et al. ICLR 2024 relative RoPE)
  - H2OOnlineLayerState         ("h2o_online", "h2o_age_norm")
  - SnapKVPooledLayerState      ("snapkv_pooled", "snapkv_maxpool5": canonical max_pool1d k=5)
  - QuestQueryAwareLayerState   ("quest_query_aware": exact min-max boxes + strict active read cap)
  - ContextFoldingLayerState    ("sparse_only", "fold_only", "hybrid_mean", "hybrid_stein",
                                 "hybrid_delta", "hybrid_novel", "token_topk_surprise",
                                 "fixed_grid_ablation", "quest_fixed_block")

Every layer exposes live_retained_bytes(), active_read_bytes(), and peak_live_bytes via
exact runtime tensor/array census (numel() * element_size() + ndarray.nbytes).
"""

from __future__ import annotations

from collections import deque
import math
import types
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import STRICT_PHYSICAL_BYTE_METHODS, FoldPolicyConfig
from .math_core import (
    C2FoldedWardState,
    FoldedBulkState,
    V2FoldedBulkState,
    _is_boltzmann_cfg,
    _split_rope_low_hi_views,
    _v2_band_k2,
    assimilate_evicted_into_state,
    boltzmann_merge_tokens,
    boltzmann_prototype_readout,
    c2_bessel_psi_4band,
    c2_build_joint_features,
    c2_quenched_fw_cumulant,
    c2_ward_bessel_readout,
    c2_ward_fold_tokens,
    c3_select_certified_victims,
    compact_spans_batch,
    compute_dynamic_n_coh,
    dequantize_int8_per_channel,
    fold_page_into_state,
    joint_admit_clauses,
    lse_fuse_attention,
    quantize_int8_per_channel,
    readout_folded_state,
    select_viterbi_clauses_batch,
    v2_fold_tokens,
    v2_plane_bessel_readout,
)
from .quant_rht import (
    dequantize_rht4_unrotated,
    dequantize_sign1_rht,
    pack_lloyd4,
    quantize_rht4,
    quantize_sign1_rht,
    rht_forward,
    rht_inverse,
    rht_val_res_bytes_per_slot_head,
    unpack_lloyd4,
    unpack_sign1_rht,
)
from .turboquant import (
    TurboQuantCapacityError,
    TurboQuantTables,
    encode_keys as tq_encode_keys,
    encode_values as tq_encode_values,
    make_turboquant_tables,
    unpack_codes as tq_unpack_codes,
)


def _obj_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    return 0


def _compact(t: torch.Tensor) -> torch.Tensor:
    """Ensure a retained tensor owns minimal contiguous storage (never holds a view into a larger chunk)."""
    if not t.is_contiguous() or int(t.untyped_storage().nbytes()) > int(t.numel()) * int(t.element_size()):
        return t.contiguous().clone()
    return t


def unique_storage_bytes(objs: Any) -> int:
    """Compute exact unique physical backing-storage bytes across tensors and numpy arrays."""
    seen_storages: set[tuple[str, int, int]] = set()
    seen_arrays: set[int] = set()
    total = 0

    def _visit(x: Any) -> None:
        nonlocal total
        if x is None:
            return
        if isinstance(x, torch.Tensor):
            st = x.untyped_storage()
            nbytes = int(st.nbytes())
            if nbytes <= 0:
                return
            key = (str(x.device), int(st.data_ptr()), nbytes)
            if key not in seen_storages:
                seen_storages.add(key)
                total += nbytes
        elif isinstance(x, np.ndarray):
            base = x.base if isinstance(x.base, np.ndarray) else x
            ptr = int(base.__array_interface__["data"][0])
            nbytes = int(base.nbytes)
            if nbytes > 0 and ptr not in seen_arrays:
                seen_arrays.add(ptr)
                total += nbytes
        elif isinstance(x, (list, tuple)):
            for item in x:
                _visit(item)
        elif hasattr(x, "__dict__"):
            for k, v in vars(x).items():
                if k.startswith("_"):
                    continue
                if isinstance(v, (torch.Tensor, np.ndarray)):
                    _visit(v)

    _visit(objs)
    return total


def collect_strict_storage_objects(
    root_objs: Any,
    *,
    exclude_ids: Optional[set[int]] = None,
) -> list[Any]:
    """Recursively collect ALL owned tensors and numpy arrays including private fields and nested containers.

    Uses identity-based deduplication (`id(x)`) and explicitly skips borrowed framework/config
    objects (`exclude_ids`, `torch.nn.Module`, `FoldPolicyConfig`, modules, functions, types).
    """
    excluded = set(exclude_ids) if exclude_ids else set()
    visited: set[int] = set()
    found: list[Any] = []

    def _walk(x: Any) -> None:
        if x is None:
            return
        oid = id(x)
        if oid in excluded or oid in visited:
            return
        if isinstance(x, (int, float, bool, str, bytes, bytearray, complex, type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
            return
        if isinstance(x, (torch.nn.Module, FoldPolicyConfig)):
            return
        visited.add(oid)

        if isinstance(x, (torch.Tensor, np.ndarray)):
            found.append(x)
            return
        if isinstance(x, dict):
            for k, v in x.items():
                _walk(k)
                _walk(v)
            return
        if isinstance(x, (list, tuple, set, frozenset, deque)):
            for item in x:
                _walk(item)
            return
        if hasattr(x, "__dict__"):
            for v in vars(x).values():
                _walk(v)
        slots = getattr(type(x), "__slots__", None)
        if slots is not None:
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if hasattr(x, sname):
                    _walk(getattr(x, sname))

    _walk(root_objs)
    return found


def _normalize_caller_attention_mask(
    attention_mask: Optional[torch.Tensor],
    *,
    q_len: int,
    past_len: int,
    total_len: int,
    num_kv_heads: int,
    num_q_heads: int,
    device: torch.device,
    pos_all: Optional[torch.Tensor] = None,   # [H_kv, total_len] absolute positions (KeyDiff)
    start_abs: Optional[int] = None,          # contiguous window start position (TurboQuant / AM tail)
) -> Optional[torch.Tensor]:
    """Normalize and align caller-supplied `attention_mask` to additive FP32 `[H_kv, G_m, q_len, total_len]`.

    Supports bool (True=attend, False=-inf) and float additive masks, 2D/3D/4D shapes,
    chunk-local (`M == q_len`), cache-aligned (`M == total_len`), and full-history masks
    (gathered per KV head by `pos_all` for KeyDiff or sliced by `start_abs` for contiguous caches).
    """
    if attention_mask is None:
        return None

    m = attention_mask.to(device=device)
    if m.dtype == torch.bool:
        m = torch.where(m, torch.zeros((), dtype=torch.float32, device=device), torch.full((), float("-inf"), dtype=torch.float32, device=device))
    else:
        m = m.to(torch.float32)

    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)  # [1, 1, Q, M]
    elif m.ndim == 3:
        if int(m.shape[0]) == 1:
            m = m.unsqueeze(1)  # [1, 1, Q, M]
        else:
            m = m.unsqueeze(0)  # [1, H, Q, M]
    elif m.ndim != 4:
        raise ValueError(f"Unsupported attention_mask rank {m.ndim} with shape {tuple(attention_mask.shape)}")

    if int(m.shape[0]) != 1:
        raise ValueError(f"Expected batch=1 attention_mask, got shape {tuple(attention_mask.shape)}")
    if int(m.shape[2]) != q_len:
        if int(m.shape[2]) == 1:
            m = m.expand(1, int(m.shape[1]), q_len, int(m.shape[3]))
        else:
            raise ValueError(f"attention_mask query len {m.shape[2]} != q_len {q_len}")

    H_m = int(m.shape[1])
    M = int(m.shape[3])
    G = num_q_heads // num_kv_heads
    if H_m == 1:
        m_hg = m[0].unsqueeze(0)  # [1, 1, Q, M]
    elif H_m == num_kv_heads:
        m_hg = m[0].unsqueeze(1)  # [H_kv, 1, Q, M]
    elif H_m == num_q_heads:
        m_hg = m[0].view(num_kv_heads, G, q_len, M)  # [H_kv, G, Q, M]
    else:
        raise ValueError(f"attention_mask head dim {H_m} incompatible with H_kv={num_kv_heads}, H_q={num_q_heads}")

    # Align key dimension M -> total_len
    if pos_all is not None:
        max_pos = int(pos_all.max().item()) if pos_all.numel() > 0 else -1
        if M == q_len and past_len > 0 and max_pos >= M:
            # Chunk-local mask: applies to incoming columns [past_len..total_len)
            out = torch.zeros((int(m_hg.shape[0]), int(m_hg.shape[1]), q_len, total_len), dtype=torch.float32, device=device)
            out[..., past_len:] = m_hg
            return out
        if M > max_pos and max_pos >= 0:
            # Full-history (or exact contiguous) mask: gather columns by absolute position per KV head!
            m_exp = m_hg.expand(num_kv_heads, int(m_hg.shape[1]), q_len, M)
            idx = pos_all.to(device=device, dtype=torch.long)[:, None, None, :].expand(
                num_kv_heads, int(m_hg.shape[1]), q_len, total_len
            )
            return torch.gather(m_exp, dim=-1, index=idx)
        if M == total_len:
            return m_hg
        if M == q_len and past_len > 0:
            out = torch.zeros((int(m_hg.shape[0]), int(m_hg.shape[1]), q_len, total_len), dtype=torch.float32, device=device)
            out[..., past_len:] = m_hg
            return out
        raise ValueError(
            f"Incompatible attention_mask key len M={M} for KeyDiff (q_len={q_len}, total_len={total_len}, max_pos={max_pos})"
        )

    # Contiguous cache alignment (TurboQuant / AttentionMatching live tail)
    s_abs = 0 if start_abs is None else int(start_abs)
    if M == q_len and past_len > 0:
        out = torch.zeros((int(m_hg.shape[0]), int(m_hg.shape[1]), q_len, total_len), dtype=torch.float32, device=device)
        out[..., past_len:] = m_hg
        return out
    if M >= s_abs + total_len and (M > total_len or s_abs == 0):
        return m_hg[..., s_abs : s_abs + total_len]
    if M == total_len:
        return m_hg
    raise ValueError(
        f"Incompatible attention_mask key len M={M} (q_len={q_len}, total_len={total_len}, start_abs={s_abs})"
    )


def _causal_chunk_mask(
    q_len: int,
    past_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Additive causal mask [1, 1, q_len, past_len + q_len] (0.0 = attend, -inf = mask).

    Compatible with BOTH HuggingFace eager attention (additive) and PyTorch SDPA!
    """
    if q_len <= 1:
        return None
    kv_len = past_len + q_len
    mask = torch.zeros((q_len, kv_len), device=device, dtype=dtype)
    future = torch.triu(torch.ones((q_len, q_len), device=device, dtype=torch.bool), diagonal=1)
    mask[:, past_len:] = mask[:, past_len:].masked_fill(future, float("-inf"))
    return mask.unsqueeze(0).unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_positions(
    x: torch.Tensor,          # [1, H, L, d_h]
    pos_1d: torch.Tensor,     # [L] int/float
    inv_freq: torch.Tensor,   # [d_h // 2]
) -> torch.Tensor:
    """Apply exact NeoX half-split RoPE at arbitrary logical positions pos_1d."""
    freqs = torch.outer(pos_1d.to(device=x.device, dtype=torch.float32), inv_freq.to(device=x.device, dtype=torch.float32))
    emb = torch.cat((freqs, freqs), dim=-1)  # [L, d_h]
    cos = emb.cos().to(x.dtype)[None, None, :, :]
    sin = emb.sin().to(x.dtype)[None, None, :, :]
    return (x * cos) + (_rotate_half(x) * sin)


def _tiled_exact_attention_and_lse(
    q_rope: torch.Tensor,         # [1, H_q, Q, d_h]
    k_all: torch.Tensor,          # [1, H_kv, C, d_h]
    v_all: torch.Tensor,          # [1, H_kv, C, d_h]
    past_len: int,
    scaling: float,
    *,
    q_tile: int = 128,
    o_fold: Optional[torch.Tensor] = None,     # [H_kv, G, Q, d_h] FP32
    l_fold: Optional[torch.Tensor] = None,     # [H_kv, G, Q] FP32
    proto_k: Optional[torch.Tensor] = None,    # [H_kv, M_eff, d_h] FP32
    proto_v: Optional[torch.Tensor] = None,    # [H_kv, M_eff, d_h] FP32
    proto_bias: Optional[torch.Tensor] = None, # [H_kv, G, Q, M_eff] FP32
    fold_active: bool = False,
    sharp_gate: float = 0.0,
    return_attn_mass: bool = False,
    # Bounded-horizon non-adjacent local attention salience extraction (zero extra GEMM!)
    local_sal_offset: Optional[int] = None,
    local_sal_score: Optional[torch.Tensor] = None,  # [H_kv, L_local] FP32 (updated in-place)
    local_sal_peak: Optional[torch.Tensor] = None,   # [H_kv, L_local] FP32 (updated in-place)
    local_sal_exp: Optional[torch.Tensor] = None,    # [1, L_local] FP32 (updated in-place)
    local_delta_min: int = 2,
    local_delta_max: int = 512,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Exact tiled FP32 GQA/MHA attention with:
      - Optional overflow-safe sharpness-gated LSE fusion (single-vector or Boltzmann prototypes)
      - Optional H2O per-KV-head cumulative attention mass
      - Optional bounded-horizon non-adjacent local attention salience (peak across GQA heads)
    """
    _, H_q, Q, d_h = q_rope.shape
    _, H_kv, C, _ = k_all.shape
    G = H_q // H_kv
    device = q_rope.device
    orig_dtype = q_rope.dtype

    q_g = q_rope[0].view(H_kv, G, Q, d_h).to(torch.float32)
    k_f = k_all[0].to(torch.float32)
    v_f = v_all[0].to(torch.float32)
    k_t = k_f.transpose(1, 2)
    proto_kt = proto_k.transpose(1, 2) if (fold_active and proto_k is not None) else None

    out_chunks = []
    fold_share_acc_t: Optional[torch.Tensor] = None
    attn_mass = torch.zeros((H_kv, C), device=device, dtype=torch.float32) if return_attn_mass else None
    do_local_sal = (
        local_sal_offset is not None
        and local_sal_score is not None
        and local_sal_peak is not None
        and local_sal_exp is not None
        and local_sal_offset < C
    )
    k_local_idx = torch.arange(local_sal_offset, C, device=device) if do_local_sal else None

    for q0 in range(0, Q, q_tile):
        q1 = min(Q, q0 + q_tile)
        qt = q1 - q0
        q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
        logits = torch.bmm(q_blk, k_t).view(H_kv, G, qt, C) * float(scaling)

        if Q > 1:
            q_idx = torch.arange(q0, q1, device=device) + past_len
            k_idx = torch.arange(C, device=device)
            future = k_idx.unsqueeze(0) > q_idx.unsqueeze(1)
            logits = logits.masked_fill(future[None, None, :, :], float("-inf"))

        mx_ex = logits.max(dim=-1).values
        exp_scores = torch.exp(logits - mx_ex.unsqueeze(-1))
        den_ex = exp_scores.sum(dim=-1)

        # Pure-integer check (zero GPU->CPU sync!) for whether any (q, k_local) falls in [delta_min, delta_max]
        tile_has_local_band = (
            do_local_sal
            and local_sal_offset is not None
            and ((past_len + q1 - 1) - local_sal_offset >= int(local_delta_min))
            and ((past_len + q0) - (C - 1) <= int(local_delta_max))
        )

        probs = None
        if attn_mass is not None or tile_has_local_band:
            probs = exp_scores / den_ex.unsqueeze(-1).clamp(min=1e-30)

        if attn_mass is not None and probs is not None:
            attn_mass.add_(probs.mean(dim=1).sum(dim=1))

        if tile_has_local_band and probs is not None and k_local_idx is not None:
            assert local_sal_offset is not None
            assert local_sal_score is not None and local_sal_peak is not None and local_sal_exp is not None
            # Exact causal offset Delta = (past_len + q_pos) - k_col for local_k columns [local_sal_offset .. C)
            q_col = torch.arange(q0, q1, device=device) + past_len  # [qt]
            delta = q_col.unsqueeze(1) - k_local_idx.unsqueeze(0)   # [qt, L_local]
            valid_band = (delta >= int(local_delta_min)) & (delta <= int(local_delta_max))
            # Peak across GQA query group G so specialized retrieval/induction heads are NEVER diluted!
            p_loc_max_g = probs[:, :, :, local_sal_offset:].max(dim=1).values  # [H_kv, qt, L_local]
            p_band = p_loc_max_g * valid_band.unsqueeze(0).to(torch.float32)
            local_sal_score.add_(p_band.sum(dim=1))
            torch.maximum(local_sal_peak, p_band.max(dim=1).values, out=local_sal_peak)
            local_sal_exp.add_(valid_band.sum(dim=0, keepdim=True).to(torch.float32))

        acc_ex = torch.bmm(exp_scores.reshape(H_kv, G * qt, C), v_f).view(H_kv, G, qt, d_h)

        if fold_active and proto_kt is not None and proto_v is not None and proto_bias is not None:
            M_eff = proto_v.shape[1]
            p_logits = (
                torch.bmm(q_blk, proto_kt).view(H_kv, G, qt, M_eff) * float(scaling)
                + proto_bias[:, :, q0:q1, :]
            )
            sg = min(max(float(sharp_gate), 0.0), 0.99)
            if sg > 0.0:
                g_sharp = (1.0 - sg / den_ex.clamp(min=1.0)).clamp(min=1.0 - sg, max=1.0)
                p_logits = p_logits + torch.log(g_sharp).unsqueeze(-1)

            mx_p = p_logits.max(dim=-1).values
            valid_p = torch.isfinite(mx_p)
            safe_mx_p = torch.where(valid_p, mx_p, torch.zeros_like(mx_p))
            exp_p = torch.where(
                valid_p.unsqueeze(-1),
                torch.exp((p_logits - safe_mx_p.unsqueeze(-1)).clamp(max=0.0)),
                torch.zeros_like(p_logits),
            )
            den_p = exp_p.sum(dim=-1)
            acc_p = torch.bmm(exp_p.reshape(H_kv, G * qt, M_eff), proto_v).view(H_kv, G, qt, d_h)

            m_star = torch.where(valid_p, torch.maximum(mx_ex, mx_p), mx_ex)
            w_ex = torch.exp(mx_ex - m_star)
            w_p = torch.where(valid_p, torch.exp((mx_p - m_star).clamp(max=0.0)), torch.zeros_like(mx_ex))
            denom = w_ex * den_ex + w_p * den_p
            out_blk = (w_ex.unsqueeze(-1) * acc_ex + w_p.unsqueeze(-1) * acc_p) / denom.unsqueeze(-1).clamp(min=1e-30)
            f_term = ((w_p * den_p) / denom.clamp(min=1e-30)).mean() * float(qt)
            fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)
        elif fold_active and o_fold is not None and l_fold is not None:
            out_blk, f_share_t = lse_fuse_attention(
                acc_ex,
                mx_ex,
                den_ex,
                o_fold[:, :, q0:q1, :],
                l_fold[:, :, q0:q1],
                True,
                sharp_gate=sharp_gate,
                return_tensor=True,
            )
            assert isinstance(f_share_t, torch.Tensor)
            f_term = f_share_t * float(qt)
            fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)
        else:
            out_blk = acc_ex / den_ex.unsqueeze(-1).clamp(min=1e-30)

        out_chunks.append(out_blk)

    out_full = torch.cat(out_chunks, dim=2)
    out_hf = out_full.reshape(H_q, Q, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)
    return out_hf, fold_share_acc_t, attn_mass


def _update_local_salience_prefold(
    q_rope: torch.Tensor,         # [1, H_q, Q, d_h]
    k_all: torch.Tensor,          # [1, H_kv, C, d_h]
    past_len: int,
    scaling: float,
    local_sal_offset: int,
    local_sal_score: torch.Tensor,
    local_sal_peak: torch.Tensor,
    local_sal_exp: torch.Tensor,
    local_delta_min: int,
    local_delta_max: int,
    q_tile: int = 128,
) -> None:
    """Detached pre-fold salience accumulator (does NOT touch sdpa_fn output -> preserves 0-ULP parity!)."""
    _, H_q, Q, d_h = q_rope.shape
    _, H_kv, C, _ = k_all.shape
    if local_sal_offset >= C:
        return
    G = H_q // H_kv
    device = q_rope.device
    q_g = q_rope[0].view(H_kv, G, Q, d_h).to(torch.float32)
    k_t = k_all[0].to(torch.float32).transpose(1, 2)
    k_local_idx = torch.arange(local_sal_offset, C, device=device)

    for q0 in range(0, Q, q_tile):
        q1 = min(Q, q0 + q_tile)
        qt = q1 - q0
        # Pure-integer band overlap check (zero GPU->CPU sync!)
        if ((past_len + q1 - 1) - local_sal_offset < int(local_delta_min)) or (
            (past_len + q0) - (C - 1) > int(local_delta_max)
        ):
            continue
        q_col = torch.arange(q0, q1, device=device) + past_len
        delta = q_col.unsqueeze(1) - k_local_idx.unsqueeze(0)
        valid_band = (delta >= int(local_delta_min)) & (delta <= int(local_delta_max))
        q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
        logits = torch.bmm(q_blk, k_t).view(H_kv, G, qt, C) * float(scaling)
        if Q > 1:
            k_idx = torch.arange(C, device=device)
            future = k_idx.unsqueeze(0) > q_col.unsqueeze(1)
            logits = logits.masked_fill(future[None, None, :, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        p_loc_max_g = probs[:, :, :, local_sal_offset:].max(dim=1).values
        p_band = p_loc_max_g * valid_band.unsqueeze(0).to(torch.float32)
        local_sal_score.add_(p_band.sum(dim=1))
        torch.maximum(local_sal_peak, p_band.max(dim=1).values, out=local_sal_peak)
        local_sal_exp.add_(valid_band.sum(dim=0, keepdim=True).to(torch.float32))


class BaseLayerKVState:
    """Common base for all per-layer KV cache / folding policies with exact live byte census."""

    def __init__(
        self,
        layer_idx: int,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        cfg: FoldPolicyConfig,
        budget: dict[str, Any],
    ) -> None:
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim
        self.cfg = cfg
        self.budget = budget

        self.committed_pos = 0
        self.peak_kv_tokens = 0
        self.peak_live_bytes = 0
        self.last_active_read_bytes = 0
        self.pages_folded = 0
        self.compactions = 0
        self.fold_weight_sum = 0.0
        self.fold_weight_sum_t: Optional[torch.Tensor] = None
        self.fold_weight_steps = 0

    def reset(self) -> None:
        self.committed_pos = 0
        self.peak_kv_tokens = 0
        self.peak_live_bytes = 0
        self.last_active_read_bytes = 0
        self.pages_folded = 0
        self.compactions = 0
        self.fold_weight_sum = 0.0
        self.fold_weight_sum_t = None
        self.fold_weight_steps = 0

    def get_fold_weight_sum(self) -> float:
        if self.fold_weight_sum_t is not None:
            return self.fold_weight_sum + float(self.fold_weight_sum_t.item())
        return self.fold_weight_sum

    def flush_fold_weight_accumulator(self) -> None:
        """Fold transient GPU scalar accumulator into Python float and release tensor at diagnostics boundaries."""
        if self.fold_weight_sum_t is not None:
            self.fold_weight_sum += float(self.fold_weight_sum_t.item())
            self.fold_weight_sum_t = None

    def flush_diagnostic_accumulators(self) -> None:
        """Flush all deferred on-device diagnostic scalar accumulators to host Python scalars."""
        self.flush_fold_weight_accumulator()

    def on_doc_end(self) -> None:
        pass

    def live_retained_bytes(self) -> int:
        raise NotImplementedError

    def retained_storage_objects(self) -> list[Any]:
        """Collect all retained tensors and numpy arrays owned by this layer state."""
        objs: list[Any] = []
        for k, v in vars(self).items():
            if k.startswith("_") or k == "fold_weight_sum_t":
                continue
            if isinstance(v, (torch.Tensor, np.ndarray)):
                objs.append(v)
            elif k == "bulk_state" and v is not None:
                objs.append(v)
        return objs

    def live_unique_storage_bytes(self) -> int:
        """Exact physical backing-storage bytes across all retained tensors/arrays in this layer."""
        return unique_storage_bytes(self.retained_storage_objects())

    def active_read_bytes(self) -> int:
        """Bytes of KV + state actively read during the most recent attention step."""
        return self.last_active_read_bytes if self.last_active_read_bytes > 0 else self.live_retained_bytes()

    def _record_peak_live(self) -> None:
        cur = self.live_retained_bytes()
        if cur > self.peak_live_bytes:
            self.peak_live_bytes = cur

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError


# ==============================================================================
# 1. Full KV Oracle ("full_kv") — 0-ULP Stock Parity
# ==============================================================================


class FullKVLayerState(BaseLayerKVState):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None

    def reset(self) -> None:
        super().reset()
        self.k_cache = None
        self.v_cache = None

    def live_retained_bytes(self) -> int:
        return _obj_bytes(self.k_cache) + _obj_bytes(self.v_cache)

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        past_len = 0 if self.k_cache is None else self.k_cache.shape[2]
        if self.k_cache is None:
            self.k_cache = k_rope
            self.v_cache = v
        else:
            self.k_cache = torch.cat([self.k_cache, k_rope], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)

        total_len = self.k_cache.shape[2]
        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self.last_active_read_bytes = self.live_retained_bytes()
        self._record_peak_live()

        if past_len == 0:
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, self.k_cache, self.v_cache, attention_mask, dropout=0.0, scaling=scaling
            )
            return attn_out

        mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
        attn_out, _ = sdpa_fn(
            attn_module, q_rope, self.k_cache, self.v_cache, mask, dropout=0.0, scaling=scaling, is_causal=False
        )
        return attn_out


# ==============================================================================
# 2A. StreamingLLM Native-RoPE ("streaming_llm")
# ==============================================================================


class StreamingLLMLayerState(BaseLayerKVState):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None

    def reset(self) -> None:
        super().reset()
        self.k_cache = None
        self.v_cache = None

    def live_retained_bytes(self) -> int:
        return _obj_bytes(self.k_cache) + _obj_bytes(self.v_cache)

    def _evict_if_needed(self) -> None:
        if self.k_cache is None or self.v_cache is None:
            return
        max_cap = self.n_sink + self.eff_window
        if self.k_cache.shape[2] <= max_cap:
            return
        if self.n_sink > 0 and self.eff_window > 0:
            self.k_cache = torch.cat(
                [self.k_cache[:, :, : self.n_sink, :], self.k_cache[:, :, -self.eff_window :, :]], dim=2
            ).contiguous()
            self.v_cache = torch.cat(
                [self.v_cache[:, :, : self.n_sink, :], self.v_cache[:, :, -self.eff_window :, :]], dim=2
            ).contiguous()
        elif self.eff_window > 0:
            self.k_cache = _compact(self.k_cache[:, :, -self.eff_window :, :])
            self.v_cache = _compact(self.v_cache[:, :, -self.eff_window :, :])
        else:
            self.k_cache = _compact(self.k_cache[:, :, : self.n_sink, :])
            self.v_cache = _compact(self.v_cache[:, :, : self.n_sink, :])

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        past_len = 0 if self.k_cache is None else self.k_cache.shape[2]
        if self.k_cache is None:
            self.k_cache = k_rope
            self.v_cache = v
        else:
            self.k_cache = torch.cat([self.k_cache, k_rope], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)

        total_len = self.k_cache.shape[2]
        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self._record_peak_live()

        if past_len == 0:
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, self.k_cache, self.v_cache, attention_mask, dropout=0.0, scaling=scaling
            )
        else:
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, self.k_cache, self.v_cache, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        self._evict_if_needed()
        self.last_active_read_bytes = self.live_retained_bytes()
        return attn_out


# ==============================================================================
# 2B. Canonical StreamingLLM Relative Re-Rotated RoPE ("streaming_rerotated")
# ==============================================================================


class StreamingRerotatedLayerState(BaseLayerKVState):
    """Canonical Xiao et al. (ICLR 2024) StreamingLLM: caches pre-RoPE K + V and applies
    consecutive relative RoPE positions [0 .. cache_len - 1] on every step."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.k_pre_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None

    def reset(self) -> None:
        super().reset()
        self.k_pre_cache = None
        self.v_cache = None

    def live_retained_bytes(self) -> int:
        return _obj_bytes(self.k_pre_cache) + _obj_bytes(self.v_cache)

    def _evict_if_needed(self) -> None:
        if self.k_pre_cache is None or self.v_cache is None:
            return
        max_cap = self.n_sink + self.eff_window
        if self.k_pre_cache.shape[2] <= max_cap:
            return
        if self.n_sink > 0 and self.eff_window > 0:
            self.k_pre_cache = torch.cat(
                [self.k_pre_cache[:, :, : self.n_sink, :], self.k_pre_cache[:, :, -self.eff_window :, :]], dim=2
            ).contiguous()
            self.v_cache = torch.cat(
                [self.v_cache[:, :, : self.n_sink, :], self.v_cache[:, :, -self.eff_window :, :]], dim=2
            ).contiguous()
        elif self.eff_window > 0:
            self.k_pre_cache = _compact(self.k_pre_cache[:, :, -self.eff_window :, :])
            self.v_cache = _compact(self.v_cache[:, :, -self.eff_window :, :])
        else:
            self.k_pre_cache = _compact(self.k_pre_cache[:, :, : self.n_sink, :])
            self.v_cache = _compact(self.v_cache[:, :, : self.n_sink, :])

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert q_pre is not None and k_pre is not None
        q_len = q_pre.shape[2]
        past_len = 0 if self.k_pre_cache is None else self.k_pre_cache.shape[2]
        if self.k_pre_cache is None:
            self.k_pre_cache = k_pre
            self.v_cache = v
        else:
            self.k_pre_cache = torch.cat([self.k_pre_cache, k_pre], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)

        total_len = self.k_pre_cache.shape[2]
        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self._record_peak_live()

        if past_len == 0:
            # First chunk: positions [0..q_len-1] match original RoPE -> 0-ULP parity
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, self.v_cache, attention_mask, dropout=0.0, scaling=scaling
            )
        else:
            assert inv_freq is not None, "inv_freq required for streaming_rerotated"
            device = q_pre.device
            k_pos = torch.arange(0, total_len, device=device, dtype=torch.long)
            q_pos = torch.arange(past_len, total_len, device=device, dtype=torch.long)
            k_rot = _apply_rope_positions(self.k_pre_cache, k_pos, inv_freq)
            q_rot = _apply_rope_positions(q_pre, q_pos, inv_freq)
            mask = _causal_chunk_mask(q_len, past_len, device, q_rot.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rot, k_rot, self.v_cache, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        self._evict_if_needed()
        self.last_active_read_bytes = self.live_retained_bytes()
        return attn_out


# ==============================================================================
# 3. H2O Online ("h2o_online") & Age-Normalized H2O ("h2o_age_norm")
# ==============================================================================


class H2OOnlineLayerState(BaseLayerKVState):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.hh_cap = int(self.budget["effective_sparse_cap"])
        self.age_norm = self.cfg.method == "h2o_age_norm"
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.cum_score: Optional[torch.Tensor] = None       # [H_kv, C] FP32
        self.exposure_steps: Optional[torch.Tensor] = None  # [H_kv, C] int32 (only for h2o_age_norm)

    def reset(self) -> None:
        super().reset()
        self.k_cache = None
        self.v_cache = None
        self.cum_score = None
        self.exposure_steps = None

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.k_cache)
            + _obj_bytes(self.v_cache)
            + _obj_bytes(self.cum_score)
            + _obj_bytes(self.exposure_steps)
        )

    def _evict_if_needed(self) -> None:
        if self.k_cache is None or self.v_cache is None or self.cum_score is None:
            return
        total_len = self.k_cache.shape[2]
        max_cap = self.n_sink + self.hh_cap + self.eff_window
        if total_len <= max_cap:
            return

        mid_start = self.n_sink
        mid_end = total_len - self.eff_window
        mid_len = mid_end - mid_start
        if mid_len <= self.hh_cap:
            return

        H_kv = self.num_kv_heads
        d_h = self.head_dim
        if self.hh_cap > 0:
            mid_scores = self.cum_score[:, mid_start:mid_end]
            if self.age_norm and self.exposure_steps is not None:
                mid_exp = self.exposure_steps[:, mid_start:mid_end].to(torch.float32).clamp(min=1.0)
                rank_scores = mid_scores / mid_exp
            else:
                rank_scores = mid_scores

            topk_idx = torch.topk(rank_scores, k=self.hh_cap, dim=-1, largest=True, sorted=False).indices
            topk_idx, _ = torch.sort(topk_idx, dim=-1)
            abs_idx = topk_idx + mid_start
            gather_idx = abs_idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, self.hh_cap, d_h)
            mid_k = torch.gather(self.k_cache, 2, gather_idx)
            mid_v = torch.gather(self.v_cache, 2, gather_idx)
            mid_s = torch.gather(self.cum_score, 1, abs_idx)
            mid_e = (
                torch.gather(self.exposure_steps, 1, abs_idx)
                if (self.age_norm and self.exposure_steps is not None)
                else None
            )
        else:
            mid_k = self.k_cache[:, :, :0, :]
            mid_v = self.v_cache[:, :, :0, :]
            mid_s = self.cum_score[:, :0]
            mid_e = self.exposure_steps[:, :0] if self.exposure_steps is not None else None

        parts_k, parts_v, parts_s, parts_e = [], [], [], []
        if self.n_sink > 0:
            parts_k.append(self.k_cache[:, :, : self.n_sink, :])
            parts_v.append(self.v_cache[:, :, : self.n_sink, :])
            parts_s.append(self.cum_score[:, : self.n_sink])
            if self.exposure_steps is not None:
                parts_e.append(self.exposure_steps[:, : self.n_sink])
        if self.hh_cap > 0:
            parts_k.append(mid_k)
            parts_v.append(mid_v)
            parts_s.append(mid_s)
            if mid_e is not None:
                parts_e.append(mid_e)
        if self.eff_window > 0:
            parts_k.append(self.k_cache[:, :, mid_end:, :])
            parts_v.append(self.v_cache[:, :, mid_end:, :])
            parts_s.append(self.cum_score[:, mid_end:])
            if self.exposure_steps is not None:
                parts_e.append(self.exposure_steps[:, mid_end:])

        self.k_cache = torch.cat(parts_k, dim=2).contiguous()
        self.v_cache = torch.cat(parts_v, dim=2).contiguous()
        self.cum_score = torch.cat(parts_s, dim=1).contiguous()
        if self.exposure_steps is not None:
            self.exposure_steps = torch.cat(parts_e, dim=1).contiguous()
        self.compactions += 1

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        past_len = 0 if self.k_cache is None else self.k_cache.shape[2]
        device = q_rope.device
        zeros_new = torch.zeros((self.num_kv_heads, q_len), device=device, dtype=torch.float32)

        if self.k_cache is None:
            self.k_cache = k_rope
            self.v_cache = v
            self.cum_score = zeros_new
            if self.age_norm:
                self.exposure_steps = torch.zeros((self.num_kv_heads, q_len), device=device, dtype=torch.int32)
        else:
            self.k_cache = torch.cat([self.k_cache, k_rope], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)
            self.cum_score = torch.cat([self.cum_score, zeros_new], dim=1)
            if self.age_norm and self.exposure_steps is not None:
                self.exposure_steps = torch.cat(
                    [self.exposure_steps, torch.zeros((self.num_kv_heads, q_len), device=device, dtype=torch.int32)],
                    dim=1,
                )

        total_len = self.k_cache.shape[2]
        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self._record_peak_live()

        attn_out, _, attn_mass = _tiled_exact_attention_and_lse(
            q_rope, self.k_cache, self.v_cache, past_len=past_len, scaling=scaling, return_attn_mass=True
        )
        assert attn_mass is not None and self.cum_score is not None
        self.cum_score.add_(attn_mass)

        if self.age_norm and self.exposure_steps is not None:
            # Exact causal query count observing each slot: past slots observed by all q_len queries,
            # new slot j in [0..q_len-1] observed by (q_len - j) queries.
            if past_len > 0:
                self.exposure_steps[:, :past_len].add_(q_len)
            new_exp = torch.arange(q_len, 0, -1, device=device, dtype=torch.int32).unsqueeze(0)
            self.exposure_steps[:, past_len:].add_(new_exp)

        self._evict_if_needed()
        self.last_active_read_bytes = self.live_retained_bytes()
        return attn_out


class KVMergerCosineLayerState(H2OOnlineLayerState):
    """Training-free KV-cache merging baseline (KVMerger, Wang et al. 2024, arXiv:2407.08454).

    Uses the exact same heavy-hitter pivotal selection and exact same persistent tensor budget
    as `h2o_online` (k_cache, v_cache, cum_score; zero extra metadata bytes). Instead of
    dropping evicted middle tokens, merges each evicted token whose post-RoPE key cosine
    similarity to its nearest pivotal anchor meets `merge_cos_thresh` (0.5) using Gaussian-
    kernel convex weights w_e = exp(-||k_e - k_p||^2 / (2 * sigma^2)) with pivot self-weight 1.
    No Boltzmann log(n) mass bias, no RoPE Bessel attenuation, and no cross-layer atomic spans.
    """

    MERGE_COS_THRESH: float = 0.5

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.age_norm = False
        self.merged_tokens_total: int = 0

    def reset(self) -> None:
        super().reset()
        self.merged_tokens_total = 0

    def _evict_if_needed(self) -> None:
        if self.k_cache is None or self.v_cache is None or self.cum_score is None:
            return
        total_len = self.k_cache.shape[2]
        max_cap = self.n_sink + self.hh_cap + self.eff_window
        if total_len <= max_cap:
            return

        mid_start = self.n_sink
        mid_end = total_len - self.eff_window
        mid_len = mid_end - mid_start
        if mid_len <= self.hh_cap:
            return

        H_kv = self.num_kv_heads
        d_h = self.head_dim
        if self.hh_cap > 0:
            mid_scores = self.cum_score[:, mid_start:mid_end]  # [H_kv, mid_len]
            # Partition middle tokens into top-hh_cap pivotal anchors and (mid_len - hh_cap) evicted tokens
            order = torch.argsort(mid_scores, dim=-1, descending=True)
            piv_local = torch.sort(order[:, : self.hh_cap], dim=-1).values          # [H_kv, hh_cap]
            ev_local = order[:, self.hh_cap :]                                       # [H_kv, n_ev]
            n_ev = ev_local.shape[1]

            piv_abs = piv_local + mid_start
            ev_abs = ev_local + mid_start
            piv_g = piv_abs.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, self.hh_cap, d_h)
            ev_g = ev_abs.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, n_ev, d_h)

            piv_k = torch.gather(self.k_cache, 2, piv_g).squeeze(0).to(torch.float32)  # [H_kv, hh_cap, d_h]
            piv_v = torch.gather(self.v_cache, 2, piv_g).squeeze(0).to(torch.float32)
            ev_k = torch.gather(self.k_cache, 2, ev_g).squeeze(0).to(torch.float32)    # [H_kv, n_ev, d_h]
            ev_v = torch.gather(self.v_cache, 2, ev_g).squeeze(0).to(torch.float32)
            mid_s = torch.gather(self.cum_score, 1, piv_abs)

            if n_ev > 0:
                piv_k_norm = F.normalize(piv_k, dim=-1, eps=1e-6)
                ev_k_norm = F.normalize(ev_k, dim=-1, eps=1e-6)
                sim = torch.bmm(ev_k_norm, piv_k_norm.transpose(1, 2))               # [H_kv, n_ev, hh_cap]
                best_sim, best_piv = sim.max(dim=-1)                                 # [H_kv, n_ev]

                matched_piv_k = torch.gather(
                    piv_k, 1, best_piv.unsqueeze(-1).expand(H_kv, n_ev, d_h)
                )
                sq_dist = ((ev_k - matched_piv_k) ** 2).sum(dim=-1)                  # [H_kv, n_ev]
                valid = best_sim >= self.MERGE_COS_THRESH                            # [H_kv, n_ev]
                # Adaptive per-head Gaussian kernel bandwidth (mean squared distance of valid pairs)
                valid_f = valid.to(torch.float32)
                n_valid = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                sigma_sq = ((sq_dist * valid_f).sum(dim=-1, keepdim=True) / n_valid).clamp(min=1e-4)
                g_w = torch.exp(-sq_dist / (2.0 * sigma_sq)) * valid_f               # [H_kv, n_ev]

                w_sum = torch.ones((H_kv, self.hh_cap), device=piv_k.device, dtype=torch.float32)
                w_sum.scatter_add_(1, best_piv, g_w)

                idx_exp = best_piv.unsqueeze(-1).expand(H_kv, n_ev, d_h)
                k_acc = piv_k.clone()
                v_acc = piv_v.clone()
                k_acc.scatter_add_(1, idx_exp, ev_k * g_w.unsqueeze(-1))
                v_acc.scatter_add_(1, idx_exp, ev_v * g_w.unsqueeze(-1))

                inv_w = (1.0 / w_sum).unsqueeze(-1)
                mid_k = (k_acc * inv_w).to(self.k_cache.dtype).unsqueeze(0)
                mid_v = (v_acc * inv_w).to(self.v_cache.dtype).unsqueeze(0)
                self.merged_tokens_total += int(valid.sum().item())
            else:
                mid_k = piv_k.to(self.k_cache.dtype).unsqueeze(0)
                mid_v = piv_v.to(self.v_cache.dtype).unsqueeze(0)
        else:
            mid_k = self.k_cache[:, :, :0, :]
            mid_v = self.v_cache[:, :, :0, :]
            mid_s = self.cum_score[:, :0]

        parts_k, parts_v, parts_s = [], [], []
        if self.n_sink > 0:
            parts_k.append(self.k_cache[:, :, : self.n_sink, :])
            parts_v.append(self.v_cache[:, :, : self.n_sink, :])
            parts_s.append(self.cum_score[:, : self.n_sink])
        if self.hh_cap > 0:
            parts_k.append(mid_k)
            parts_v.append(mid_v)
            parts_s.append(mid_s)
        if self.eff_window > 0:
            parts_k.append(self.k_cache[:, :, mid_end:, :])
            parts_v.append(self.v_cache[:, :, mid_end:, :])
            parts_s.append(self.cum_score[:, mid_end:])

        self.k_cache = torch.cat(parts_k, dim=2).contiguous()
        self.v_cache = torch.cat(parts_v, dim=2).contiguous()
        self.cum_score = torch.cat(parts_s, dim=1).contiguous()
        self.compactions += 1


class D2OMergeLayerState(H2OOnlineLayerState):
    """Strict-byte reimplementation of D2O (Wan et al. 2024, arXiv:2406.13035).

    Uses the exact same heavy-hitter pivotal selection and persistent tensor byte budget
    as `h2o_online` (k_cache, v_cache, cum_score; zero extra metadata bytes). Instead of
    dropping evicted middle tokens, merges each evicted token whose post-RoPE key cosine
    similarity to its nearest retained anchor exceeds `MERGE_COS_THRESH` (0.5) using
    D2O's exponential similarity weighting w_e = exp(cos_sim(k_e, k_p)) into both K and V
    (EMA convex update without Boltzmann log(n) multiplicity or RoPE Bessel cumulants).
    """

    MERGE_COS_THRESH: float = 0.5

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.age_norm = False
        self.merged_tokens_total: int = 0

    def reset(self) -> None:
        super().reset()
        self.merged_tokens_total = 0

    def _evict_if_needed(self) -> None:
        if self.k_cache is None or self.v_cache is None or self.cum_score is None:
            return
        total_len = self.k_cache.shape[2]
        max_cap = self.n_sink + self.hh_cap + self.eff_window
        if total_len <= max_cap:
            return

        mid_start = self.n_sink
        mid_end = total_len - self.eff_window
        mid_len = mid_end - mid_start
        if mid_len <= self.hh_cap:
            return

        H_kv = self.num_kv_heads
        d_h = self.head_dim
        if self.hh_cap > 0:
            mid_scores = self.cum_score[:, mid_start:mid_end]
            order = torch.argsort(mid_scores, dim=-1, descending=True)
            piv_local = torch.sort(order[:, : self.hh_cap], dim=-1).values
            ev_local = order[:, self.hh_cap :]
            n_ev = ev_local.shape[1]

            piv_abs = piv_local + mid_start
            ev_abs = ev_local + mid_start
            piv_g = piv_abs.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, self.hh_cap, d_h)
            ev_g = ev_abs.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, n_ev, d_h)

            piv_k = torch.gather(self.k_cache, 2, piv_g).squeeze(0).to(torch.float32)
            piv_v = torch.gather(self.v_cache, 2, piv_g).squeeze(0).to(torch.float32)
            ev_k = torch.gather(self.k_cache, 2, ev_g).squeeze(0).to(torch.float32)
            ev_v = torch.gather(self.v_cache, 2, ev_g).squeeze(0).to(torch.float32)
            mid_s = torch.gather(self.cum_score, 1, piv_abs)

            if n_ev > 0:
                piv_k_norm = F.normalize(piv_k, dim=-1, eps=1e-6)
                ev_k_norm = F.normalize(ev_k, dim=-1, eps=1e-6)
                sim = torch.bmm(ev_k_norm, piv_k_norm.transpose(1, 2))  # [H_kv, n_ev, hh_cap]
                best_sim, best_piv = sim.max(dim=-1)                    # [H_kv, n_ev]

                valid = best_sim >= self.MERGE_COS_THRESH
                # D2O exponential cosine similarity weighting (anchor self-weight = exp(1.0))
                w_ev = torch.exp(best_sim.clamp(-1.0, 1.0)) * valid.to(torch.float32)
                w_self = math.e
                w_sum = torch.full((H_kv, self.hh_cap), w_self, device=piv_k.device, dtype=torch.float32)
                w_sum.scatter_add_(1, best_piv, w_ev)

                idx_exp = best_piv.unsqueeze(-1).expand(H_kv, n_ev, d_h)
                k_acc = piv_k * w_self
                v_acc = piv_v * w_self
                k_acc.scatter_add_(1, idx_exp, ev_k * w_ev.unsqueeze(-1))
                v_acc.scatter_add_(1, idx_exp, ev_v * w_ev.unsqueeze(-1))

                inv_w = (1.0 / w_sum).unsqueeze(-1)
                mid_k = (k_acc * inv_w).to(self.k_cache.dtype).unsqueeze(0)
                mid_v = (v_acc * inv_w).to(self.v_cache.dtype).unsqueeze(0)
                self.merged_tokens_total += int(valid.sum().item())
            else:
                mid_k = piv_k.to(self.k_cache.dtype).unsqueeze(0)
                mid_v = piv_v.to(self.v_cache.dtype).unsqueeze(0)
        else:
            mid_k = self.k_cache[:, :, :0, :]
            mid_v = self.v_cache[:, :, :0, :]
            mid_s = self.cum_score[:, :0]

        parts_k, parts_v, parts_s = [], [], []
        if self.n_sink > 0:
            parts_k.append(self.k_cache[:, :, : self.n_sink, :])
            parts_v.append(self.v_cache[:, :, : self.n_sink, :])
            parts_s.append(self.cum_score[:, : self.n_sink])
        if self.hh_cap > 0:
            parts_k.append(mid_k)
            parts_v.append(mid_v)
            parts_s.append(mid_s)
        if self.eff_window > 0:
            parts_k.append(self.k_cache[:, :, mid_end:, :])
            parts_v.append(self.v_cache[:, :, mid_end:, :])
            parts_s.append(self.cum_score[:, mid_end:])

        self.k_cache = torch.cat(parts_k, dim=2).contiguous()
        self.v_cache = torch.cat(parts_v, dim=2).contiguous()
        self.cum_score = torch.cat(parts_s, dim=1).contiguous()
        self.compactions += 1


def _pack_u2_4(q: torch.Tensor) -> torch.Tensor:
    """Pack 4 unsigned 2-bit integers along last dim [..., N, 4] -> [..., N] uint8."""
    q = q.to(torch.uint8)
    return (q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)).contiguous()


def _unpack_u2_4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [..., N] -> [..., N, 4] float32 in {0, 1, 2, 3}."""
    p = packed.to(torch.int16)
    return torch.stack((p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3), dim=-1).to(torch.float32)


def _kivi_quant_block(
    k_blk: torch.Tensor,  # [H_kv, T, d_h], T % 4 == 0
    v_blk: torch.Tensor,  # [H_kv, T, d_h], d_h % 4 == 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 2-bit quantization: per-channel Keys (along T), per-token Values (along d_h)."""
    H_kv, T, d_h = k_blk.shape
    kf = k_blk.to(torch.float32)
    k_min = kf.amin(dim=1, keepdim=True)                           # [H_kv, 1, d_h]
    k_max = kf.amax(dim=1, keepdim=True)
    k_sc = ((k_max - k_min) / 3.0).clamp(min=1e-6)
    k_z_fp16 = k_min.to(torch.float16)
    k_s_fp16 = k_sc.to(torch.float16)
    k_q = torch.round((kf - k_z_fp16.to(torch.float32)) / k_s_fp16.to(torch.float32).clamp(min=1e-6)).clamp(0, 3)
    # Pack 4 consecutive tokens per byte -> [H_kv, T//4, d_h]
    k_q_packed = _pack_u2_4(k_q.view(H_kv, T // 4, 4, d_h).permute(0, 1, 3, 2))

    vf = v_blk.to(torch.float32)
    v_min = vf.amin(dim=-1, keepdim=True)                          # [H_kv, T, 1]
    v_max = vf.amax(dim=-1, keepdim=True)
    v_sc = ((v_max - v_min) / 3.0).clamp(min=1e-6)
    v_z_fp16 = v_min.to(torch.float16)
    v_s_fp16 = v_sc.to(torch.float16)
    v_q = torch.round((vf - v_z_fp16.to(torch.float32)) / v_s_fp16.to(torch.float32).clamp(min=1e-6)).clamp(0, 3)
    # Pack 4 consecutive channels per byte -> [H_kv, T, d_h//4]
    v_q_packed = _pack_u2_4(v_q.view(H_kv, T, d_h // 4, 4))

    return (
        k_q_packed,
        k_s_fp16.squeeze(1).contiguous(),
        k_z_fp16.squeeze(1).contiguous(),
        v_q_packed,
        v_s_fp16.squeeze(-1).contiguous(),
        v_z_fp16.squeeze(-1).contiguous(),
    )


def _kivi_dequant_blocks(
    k_q2: torch.Tensor,     # [H_kv, B, G//4, d_h] uint8
    k_sc: torch.Tensor,     # [H_kv, B, d_h] fp16
    k_zr: torch.Tensor,     # [H_kv, B, d_h] fp16
    v_q2: torch.Tensor,     # [H_kv, B*G, d_h//4] uint8
    v_sc: torch.Tensor,     # [H_kv, B*G] fp16
    v_zr: torch.Tensor,     # [H_kv, B*G] fp16
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    H_kv, B, g4, d_h = k_q2.shape
    # [H_kv, B, G//4, d_h, 4] -> [H_kv, B, G//4, 4, d_h] -> [H_kv, B, G, d_h]
    ku = _unpack_u2_4(k_q2).permute(0, 1, 2, 4, 3).reshape(H_kv, B, g4 * 4, d_h)
    k_out = (ku * k_sc.to(torch.float32).unsqueeze(2) + k_zr.to(torch.float32).unsqueeze(2)).reshape(
        1, H_kv, B * g4 * 4, d_h
    ).to(dtype)
    vu = _unpack_u2_4(v_q2).reshape(H_kv, B * g4 * 4, d_h)
    v_out = (vu * v_sc.to(torch.float32).unsqueeze(-1) + v_zr.to(torch.float32).unsqueeze(-1)).unsqueeze(0).to(dtype)
    return k_out, v_out


class KIVI2BitLayerState(BaseLayerKVState):
    """Strict-byte reimplementation of KIVI 2-bit asymmetric KV quantization (Liu et al. 2024, arXiv:2402.02750).

    - Keys: 2-bit asymmetric per-channel quantization across token groups of G=128 (4 values/uint8 + FP16 scale/zero).
    - Values: 2-bit asymmetric per-token quantization across head_dim (4 values/uint8 + FP16 scale/zero).
    - Residual: BF16 local buffer flushed into G=128 quantized blocks (plus an optional partial 4-aligned
      tail block when residual exceeds cap). Strictly honors `target_budget_bytes_per_layer`:
      retains 100% of tokens at 4K (15.0% cap; ~14.1% actual bytes) and drops oldest non-sink blocks
      when sequence length exceeds the strict byte cap (e.g., 16K at 12.5% cap -> ~88% tokens retained).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.group_size: int = int(self.budget.get("kivi_group_size", 128))
        self.budget_cap_bytes: Optional[int] = self.budget.get("target_budget_bytes_per_layer")
        self.k_q2: Optional[torch.Tensor] = None       # [H_kv, B, G//4, d_h] uint8
        self.k_scale: Optional[torch.Tensor] = None    # [H_kv, B, d_h] fp16
        self.k_zero: Optional[torch.Tensor] = None     # [H_kv, B, d_h] fp16
        self.v_q2: Optional[torch.Tensor] = None       # [H_kv, B*G, d_h//4] uint8
        self.v_scale: Optional[torch.Tensor] = None    # [H_kv, B*G] fp16
        self.v_zero: Optional[torch.Tensor] = None     # [H_kv, B*G] fp16
        # Optional partial 4-aligned quantized tail block (keeps 100% of 4K tokens inside 15.0% cap)
        self.tail_k_q2: Optional[torch.Tensor] = None
        self.tail_k_scale: Optional[torch.Tensor] = None
        self.tail_k_zero: Optional[torch.Tensor] = None
        self.tail_v_q2: Optional[torch.Tensor] = None
        self.tail_v_scale: Optional[torch.Tensor] = None
        self.tail_v_zero: Optional[torch.Tensor] = None
        # BF16 residual buffer
        self.res_k: Optional[torch.Tensor] = None      # [1, H_kv, R, d_h]
        self.res_v: Optional[torch.Tensor] = None

    def reset(self) -> None:
        super().reset()
        self.k_q2 = self.k_scale = self.k_zero = None
        self.v_q2 = self.v_scale = self.v_zero = None
        self.tail_k_q2 = self.tail_k_scale = self.tail_k_zero = None
        self.tail_v_q2 = self.tail_v_scale = self.tail_v_zero = None
        self.res_k = self.res_v = None

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.k_q2)
            + _obj_bytes(self.k_scale)
            + _obj_bytes(self.k_zero)
            + _obj_bytes(self.v_q2)
            + _obj_bytes(self.v_scale)
            + _obj_bytes(self.v_zero)
            + _obj_bytes(self.tail_k_q2)
            + _obj_bytes(self.tail_k_scale)
            + _obj_bytes(self.tail_k_zero)
            + _obj_bytes(self.tail_v_q2)
            + _obj_bytes(self.tail_v_scale)
            + _obj_bytes(self.tail_v_zero)
            + _obj_bytes(self.res_k)
            + _obj_bytes(self.res_v)
        )

    def _quantize_full_blocks(self) -> None:
        G = self.group_size
        if self.res_k is None or self.res_v is None:
            return
        # If a partial tail exists and new tokens arrived, fold tail back into residual before full-block flush
        if self.tail_k_q2 is not None and int(self.res_k.shape[2]) + int(self.tail_k_q2.shape[2]) * 4 >= G:
            assert self.tail_k_scale is not None and self.tail_k_zero is not None
            assert self.tail_v_q2 is not None and self.tail_v_scale is not None and self.tail_v_zero is not None
            tk, tv = _kivi_dequant_blocks(
                self.tail_k_q2, self.tail_k_scale, self.tail_k_zero,
                self.tail_v_q2, self.tail_v_scale, self.tail_v_zero,
                self.res_k.dtype,
            )
            self.res_k = torch.cat([tk, self.res_k], dim=2).contiguous()
            self.res_v = torch.cat([tv, self.res_v], dim=2).contiguous()
            self.tail_k_q2 = self.tail_k_scale = self.tail_k_zero = None
            self.tail_v_q2 = self.tail_v_scale = self.tail_v_zero = None

        r_len = int(self.res_k.shape[2])
        n_new = r_len // G
        if n_new > 0:
            take = n_new * G
            ks_list, ksc_list, kz_list = [], [], []
            vs_list, vsc_list, vz_list = [], [], []
            for b in range(n_new):
                kb = self.res_k[0, :, b * G : (b + 1) * G, :]
                vb = self.res_v[0, :, b * G : (b + 1) * G, :]
                kq, ksc, kz, vq, vsc, vz = _kivi_quant_block(kb, vb)
                ks_list.append(kq.unsqueeze(1))
                ksc_list.append(ksc.unsqueeze(1))
                kz_list.append(kz.unsqueeze(1))
                vs_list.append(vq)
                vsc_list.append(vsc)
                vz_list.append(vz)
            nk_q = torch.cat(ks_list, dim=1)
            nk_s = torch.cat(ksc_list, dim=1)
            nk_z = torch.cat(kz_list, dim=1)
            nv_q = torch.cat(vs_list, dim=1)
            nv_s = torch.cat(vsc_list, dim=1)
            nv_z = torch.cat(vz_list, dim=1)
            if self.k_q2 is None:
                self.k_q2, self.k_scale, self.k_zero = nk_q.contiguous(), nk_s.contiguous(), nk_z.contiguous()
                self.v_q2, self.v_scale, self.v_zero = nv_q.contiguous(), nv_s.contiguous(), nv_z.contiguous()
            else:
                assert self.k_scale is not None and self.k_zero is not None
                assert self.v_q2 is not None and self.v_scale is not None and self.v_zero is not None
                self.k_q2 = torch.cat([self.k_q2, nk_q], dim=1).contiguous()
                self.k_scale = torch.cat([self.k_scale, nk_s], dim=1).contiguous()
                self.k_zero = torch.cat([self.k_zero, nk_z], dim=1).contiguous()
                self.v_q2 = torch.cat([self.v_q2, nv_q], dim=1).contiguous()
                self.v_scale = torch.cat([self.v_scale, nv_s], dim=1).contiguous()
                self.v_zero = torch.cat([self.v_zero, nv_z], dim=1).contiguous()
            if take < r_len:
                self.res_k = _compact(self.res_k[:, :, take:, :])
                self.res_v = _compact(self.res_v[:, :, take:, :])
            else:
                self.res_k = None
                self.res_v = None
            self.pages_folded += n_new

        # Enforce strict physical byte cap
        if self.budget_cap_bytes is not None and self.live_retained_bytes() > self.budget_cap_bytes:
            # First try quantizing a 4-aligned partial tail block from residual (saves ~7x bytes on tail)
            if self.res_k is not None and self.res_v is not None and int(self.res_k.shape[2]) >= 8:
                if self.tail_k_q2 is not None:
                    assert self.tail_k_scale is not None and self.tail_k_zero is not None
                    assert self.tail_v_q2 is not None and self.tail_v_scale is not None and self.tail_v_zero is not None
                    tk, tv = _kivi_dequant_blocks(
                        self.tail_k_q2, self.tail_k_scale, self.tail_k_zero,
                        self.tail_v_q2, self.tail_v_scale, self.tail_v_zero,
                        self.res_k.dtype,
                    )
                    self.res_k = torch.cat([tk, self.res_k], dim=2).contiguous()
                    self.res_v = torch.cat([tv, self.res_v], dim=2).contiguous()
                    self.tail_k_q2 = self.tail_k_scale = self.tail_k_zero = None
                    self.tail_v_q2 = self.tail_v_scale = self.tail_v_zero = None
                r_cur = int(self.res_k.shape[2])
                t_q = (r_cur // 4) * 4
                if t_q >= 8:
                    kq, ksc, kz, vq, vsc, vz = _kivi_quant_block(self.res_k[0, :, :t_q, :], self.res_v[0, :, :t_q, :])
                    self.tail_k_q2 = kq.unsqueeze(1).contiguous()
                    self.tail_k_scale = ksc.unsqueeze(1).contiguous()
                    self.tail_k_zero = kz.unsqueeze(1).contiguous()
                    self.tail_v_q2 = vq.contiguous()
                    self.tail_v_scale = vsc.contiguous()
                    self.tail_v_zero = vz.contiguous()
                    if t_q < r_cur:
                        self.res_k = _compact(self.res_k[:, :, t_q:, :])
                        self.res_v = _compact(self.res_v[:, :, t_q:, :])
                    else:
                        self.res_k = None
                        self.res_v = None

            # If still above strict byte cap (e.g., 16K @ 12.5% where 100% 2-bit is 14.1%),
            # evict oldest non-sink quantized blocks while preserving block 0 (attention sinks)
            while (
                self.budget_cap_bytes is not None
                and self.live_retained_bytes() > self.budget_cap_bytes
                and self.k_q2 is not None
                and int(self.k_q2.shape[1]) > 1
            ):
                assert self.k_scale is not None and self.k_zero is not None
                assert self.v_q2 is not None and self.v_scale is not None and self.v_zero is not None
                B = int(self.k_q2.shape[1])
                keep_idx = torch.cat(
                    [torch.tensor([0], device=self.k_q2.device), torch.arange(2, B, device=self.k_q2.device)]
                )
                self.k_q2 = self.k_q2.index_select(1, keep_idx).contiguous()
                self.k_scale = self.k_scale.index_select(1, keep_idx).contiguous()
                self.k_zero = self.k_zero.index_select(1, keep_idx).contiguous()
                self.v_q2 = torch.cat([self.v_q2[:, :G, :], self.v_q2[:, 2 * G :, :]], dim=1).contiguous()
                self.v_scale = torch.cat([self.v_scale[:, :G], self.v_scale[:, 2 * G :]], dim=1).contiguous()
                self.v_zero = torch.cat([self.v_zero[:, :G], self.v_zero[:, 2 * G :]], dim=1).contiguous()
                self.compactions += 1

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = int(q_rope.shape[2])
        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        if self.k_q2 is not None:
            assert self.k_scale is not None and self.k_zero is not None
            assert self.v_q2 is not None and self.v_scale is not None and self.v_zero is not None
            dk, dv = _kivi_dequant_blocks(
                self.k_q2, self.k_scale, self.k_zero,
                self.v_q2, self.v_scale, self.v_zero,
                q_rope.dtype,
            )
            parts_k.append(dk)
            parts_v.append(dv)
        if self.tail_k_q2 is not None:
            assert self.tail_k_scale is not None and self.tail_k_zero is not None
            assert self.tail_v_q2 is not None and self.tail_v_scale is not None and self.tail_v_zero is not None
            tk, tv = _kivi_dequant_blocks(
                self.tail_k_q2, self.tail_k_scale, self.tail_k_zero,
                self.tail_v_q2, self.tail_v_scale, self.tail_v_zero,
                q_rope.dtype,
            )
            parts_k.append(tk)
            parts_v.append(tv)
        if self.res_k is not None and self.res_v is not None:
            parts_k.append(self.res_k)
            parts_v.append(self.res_v)

        past_len = sum(int(p.shape[2]) for p in parts_k)
        parts_k.append(k_rope)
        parts_v.append(v)
        k_all = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
        v_all = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)

        if past_len == 0:
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_all, v_all, attention_mask, dropout=0.0, scaling=scaling
            )
        else:
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_all, v_all, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        # Append current chunk to residual buffer and flush quantized 2-bit blocks
        if self.res_k is None or self.res_v is None:
            self.res_k = _compact(k_rope)
            self.res_v = _compact(v)
        else:
            self.res_k = torch.cat([self.res_k, k_rope], dim=2).contiguous()
            self.res_v = torch.cat([self.res_v, v], dim=2).contiguous()

        self._quantize_full_blocks()
        self.committed_pos += q_len
        tot_toks = (
            (0 if self.k_q2 is None else int(self.k_q2.shape[1]) * self.group_size)
            + (0 if self.tail_k_q2 is None else int(self.tail_k_q2.shape[2]) * 4)
            + (0 if self.res_k is None else int(self.res_k.shape[2]))
        )
        if tot_toks > self.peak_kv_tokens:
            self.peak_kv_tokens = tot_toks
        self.last_active_read_bytes = self.live_retained_bytes()
        self._record_peak_live()
        return attn_out


# ==============================================================================
# 4. Canonical SnapKV ("snapkv_pooled" / "snapkv_maxpool5": max_pool1d k=5)
# ==============================================================================


class SnapKVPooledLayerState(BaseLayerKVState):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.sp_cap = int(self.budget["effective_sparse_cap"])
        self.obs_window = max(1, int(self.cfg.snapkv_obs_window))
        self.pool_type = "maxpool" if self.cfg.method == "snapkv_maxpool5" else self.cfg.snapkv_pool_type
        self.pool_kernel = 5 if self.cfg.method == "snapkv_maxpool5" else max(1, int(self.cfg.snapkv_pool_kernel))
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.q_obs: Optional[torch.Tensor] = None
        self.last_scaling: float = 1.0 / (self.head_dim ** 0.5)
        self.doc_compressed = False

    def reset(self) -> None:
        super().reset()
        self.k_cache = None
        self.v_cache = None
        self.q_obs = None
        self.doc_compressed = False

    def live_retained_bytes(self) -> int:
        return _obj_bytes(self.k_cache) + _obj_bytes(self.v_cache) + _obj_bytes(self.q_obs)

    def _enforce_decode_cap(self) -> None:
        """Ensure decode appends never allow k_cache to exceed max_cap = n_sink + sp_cap + eff_window."""
        if self.k_cache is None or self.v_cache is None or not self.doc_compressed:
            return
        max_cap = self.n_sink + self.sp_cap + self.eff_window
        cur_len = self.k_cache.shape[2]
        if cur_len <= max_cap:
            return
        prefix_keep = self.n_sink + self.sp_cap
        if self.eff_window > 0:
            self.k_cache = torch.cat(
                [self.k_cache[:, :, :prefix_keep, :], self.k_cache[:, :, -self.eff_window :, :]], dim=2
            ).contiguous()
            self.v_cache = torch.cat(
                [self.v_cache[:, :, :prefix_keep, :], self.v_cache[:, :, -self.eff_window :, :]], dim=2
            ).contiguous()
        else:
            self.k_cache = self.k_cache[:, :, :prefix_keep, :].contiguous()
            self.v_cache = self.v_cache[:, :, :prefix_keep, :].contiguous()

    def _compress_with_obs(self) -> None:
        if self.k_cache is None or self.v_cache is None or self.q_obs is None:
            return
        total_len = self.k_cache.shape[2]
        max_cap = self.n_sink + self.sp_cap + self.eff_window
        if total_len <= max_cap:
            self.q_obs = None
            self.doc_compressed = True
            return

        mid_start = self.n_sink
        mid_end = total_len - self.eff_window
        mid_len = mid_end - mid_start
        if mid_len <= self.sp_cap:
            self.q_obs = None
            self.doc_compressed = True
            return

        H_kv = self.num_kv_heads
        H_q = self.num_q_heads
        G = H_q // H_kv
        d_h = self.head_dim
        w_obs = min(self.q_obs.shape[2], total_len)

        q_o = self.q_obs[0, :, -w_obs:, :].view(H_kv, G, w_obs, d_h).to(torch.float32)
        k_f = self.k_cache[0].to(torch.float32)
        logits = torch.bmm(q_o.reshape(H_kv, G * w_obs, d_h), k_f.transpose(1, 2)).view(
            H_kv, G, w_obs, total_len
        ) * float(self.last_scaling)

        obs_start = total_len - w_obs
        q_pos = torch.arange(obs_start, total_len, device=logits.device)
        k_pos = torch.arange(total_len, device=logits.device)
        logits = logits.masked_fill((k_pos[None, :] > q_pos[:, None])[None, None, :, :], float("-inf"))

        probs = torch.softmax(logits, dim=-1)
        vote_mid = probs[:, :, :, mid_start:mid_end].mean(dim=(1, 2))  # [H_kv, mid_len]

        k_sz = min(self.pool_kernel, mid_len)
        if k_sz % 2 == 0 and k_sz > 1:
            k_sz -= 1
        if k_sz > 1:
            if self.pool_type == "maxpool":
                pooled = F.max_pool1d(
                    vote_mid.unsqueeze(1), kernel_size=k_sz, stride=1, padding=k_sz // 2
                ).squeeze(1)
            else:
                pooled = F.avg_pool1d(
                    vote_mid.unsqueeze(1), kernel_size=k_sz, stride=1, padding=k_sz // 2
                ).squeeze(1)
        else:
            pooled = vote_mid

        if self.sp_cap > 0:
            topk_idx = torch.topk(pooled, k=self.sp_cap, dim=-1, largest=True, sorted=False).indices
            topk_idx, _ = torch.sort(topk_idx, dim=-1)
            abs_idx = topk_idx + mid_start
            gather_idx = abs_idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, self.sp_cap, d_h)
            mid_k = torch.gather(self.k_cache, 2, gather_idx)
            mid_v = torch.gather(self.v_cache, 2, gather_idx)
        else:
            mid_k = self.k_cache[:, :, :0, :]
            mid_v = self.v_cache[:, :, :0, :]

        parts_k, parts_v = [], []
        if self.n_sink > 0:
            parts_k.append(self.k_cache[:, :, : self.n_sink, :])
            parts_v.append(self.v_cache[:, :, : self.n_sink, :])
        if self.sp_cap > 0:
            parts_k.append(mid_k)
            parts_v.append(mid_v)
        if self.eff_window > 0:
            parts_k.append(self.k_cache[:, :, mid_end:, :])
            parts_v.append(self.v_cache[:, :, mid_end:, :])

        self.k_cache = torch.cat(parts_k, dim=2).contiguous()
        self.v_cache = torch.cat(parts_v, dim=2).contiguous()
        # Free observation buffer immediately post-compression (P1 #5 / P0.1!)
        self.q_obs = None
        self.compactions += 1
        self.doc_compressed = True

    def on_doc_end(self) -> None:
        self._compress_with_obs()
        self.last_active_read_bytes = self.live_retained_bytes()

    def compress_for_eval(self) -> None:
        """Periodic SnapKV compression for streaming perplexity evaluation."""
        self._compress_with_obs()
        self.doc_compressed = False

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_scaling = float(scaling)
        q_len = q_rope.shape[2]

        if is_decode and not self.doc_compressed:
            self._compress_with_obs()

        past_len = 0 if self.k_cache is None else self.k_cache.shape[2]
        if self.k_cache is None:
            self.k_cache = k_rope
            self.v_cache = v
        else:
            self.k_cache = torch.cat([self.k_cache, k_rope], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)

        if not self.doc_compressed:
            if self.q_obs is None:
                self.q_obs = q_rope[:, :, -self.obs_window :, :].detach()
            else:
                self.q_obs = torch.cat([self.q_obs, q_rope.detach()], dim=2)[:, :, -self.obs_window :, :]

        total_len = self.k_cache.shape[2]
        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self._record_peak_live()

        if past_len == 0:
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, self.k_cache, self.v_cache, attention_mask, dropout=0.0, scaling=scaling
            )
        else:
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, self.k_cache, self.v_cache, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        self._enforce_decode_cap()
        self.last_active_read_bytes = self.live_retained_bytes()
        return attn_out


# ==============================================================================
# 5. Quest Query-Aware ("quest_query_aware") — Exact Active-Read Cap & Skip-K
# ==============================================================================


class QuestQueryAwareLayerState(BaseLayerKVState):
    """
    Query-aware block routing baseline (Tang et al., ICML 2024).
      - live_retained_bytes() reports true O(L) KV + bounding-box storage.
      - active_read_bytes() reports exact KV bytes actively read on the last step,
        strictly <= target_budget_bytes (even at non-divisible remainder lengths!),
        except on layers < quest_skip_first_k_layers where full O(L) read is reported honestly.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.sp_cap = int(self.budget["effective_sparse_cap"])
        self.block_size = max(1, int(self.cfg.quest_block_size))
        self.skip_full = self.layer_idx < int(self.cfg.quest_skip_first_k_layers)
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.blk_k_min: Optional[torch.Tensor] = None
        self.blk_k_max: Optional[torch.Tensor] = None
        self._indexed_end = 0

    def reset(self) -> None:
        super().reset()
        self.k_cache = None
        self.v_cache = None
        self.blk_k_min = None
        self.blk_k_max = None
        self._indexed_end = 0

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.k_cache)
            + _obj_bytes(self.v_cache)
            + _obj_bytes(self.blk_k_min)
            + _obj_bytes(self.blk_k_max)
        )

    def _update_block_boxes(self, up_to: int) -> None:
        if self.k_cache is None:
            return
        start = max(self.n_sink, self._indexed_end)
        avail = up_to - start
        n_new = avail // self.block_size
        if n_new <= 0:
            return
        end = start + n_new * self.block_size
        k_seg = self.k_cache[0, :, start:end, :].view(self.num_kv_heads, n_new, self.block_size, self.head_dim)
        b_min = k_seg.min(dim=2).values
        b_max = k_seg.max(dim=2).values
        if self.blk_k_min is None:
            self.blk_k_min = b_min
            self.blk_k_max = b_max
        else:
            self.blk_k_min = torch.cat([self.blk_k_min, b_min], dim=1)
            self.blk_k_max = torch.cat([self.blk_k_max, b_max], dim=1)
        self._indexed_end = end

    def _route_and_attend(
        self,
        q_sub: torch.Tensor,
        q_start_pos: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
    ) -> torch.Tensor:
        assert self.k_cache is not None and self.v_cache is not None
        q_s = q_sub.shape[2]
        k_end = q_start_pos + q_s
        local_start = max(self.n_sink, k_end - self.eff_window)
        self._update_block_boxes(local_start)

        n_mid_blocks = 0 if self.blk_k_min is None else min(
            self.blk_k_min.shape[1], max(0, (local_start - self.n_sink) // self.block_size)
        )
        rem_start = self.n_sink + n_mid_blocks * self.block_size
        rem_len = max(0, local_start - rem_start)
        # Strict active-read cap (P1 #7): deduct sub-block remainder rem_len from sp_cap!
        m_eff = min(n_mid_blocks, max(0, (self.sp_cap - rem_len) // self.block_size))

        if n_mid_blocks <= m_eff or self.blk_k_min is None or self.blk_k_max is None:
            k_full = self.k_cache[:, :, :k_end, :]
            v_full = self.v_cache[:, :, :k_end, :]
            self.last_active_read_bytes = _obj_bytes(k_full) + _obj_bytes(v_full)
            mask = _causal_chunk_mask(q_s, q_start_pos, q_sub.device, q_sub.dtype)
            out, _ = sdpa_fn(
                attn_module, q_sub, k_full, v_full, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
            return out

        H_kv = self.num_kv_heads
        G = self.num_q_heads // H_kv
        d_h = self.head_dim

        q_g = q_sub[0].view(H_kv, G, q_s, d_h).to(torch.float32)
        b_min = self.blk_k_min[:, :n_mid_blocks, :].to(torch.float32)
        b_max = self.blk_k_max[:, :n_mid_blocks, :].to(torch.float32)

        q_pos = q_g.clamp(min=0.0).reshape(H_kv, G * q_s, d_h)
        q_neg = q_g.clamp(max=0.0).reshape(H_kv, G * q_s, d_h)
        ub = (
            torch.bmm(q_pos, b_max.transpose(1, 2)) + torch.bmm(q_neg, b_min.transpose(1, 2))
        ).view(H_kv, G, q_s, n_mid_blocks)
        blk_scores = ub.max(dim=1).values.max(dim=1).values

        parts_k, parts_v = [], []
        if self.n_sink > 0:
            parts_k.append(self.k_cache[:, :, : self.n_sink, :])
            parts_v.append(self.v_cache[:, :, : self.n_sink, :])
        if m_eff > 0:
            top_b = torch.topk(blk_scores, k=m_eff, dim=-1, largest=True, sorted=False).indices
            top_b, _ = torch.sort(top_b, dim=-1)
            offs = torch.arange(self.block_size, device=q_sub.device).view(1, 1, self.block_size)
            tok_idx = (self.n_sink + top_b.unsqueeze(-1) * self.block_size + offs).reshape(H_kv, m_eff * self.block_size)
            g_idx = tok_idx.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, m_eff * self.block_size, d_h)
            parts_k.append(torch.gather(self.k_cache, 2, g_idx))
            parts_v.append(torch.gather(self.v_cache, 2, g_idx))
        parts_k.append(self.k_cache[:, :, rem_start:k_end, :])
        parts_v.append(self.v_cache[:, :, rem_start:k_end, :])

        k_sel = torch.cat(parts_k, dim=2)
        v_sel = torch.cat(parts_v, dim=2)
        self.last_active_read_bytes = _obj_bytes(k_sel) + _obj_bytes(v_sel)
        past_sel = k_sel.shape[2] - q_s
        mask = _causal_chunk_mask(q_s, past_sel, q_sub.device, q_sub.dtype)
        out, _ = sdpa_fn(
            attn_module, q_sub, k_sel, v_sel, mask, dropout=0.0, scaling=scaling, is_causal=False
        )
        return out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        past_len = 0 if self.k_cache is None else self.k_cache.shape[2]
        if self.k_cache is None:
            self.k_cache = k_rope
            self.v_cache = v
        else:
            self.k_cache = torch.cat([self.k_cache, k_rope], dim=2)
            self.v_cache = torch.cat([self.v_cache, v], dim=2)

        total_len = self.k_cache.shape[2]
        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len

        max_cap = self.n_sink + self.sp_cap + self.eff_window
        if self.skip_full or total_len <= max_cap:
            self.last_active_read_bytes = _obj_bytes(self.k_cache) + _obj_bytes(self.v_cache)
            self._record_peak_live()
            if past_len == 0:
                attn_out, _ = sdpa_fn(
                    attn_module, q_rope, self.k_cache, self.v_cache, attention_mask, dropout=0.0, scaling=scaling
                )
                return attn_out
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, self.k_cache, self.v_cache, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
            return attn_out

        if q_len == 1:
            out = self._route_and_attend(q_rope, past_len, scaling, sdpa_fn, attn_module)
            self._record_peak_live()
            return out

        outs = []
        sub_sz = 32
        for q0 in range(0, q_len, sub_sz):
            q1 = min(q_len, q0 + sub_sz)
            outs.append(self._route_and_attend(q_rope[:, :, q0:q1, :], past_len + q0, scaling, sdpa_fn, attn_module))
        self._record_peak_live()
        return torch.cat(outs, dim=1)


# ==============================================================================
# 6. Context Folding Engine (Zero Local Slack, Same-Kernel Post-Fold, Local Salience)
# ==============================================================================


class ContextFoldingLayerState(BaseLayerKVState):
    """
    4-way exact partition: Sinks U Atomic Sparse Spans U Active Local Window U Folded Bulk State.
    Enforces:
      - 0-ULP pre-fold stock parity (sdpa_fn when fold_watermark == 0).
      - Same-kernel FP32 post-fold attention control (P1 #6: identical _tiled_exact_attention_and_lse
        for sparse_only, gamma_fold=0.0, token_topk_surprise, fixed_grid_ablation, and hybrid_*!).
      - Hard post-step local window ceiling: active_local_len <= eff_window ALWAYS (P0.1 zero slack!).
      - Bounded-horizon non-adjacent local attention salience (strictly causal, zero query leakage).
      - Exact live runtime tensor/array byte census matching compute_memory_budget().
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.eff_page_size = int(self.budget["effective_page_size"])
        self.eff_sparse_cap = int(self.budget["effective_sparse_cap"])
        self.eff_span_len = max(1, int(self.budget["effective_span_len"]))
        self.keep_per_page = int(self.budget["keep_per_page"])
        self.eff_m_c = int(self.budget["effective_boltz_m_c"])
        self.uses_local_sal = self.cfg.uses_local_attn_salience()
        self.uses_model_consensus = self.cfg.uses_model_consensus()
        self.shared_sp_meta = self.uses_model_consensus
        # Uniform bounded horizon strictly <= local_floor so every token in a folded page
        # has identical follower count (zero intra-page exposure skew & strict T4 blindness!).
        local_floor = max(16, self.eff_window - self.eff_page_size)
        self.local_delta_max = max(32, local_floor - 64) if local_floor > 96 else local_floor
        self._track_pre_rope = (
            self.cfg.method == "hybrid_novel" and self.cfg.novel_variant == "hybrid_pre_rope_delta"
        )
        self._last_loc_add = 0
        self._last_inv_freq: Optional[torch.Tensor] = None

        # 4-way buffers
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_k_pre: Optional[torch.Tensor] = None

        # Bounded-horizon non-adjacent local attention salience buffers (allocated ONLY if uses_local_sal)
        self.local_attn_score: Optional[torch.Tensor] = None  # [H_kv, L_local] FP32
        self.local_attn_peak: Optional[torch.Tensor] = None   # [H_kv, L_local] FP32
        self.local_attn_exp: Optional[torch.Tensor] = None    # [1, L_local] FP32
        self.local_surprisal: Optional[torch.Tensor] = None   # [1, L_local] FP32 (only if uses_model_consensus)

        self.sp_k: Optional[torch.Tensor] = None
        self.sp_v: Optional[torch.Tensor] = None
        self.sp_k_pre: Optional[torch.Tensor] = None
        self.sp_pos: Optional[np.ndarray] = None
        self.sp_score: Optional[np.ndarray] = None
        self.sp_hit: Optional[np.ndarray] = None

        self.fold_watermark = 0
        self.bulk_state: Optional[FoldedBulkState] = None

    def reset(self) -> None:
        super().reset()
        self.sink_k = None
        self.sink_v = None
        self.local_k = None
        self.local_v = None
        self.local_k_pre = None
        self.local_attn_score = None
        self.local_attn_peak = None
        self.local_attn_exp = None
        self.local_surprisal = None
        self._last_loc_add = 0
        self._last_inv_freq = None
        self.sp_k = None
        self.sp_v = None
        self.sp_k_pre = None
        self.sp_pos = None
        self.sp_score = None
        self.sp_hit = None
        self.fold_watermark = 0
        self.bulk_state = None

    @property
    def active_sp_len(self) -> int:
        return 0 if self.sp_k is None else int(self.sp_k.shape[2])

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    def live_retained_bytes(self) -> int:
        total = (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_k_pre)
            + _obj_bytes(self.local_attn_score)
            + _obj_bytes(self.local_attn_peak)
            + _obj_bytes(self.local_attn_exp)
            + _obj_bytes(self.local_surprisal)
            + _obj_bytes(self.sp_k)
            + _obj_bytes(self.sp_v)
            + _obj_bytes(self.sp_k_pre)
            + _obj_bytes(self.sp_pos)
            + _obj_bytes(self.sp_score)
            + _obj_bytes(self.sp_hit)
        )
        if self.bulk_state is not None:
            total += self.bulk_state.live_bytes()
        return total

    def _ensure_bulk_state(self, device: torch.device) -> FoldedBulkState:
        if self.bulk_state is None:
            self.bulk_state = FoldedBulkState.create(
                self.num_kv_heads, self.head_dim, device, self.cfg, eff_m_c=self.eff_m_c
            )
        return self.bulk_state

    def _append_incoming(
        self,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        k_pre: Optional[torch.Tensor],
    ) -> None:
        q_len = k_rope.shape[2]
        sink_cur = self.active_sink_len
        sink_need = max(0, self.n_sink - sink_cur)
        take_sink = min(q_len, sink_need)

        if take_sink > 0:
            sk = _compact(k_rope[:, :, :take_sink, :])
            sv = _compact(v[:, :, :take_sink, :])
            if self.sink_k is None:
                self.sink_k = sk
                self.sink_v = sv
            else:
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)

        if take_sink < q_len:
            loc_add = q_len - take_sink
            self._last_loc_add = loc_add
            lk = _compact(k_rope[:, :, take_sink:, :])
            lv = _compact(v[:, :, take_sink:, :])
            if self.local_k is None:
                self.local_k = lk
                self.local_v = lv
            else:
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)

            if self.uses_local_sal:
                z_sc = torch.zeros((self.num_kv_heads, loc_add), device=k_rope.device, dtype=torch.float32)
                z_pk = torch.zeros((self.num_kv_heads, loc_add), device=k_rope.device, dtype=torch.float32)
                z_ex = torch.zeros((1, loc_add), device=k_rope.device, dtype=torch.float32)
                if self.local_attn_score is None:
                    self.local_attn_score = z_sc
                    self.local_attn_peak = z_pk
                    self.local_attn_exp = z_ex
                else:
                    assert self.local_attn_peak is not None and self.local_attn_exp is not None
                    self.local_attn_score = torch.cat([self.local_attn_score, z_sc], dim=1)
                    self.local_attn_peak = torch.cat([self.local_attn_peak, z_pk], dim=1)
                    self.local_attn_exp = torch.cat([self.local_attn_exp, z_ex], dim=1)

            if self._track_pre_rope and k_pre is not None:
                lkp = _compact(k_pre[:, :, take_sink:, :])
                if self.local_k_pre is None:
                    self.local_k_pre = lkp
                else:
                    self.local_k_pre = torch.cat([self.local_k_pre, lkp], dim=2)
        else:
            self._last_loc_add = 0

    def append_local_surprisal(self, chunk_surprisal: torch.Tensor) -> None:
        """Append exact causal next-token self-information [q_len] for newly added local tokens."""
        if not self.uses_model_consensus or self._last_loc_add <= 0:
            return
        s_add = _compact(chunk_surprisal[-self._last_loc_add :].to(dtype=torch.float32).unsqueeze(0))  # [1, loc_add]
        if self.local_surprisal is None:
            self.local_surprisal = s_add
        else:
            self.local_surprisal = torch.cat([self.local_surprisal, s_add], dim=1)

    def extract_page_local_salience(self, B: int) -> Optional[torch.Tensor]:
        """Return [H_kv, B] FP32 bounded-horizon non-adjacent local attention salience for oldest B local tokens."""
        if (
            not self.uses_local_sal
            or self.local_attn_score is None
            or self.local_attn_peak is None
            or self.local_attn_exp is None
        ):
            return None
        sc_p = self.local_attn_score[:, :B]
        pk_p = self.local_attn_peak[:, :B]
        ex_p = self.local_attn_exp[:, :B].clamp(min=1.0)
        mean_rec = sc_p / ex_p
        if self.cfg.resolved_surprise_scorer() == "local_attn_peak":
            return pk_p
        return mean_rec + 0.5 * pk_p

    def _assemble_exact_kv(self) -> tuple[torch.Tensor, torch.Tensor]:
        parts_k, parts_v = [], []
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            parts_k.append(self.sink_k)
            parts_v.append(self.sink_v)
        if self.sp_k is not None and self.sp_k.shape[2] > 0:
            parts_k.append(self.sp_k)
            parts_v.append(self.sp_v)
        if self.local_k is not None and self.local_k.shape[2] > 0:
            parts_k.append(self.local_k)
            parts_v.append(self.local_v)
        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)

    def _bump_decode_sparse_hits(self, q_rope: torch.Tensor, scaling: float) -> None:
        if self.sp_k is None or self.sp_hit is None or self.cfg.sal_lambda <= 0.0:
            return
        sp_len = self.sp_k.shape[2]
        if sp_len == 0:
            return
        H_kv = self.num_kv_heads
        G = self.num_q_heads // H_kv
        d_h = self.head_dim
        q_g = q_rope[0].view(H_kv, G, 1, d_h).to(torch.float32)
        sp_f = self.sp_k[0].to(torch.float32)
        logits = torch.bmm(q_g.reshape(H_kv, G, d_h), sp_f.transpose(1, 2)) * float(scaling)
        k_bump = min(16, sp_len)
        if self.shared_sp_meta:
            top_idx = torch.topk(logits.max(dim=1).values.max(dim=0, keepdim=True).values, k=k_bump, dim=-1).indices.cpu().numpy()
            self.sp_hit[0, top_idx[0]] = np.minimum(self.sp_hit[0, top_idx[0]] + 1, 65535)
        else:
            top_idx = torch.topk(logits.max(dim=1).values, k=k_bump, dim=-1).indices.cpu().numpy()
            for h in range(H_kv):
                self.sp_hit[h, top_idx[h]] = np.minimum(self.sp_hit[h, top_idx[h]] + 1, 65535)

    def apply_consensus_compaction(
        self,
        keep_mask_1: np.ndarray,    # [1, N] uint8
        kept_idx_1: np.ndarray,     # [1, N] int32
        compact_keep: int,
        next_start: int,
        inv_freq: Optional[torch.Tensor],
    ) -> None:
        """Apply model-wide compaction mask to this layer and assimilate evicted tokens into bulk_state."""
        if self.sp_k is None or self.sp_v is None or self.sp_pos is None or self.sp_score is None or self.sp_hit is None:
            return
        device = self.sp_k.device
        bulk = self._ensure_bulk_state(device)
        assimilate_evicted_into_state(
            bulk,
            self.sp_k[0],
            self.sp_v[0],
            torch.from_numpy(self.sp_pos).to(device=device),
            keep_mask_1,
            F_ref=next_start,
            cfg=self.cfg,
            sp_k_pre=self.sp_k_pre[0] if self.sp_k_pre is not None else None,
            layer_id=self.layer_idx,
            inv_freq=inv_freq,
        )
        if compact_keep > 0:
            ki = kept_idx_1[:, :compact_keep]  # [1, compact_keep]
            ki_t = torch.from_numpy(ki).to(device=device, dtype=torch.int64)
            g_idx = ki_t.unsqueeze(0).unsqueeze(-1).expand(1, self.num_kv_heads, compact_keep, self.head_dim)
            self.sp_k = torch.gather(self.sp_k, 2, g_idx).contiguous()
            self.sp_v = torch.gather(self.sp_v, 2, g_idx).contiguous()
            if self.sp_k_pre is not None:
                self.sp_k_pre = torch.gather(self.sp_k_pre, 2, g_idx).contiguous()
            self.sp_pos = np.ascontiguousarray(self.sp_pos[:, ki[0]])
            self.sp_score = np.ascontiguousarray(self.sp_score[:, ki[0]])
            self.sp_hit = np.ascontiguousarray(self.sp_hit[:, ki[0]])
        else:
            self.sp_k = None
            self.sp_v = None
            self.sp_k_pre = None
            self.sp_pos = None
            self.sp_score = None
            self.sp_hit = None
        self.compactions += 1

    def apply_consensus_fold_page(
        self,
        B: int,
        scores_1: np.ndarray,      # [1, B]
        is_sparse_1: np.ndarray,   # [1, B]
        selected_1: np.ndarray,    # [1, k_keep]
        n_selected_1: np.ndarray,  # [1]
        inv_freq: Optional[torch.Tensor],
    ) -> None:
        """Fold oldest B local tokens using shared model-wide span selection + per-(layer, head) Boltzmann folding."""
        assert self.local_k is not None and self.local_v is not None
        next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
        next_end = next_start + B
        device = self.local_k.device
        bulk = self._ensure_bulk_state(device)

        local_sal_page = self.extract_page_local_salience(B)
        k_page = self.local_k[0, :, :B, :]
        v_page = self.local_v[0, :, :B, :]
        k_pre_page = self.local_k_pre[0, :, :B, :] if self.local_k_pre is not None else None
        pos_page = torch.arange(next_start, next_end, device=device, dtype=torch.int64)

        fold_page_into_state(
            bulk,
            k_page,
            v_page,
            pos_page,
            self.cfg,
            layer_id=self.layer_idx,
            k_keep=self.keep_per_page,
            eff_span_len=self.eff_span_len,
            K_pre_page=k_pre_page,
            inv_freq=inv_freq,
            local_salience=local_sal_page,
            external_selection=(scores_1, is_sparse_1, selected_1, n_selected_1),
        )

        n_take = int(n_selected_1[0]) if self.keep_per_page > 0 else 0
        if n_take > 0:
            sel_idx = selected_1[:, :n_take]  # [1, n_take]
            sel_t = torch.from_numpy(sel_idx).to(device=device, dtype=torch.int64)
            g_idx = sel_t.unsqueeze(0).unsqueeze(-1).expand(1, self.num_kv_heads, n_take, self.head_dim)
            new_sp_k = torch.gather(self.local_k[:, :, :B, :], 2, g_idx)
            new_sp_v = torch.gather(self.local_v[:, :, :B, :], 2, g_idx)
            new_sp_pos = (sel_idx + next_start).astype(np.int32)
            new_sp_score = np.ascontiguousarray(scores_1[:, sel_idx[0]], dtype=np.float32)
            new_sp_hit = np.zeros((1, n_take), dtype=np.uint32)

            if self.sp_k is None:
                self.sp_k = new_sp_k.contiguous()
                self.sp_v = new_sp_v.contiguous()
                self.sp_pos = new_sp_pos
                self.sp_score = new_sp_score
                self.sp_hit = new_sp_hit
                if self._track_pre_rope and self.local_k_pre is not None:
                    self.sp_k_pre = torch.gather(self.local_k_pre[:, :, :B, :], 2, g_idx).contiguous()
            else:
                self.sp_k = torch.cat([self.sp_k, new_sp_k], dim=2).contiguous()
                self.sp_v = torch.cat([self.sp_v, new_sp_v], dim=2).contiguous()
                self.sp_pos = np.ascontiguousarray(np.concatenate([self.sp_pos, new_sp_pos], axis=1))
                self.sp_score = np.ascontiguousarray(np.concatenate([self.sp_score, new_sp_score], axis=1))
                self.sp_hit = np.ascontiguousarray(np.concatenate([self.sp_hit, new_sp_hit], axis=1))
                if self._track_pre_rope and self.local_k_pre is not None and self.sp_k_pre is not None:
                    new_sp_kp = torch.gather(self.local_k_pre[:, :, :B, :], 2, g_idx)
                    self.sp_k_pre = torch.cat([self.sp_k_pre, new_sp_kp], dim=2).contiguous()

        self.local_k = _compact(self.local_k[:, :, B:, :])
        self.local_v = _compact(self.local_v[:, :, B:, :])
        if self.local_k_pre is not None:
            self.local_k_pre = _compact(self.local_k_pre[:, :, B:, :])
        if self.local_attn_score is not None:
            assert self.local_attn_peak is not None and self.local_attn_exp is not None
            self.local_attn_score = _compact(self.local_attn_score[:, B:])
            self.local_attn_peak = _compact(self.local_attn_peak[:, B:])
            self.local_attn_exp = _compact(self.local_attn_exp[:, B:])
        if self.local_surprisal is not None:
            self.local_surprisal = _compact(self.local_surprisal[:, B:])
        self.fold_watermark = next_end
        self.pages_folded += 1
        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()

    def _fold_eligible_pages(self, inv_freq: Optional[torch.Tensor]) -> None:
        """
        Enforce hard ceiling: active_local_len <= eff_window after EVERY step (zero unbudgeted slack!).
        Every folded page [next_start, next_start + B) has already sat behind at least
        local_floor = eff_window - B + 1 future tokens strictly inside the document!
        """
        if self.local_k is None or self.local_v is None:
            return
        B = self.eff_page_size
        if B <= 0:
            return

        while self.local_k.shape[2] > self.eff_window and self.local_k.shape[2] >= B:
            next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
            next_end = next_start + B
            device = self.local_k.device
            bulk = self._ensure_bulk_state(device)

            # 1. Compaction if sparse pool would overflow eff_sparse_cap
            if (
                self.eff_sparse_cap > 0
                and self.keep_per_page > 0
                and (self.active_sp_len + self.keep_per_page > self.eff_sparse_cap)
            ):
                assert self.sp_k is not None and self.sp_v is not None
                assert self.sp_pos is not None and self.sp_score is not None and self.sp_hit is not None
                S = self.eff_span_len
                max_groups = self.eff_sparse_cap // S
                k_groups = self.keep_per_page // S
                keep_groups = max(0, max_groups - k_groups)
                compact_keep = keep_groups * S

                keep_mask, kept_idx = compact_spans_batch(
                    self.sp_score,
                    self.sp_pos,
                    compact_keep=compact_keep,
                    F_ref=next_start,
                    span_len=S,
                    sp_hit=self.sp_hit,
                    atomic_compaction=self.cfg.atomic_compaction,
                    age_slope=self.cfg.age_slope,
                    sal_lambda=self.cfg.sal_lambda,
                )

                assimilate_evicted_into_state(
                    bulk,
                    self.sp_k[0],
                    self.sp_v[0],
                    torch.from_numpy(self.sp_pos).to(device=device),
                    keep_mask,
                    F_ref=next_start,
                    cfg=self.cfg,
                    sp_k_pre=self.sp_k_pre[0] if self.sp_k_pre is not None else None,
                    layer_id=self.layer_idx,
                    inv_freq=inv_freq,
                )

                if compact_keep > 0:
                    ki = kept_idx[:, :compact_keep]
                    ki_t = torch.from_numpy(ki).to(device=device, dtype=torch.int64)
                    g_idx = ki_t.unsqueeze(0).unsqueeze(-1).expand(1, self.num_kv_heads, compact_keep, self.head_dim)
                    self.sp_k = torch.gather(self.sp_k, 2, g_idx).contiguous()
                    self.sp_v = torch.gather(self.sp_v, 2, g_idx).contiguous()
                    if self.sp_k_pre is not None:
                        self.sp_k_pre = torch.gather(self.sp_k_pre, 2, g_idx).contiguous()
                    rows = np.arange(self.num_kv_heads)[:, None]
                    self.sp_pos = np.ascontiguousarray(self.sp_pos[rows, ki])
                    self.sp_score = np.ascontiguousarray(self.sp_score[rows, ki])
                    self.sp_hit = np.ascontiguousarray(self.sp_hit[rows, ki])
                else:
                    self.sp_k = None
                    self.sp_v = None
                    self.sp_k_pre = None
                    self.sp_pos = None
                    self.sp_score = None
                    self.sp_hit = None
                self.compactions += 1

            # 2. Cross-page boundary stitch signal
            prev_edge_active = np.zeros((self.num_kv_heads,), dtype=np.uint8)
            prev_edge_score = np.zeros((self.num_kv_heads,), dtype=np.float32)
            if self.sp_pos is not None and self.sp_score is not None and self.sp_pos.shape[1] > 0:
                last_pos = self.sp_pos[:, -1]
                prev_edge_active = (last_pos == (next_start - 1)).astype(np.uint8)
                prev_edge_score = self.sp_score[:, -1].astype(np.float32)

            # 3. Extract bounded-horizon exposure-normalized local attention salience for page [0..B)
            local_sal_page: Optional[torch.Tensor] = None
            if (
                self.uses_local_sal
                and self.local_attn_score is not None
                and self.local_attn_peak is not None
                and self.local_attn_exp is not None
            ):
                sc_p = self.local_attn_score[:, :B]
                pk_p = self.local_attn_peak[:, :B]
                ex_p = self.local_attn_exp[:, :B].clamp(min=1.0)
                mean_rec = sc_p / ex_p
                scorer = self.cfg.resolved_surprise_scorer()
                if scorer == "local_attn_peak":
                    local_sal_page = pk_p
                else:
                    # Combine exposure-normalized mean receptivity + peak single-head spike (both scale-compatible!)
                    local_sal_page = mean_rec + 0.5 * pk_p

            # 4. Fold page [0..B) into bulk_state & select sparse spans
            k_page = self.local_k[0, :, :B, :]
            v_page = self.local_v[0, :, :B, :]
            k_pre_page = self.local_k_pre[0, :, :B, :] if self.local_k_pre is not None else None
            pos_page = torch.arange(next_start, next_end, device=device, dtype=torch.int64)

            scores, _, selected, n_selected = fold_page_into_state(
                bulk,
                k_page,
                v_page,
                pos_page,
                self.cfg,
                layer_id=self.layer_idx,
                k_keep=self.keep_per_page,
                eff_span_len=self.eff_span_len,
                K_pre_page=k_pre_page,
                hit_snap=None,
                prev_edge_active=prev_edge_active,
                prev_edge_score=prev_edge_score,
                inv_freq=inv_freq,
                local_salience=local_sal_page,
            )

            # 5. Append selected sparse tokens
            n_take = int(n_selected.min()) if self.keep_per_page > 0 else 0
            if n_take > 0:
                sel_idx = selected[:, :n_take]
                sel_t = torch.from_numpy(sel_idx).to(device=device, dtype=torch.int64)
                g_idx = sel_t.unsqueeze(0).unsqueeze(-1).expand(1, self.num_kv_heads, n_take, self.head_dim)
                new_sp_k = torch.gather(self.local_k[:, :, :B, :], 2, g_idx)
                new_sp_v = torch.gather(self.local_v[:, :, :B, :], 2, g_idx)
                new_sp_pos = (sel_idx + next_start).astype(np.int32)
                rows = np.arange(self.num_kv_heads)[:, None]
                new_sp_score = np.ascontiguousarray(scores[rows, sel_idx], dtype=np.float32)
                new_sp_hit = np.zeros((self.num_kv_heads, n_take), dtype=np.uint32)

                if self.sp_k is None:
                    self.sp_k = new_sp_k.contiguous()
                    self.sp_v = new_sp_v.contiguous()
                    self.sp_pos = new_sp_pos
                    self.sp_score = new_sp_score
                    self.sp_hit = new_sp_hit
                    if self._track_pre_rope and self.local_k_pre is not None:
                        self.sp_k_pre = torch.gather(self.local_k_pre[:, :, :B, :], 2, g_idx).contiguous()
                else:
                    self.sp_k = torch.cat([self.sp_k, new_sp_k], dim=2).contiguous()
                    self.sp_v = torch.cat([self.sp_v, new_sp_v], dim=2).contiguous()
                    self.sp_pos = np.ascontiguousarray(np.concatenate([self.sp_pos, new_sp_pos], axis=1))
                    self.sp_score = np.ascontiguousarray(np.concatenate([self.sp_score, new_sp_score], axis=1))
                    self.sp_hit = np.ascontiguousarray(np.concatenate([self.sp_hit, new_sp_hit], axis=1))
                    if self._track_pre_rope and self.local_k_pre is not None and self.sp_k_pre is not None:
                        new_sp_kp = torch.gather(self.local_k_pre[:, :, :B, :], 2, g_idx)
                        self.sp_k_pre = torch.cat([self.sp_k_pre, new_sp_kp], dim=2).contiguous()

            # 6. Drop folded page from local buffer & local salience buffers and advance watermark
            self.local_k = _compact(self.local_k[:, :, B:, :])
            self.local_v = _compact(self.local_v[:, :, B:, :])
            if self.local_k_pre is not None:
                self.local_k_pre = _compact(self.local_k_pre[:, :, B:, :])
            if self.local_attn_score is not None:
                assert self.local_attn_peak is not None and self.local_attn_exp is not None
                self.local_attn_score = _compact(self.local_attn_score[:, B:])
                self.local_attn_peak = _compact(self.local_attn_peak[:, B:])
                self.local_attn_exp = _compact(self.local_attn_exp[:, B:])
            self.fold_watermark = next_end
            self.pages_folded += 1

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        past_exact = self.active_sink_len + self.active_sp_len + self.active_local_len

        self._append_incoming(k_rope, v, k_pre)
        self.committed_pos += q_len
        k_all, v_all = self._assemble_exact_kv()
        total_exact = k_all.shape[2]
        if total_exact > self.peak_kv_tokens:
            self.peak_kv_tokens = total_exact
        local_offset = self.active_sink_len + self.active_sp_len

        fold_active = (
            self.fold_watermark > 0
            and self.bulk_state is not None
            and self.cfg.is_hybrid
            and self.cfg.gamma_fold > 0.0
            and self.bulk_state.has_mass()
        )

        if self.fold_watermark == 0:
            # Pre-fold: delegate directly to stock HF sdpa_fn -> exact 0-ULP stock parity!
            if past_exact == 0:
                attn_out, _ = sdpa_fn(
                    attn_module, q_rope, k_all, v_all, attention_mask, dropout=0.0, scaling=scaling
                )
            else:
                mask = _causal_chunk_mask(q_len, past_exact, q_rope.device, q_rope.dtype)
                attn_out, _ = sdpa_fn(
                    attn_module, q_rope, k_all, v_all, mask, dropout=0.0, scaling=scaling, is_causal=False
                )
            # Detached local salience update (never alters sdpa_fn output!)
            if (
                self.uses_local_sal
                and self.local_attn_score is not None
                and self.local_attn_peak is not None
                and self.local_attn_exp is not None
            ):
                _update_local_salience_prefold(
                    q_rope,
                    k_all,
                    past_len=past_exact,
                    scaling=scaling,
                    local_sal_offset=local_offset,
                    local_sal_score=self.local_attn_score,
                    local_sal_peak=self.local_attn_peak,
                    local_sal_exp=self.local_attn_exp,
                    local_delta_min=self.cfg.local_attn_delta_min,
                    local_delta_max=self.local_delta_max,
                )
        else:
            # Post-fold (P1 #6): SAME FP32 tiled attention kernel for sparse_only, gamma_fold=0.0, AND hybrid_*!
            H_kv = self.num_kv_heads
            G = self.num_q_heads // H_kv
            d_h = self.head_dim

            o_fold = l_fold = proto_k = proto_v = proto_bias = None
            active = False
            if fold_active and self.bulk_state is not None:
                q_tilde = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32) * float(scaling)
                if _is_boltzmann_cfg(self.cfg):
                    proto_k, proto_v, proto_bias, active = boltzmann_prototype_readout(
                        self.bulk_state, q_tilde, self.cfg
                    )
                else:
                    q_pre_tilde = (
                        q_pre[0].view(H_kv, G, q_len, d_h).to(torch.float32) * float(scaling)
                        if (self._track_pre_rope and q_pre is not None)
                        else None
                    )
                    o_fold, l_fold, active = readout_folded_state(
                        self.bulk_state,
                        q_tilde,
                        self.cfg,
                        layer_id=self.layer_idx,
                        q_pre_tilde=q_pre_tilde,
                        inv_freq=inv_freq,
                    )

            attn_out, f_share_sum_t, _ = _tiled_exact_attention_and_lse(
                q_rope,
                k_all,
                v_all,
                past_len=past_exact,
                scaling=scaling,
                o_fold=o_fold,
                l_fold=l_fold,
                proto_k=proto_k,
                proto_v=proto_v,
                proto_bias=proto_bias,
                fold_active=active,
                sharp_gate=self.cfg.sharp_gate,
                local_sal_offset=local_offset if self.uses_local_sal else None,
                local_sal_score=self.local_attn_score if self.uses_local_sal else None,
                local_sal_peak=self.local_attn_peak if self.uses_local_sal else None,
                local_sal_exp=self.local_attn_exp if self.uses_local_sal else None,
                local_delta_min=self.cfg.local_attn_delta_min,
                local_delta_max=self.local_delta_max,
            )
            if active and f_share_sum_t is not None:
                if self.fold_weight_sum_t is None:
                    self.fold_weight_sum_t = f_share_sum_t
                else:
                    self.fold_weight_sum_t = self.fold_weight_sum_t + f_share_sum_t
                self.fold_weight_steps += q_len
            if is_decode:
                self._bump_decode_sparse_hits(q_rope, scaling)

        # Online causal folding enforcing active_local_len <= eff_window (zero unbudgeted slack!)
        self._last_inv_freq = inv_freq
        if not self.uses_model_consensus:
            self._fold_eligible_pages(inv_freq=inv_freq)
        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()
        return attn_out


# ==============================================================================
# 7. Matched 4-Bit Quantized H2O Control ("h2o_q4")
# ==============================================================================


class H2OQ4LayerState(BaseLayerKVState):
    """
    Matched 4-bit RHT-Lloyd-Max Quantized Age-Normalized H2O Control:
      - Tier 0 (n_sink + W_hot) kept in exact BF16.
      - Middle Heavy-Hitter pool (~1,550-1,710 slots at 614 budget) stored in 4-bit RHT-Q4
        with query-side orthogonal rotation (zero per-key/value inverse Hadamard!),
        optional Layer-0 BF16 protection, ZERO folding, ZERO Viterbi clauses.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spec = self.budget["v2_layer0_spec"] if self.layer_idx == 0 else self.budget["v2_std_spec"]
        self.use_q4 = bool(self.spec["use_q4"])
        self.uses_replay = bool(self.cfg.method == "h2o_q4_replay")
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.hh_cap = int(self.spec["hh_cap"])
        self.replay_max_tokens = int(self.budget.get("cf2_replay_max_tokens", 0)) if self.uses_replay else 0
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.sink_cum_score: Optional[torch.Tensor] = None
        self.sink_exposure: Optional[torch.Tensor] = None

        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_cum_score: Optional[torch.Tensor] = None
        self.local_exposure: Optional[torch.Tensor] = None

        # Middle HH pool (either Q4 or Layer-0 BF16)
        self.hh_k_q4: Optional[torch.Tensor] = None
        self.hh_k_scale: Optional[torch.Tensor] = None
        self.hh_v_q4: Optional[torch.Tensor] = None
        self.hh_v_scale: Optional[torch.Tensor] = None
        self.hh_k_bf16: Optional[torch.Tensor] = None
        self.hh_v_bf16: Optional[torch.Tensor] = None
        self.hh_cum_score: Optional[torch.Tensor] = None
        self.hh_exposure: Optional[torch.Tensor] = None
        self.hh_pos_tag: Optional[torch.Tensor] = None  # [H_kv, N] int16 (ONLY if h2o_q4_replay!)

        self.fold_watermark: int = 0
        self._n_pinned_replay: int = 0
        self._last_atoms_kept: int = 0

    def reset(self) -> None:
        super().reset()
        self.sink_k = self.sink_v = self.sink_cum_score = self.sink_exposure = None
        self.local_k = self.local_v = self.local_cum_score = self.local_exposure = None
        self.hh_k_q4 = self.hh_k_scale = self.hh_v_q4 = self.hh_v_scale = None
        self.hh_k_bf16 = self.hh_v_bf16 = None
        self.hh_cum_score = self.hh_exposure = self.hh_pos_tag = None
        self.fold_watermark = 0
        self._n_pinned_replay = 0
        self._last_atoms_kept = 0

    @staticmethod
    def _pos_to_tag16(pos: torch.Tensor) -> torch.Tensor:
        return ((pos.to(torch.int64) & 0xFFFF) - 32768).to(torch.int16)

    @staticmethod
    def _tag16_to_abs_pos(tag16: torch.Tensor, ref_pos: int) -> torch.Tensor:
        u16 = tag16.to(torch.int64) + 32768
        base = int(ref_pos) - (int(ref_pos) & 0xFFFF)
        cand = base + u16
        return torch.where(cand > int(ref_pos), cand - 65536, cand)

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_hh_len(self) -> int:
        if self.use_q4:
            return 0 if self.hh_k_q4 is None else int(self.hh_k_q4.shape[1])
        return 0 if self.hh_k_bf16 is None else int(self.hh_k_bf16.shape[2])

    @property
    def active_replay_len(self) -> int:
        return int(self._n_pinned_replay)

    def expected_live_bytes(self) -> int:
        """Exact occupancy-based physical byte formula for strict-byte verification (`live == unique == expected`)."""
        bytes_per_kv = int(self.budget["bytes_per_kv_token"])
        sink_b = self.active_sink_len * (bytes_per_kv + 8 * self.num_kv_heads)
        loc_b = self.active_local_len * (bytes_per_kv + 8 * self.num_kv_heads)
        hh_b = self.active_hh_len * (int(self.spec["kv_slot_bytes"]) + int(self.spec["meta_slot_bytes"]))
        return sink_b + loc_b + hh_b

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.sink_cum_score)
            + _obj_bytes(self.sink_exposure)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_cum_score)
            + _obj_bytes(self.local_exposure)
            + _obj_bytes(self.hh_k_q4)
            + _obj_bytes(self.hh_k_scale)
            + _obj_bytes(self.hh_v_q4)
            + _obj_bytes(self.hh_v_scale)
            + _obj_bytes(self.hh_k_bf16)
            + _obj_bytes(self.hh_v_bf16)
            + _obj_bytes(self.hh_cum_score)
            + _obj_bytes(self.hh_exposure)
            + _obj_bytes(self.hh_pos_tag)
        )

    def _evict_local_to_hh(self) -> None:
        if self.local_k is None or self.local_v is None or self.local_cum_score is None or self.local_exposure is None:
            return
        loc_len = int(self.local_k.shape[2])
        if loc_len <= self.eff_window:
            return
        n_move = loc_len - self.eff_window
        next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
        next_end = next_start + n_move

        mk = self.local_k[:, :, :n_move, :]
        mv = self.local_v[:, :, :n_move, :]
        ms = self.local_cum_score[:, :n_move]
        me = self.local_exposure[:, :n_move]

        self.local_k = _compact(self.local_k[:, :, n_move:, :])
        self.local_v = _compact(self.local_v[:, :, n_move:, :])
        self.local_cum_score = _compact(self.local_cum_score[:, n_move:])
        self.local_exposure = _compact(self.local_exposure[:, n_move:])
        self.fold_watermark = next_end

        if self.hh_cap <= 0:
            return

        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2
        mpos_tag: Optional[torch.Tensor] = None
        if self.uses_replay:
            mpos_abs = torch.arange(next_start, next_end, device=mk.device, dtype=torch.int64).unsqueeze(0).expand(H_kv, n_move)
            mpos_tag = self._pos_to_tag16(mpos_abs).contiguous()

        if self.use_q4:
            nk_q4, nk_sc = quantize_rht4(mk[0], layer_id=self.layer_idx, stream=0)
            nv_q4, nv_sc = quantize_rht4(mv[0], layer_id=self.layer_idx, stream=1)
            if self.hh_k_q4 is None:
                cand_kq, cand_ks = nk_q4, nk_sc
                cand_vq, cand_vs = nv_q4, nv_sc
                cand_s, cand_e = ms.contiguous(), me.contiguous()
                cand_tag = mpos_tag
            else:
                assert self.hh_k_scale is not None and self.hh_v_q4 is not None and self.hh_v_scale is not None
                assert self.hh_cum_score is not None and self.hh_exposure is not None
                cand_kq = torch.cat([self.hh_k_q4, nk_q4], dim=1)
                cand_ks = torch.cat([self.hh_k_scale, nk_sc], dim=1)
                cand_vq = torch.cat([self.hh_v_q4, nv_q4], dim=1)
                cand_vs = torch.cat([self.hh_v_scale, nv_sc], dim=1)
                cand_s = torch.cat([self.hh_cum_score, ms], dim=1)
                cand_e = torch.cat([self.hh_exposure, me], dim=1)
                cand_tag = (
                    torch.cat([self.hh_pos_tag, mpos_tag], dim=1)
                    if (self.uses_replay and self.hh_pos_tag is not None and mpos_tag is not None)
                    else mpos_tag
                )

            if cand_kq.shape[1] > self.hh_cap:
                if self.uses_replay:
                    is_pin = cand_e < 0
                    e_abs = torch.where(is_pin, -1 - cand_e, cand_e).to(torch.float32).clamp(min=1.0)
                    rates = (cand_s / e_abs).masked_fill(is_pin, float("inf"))
                else:
                    rates = cand_s / cand_e.to(torch.float32).clamp(min=1.0)
                top_i = torch.topk(rates, k=self.hh_cap, dim=-1, largest=True, sorted=False).indices
                top_i, _ = torch.sort(top_i, dim=-1)
                g_q = top_i.unsqueeze(-1).expand(H_kv, self.hh_cap, half)
                self.hh_k_q4 = torch.gather(cand_kq, 1, g_q).contiguous()
                self.hh_k_scale = torch.gather(cand_ks, 1, top_i).contiguous()
                self.hh_v_q4 = torch.gather(cand_vq, 1, g_q).contiguous()
                self.hh_v_scale = torch.gather(cand_vs, 1, top_i).contiguous()
                self.hh_cum_score = torch.gather(cand_s, 1, top_i).contiguous()
                self.hh_exposure = torch.gather(cand_e, 1, top_i).contiguous()
                if cand_tag is not None:
                    self.hh_pos_tag = torch.gather(cand_tag, 1, top_i).contiguous()
                self.compactions += 1
            else:
                self.hh_k_q4, self.hh_k_scale = cand_kq.contiguous(), cand_ks.contiguous()
                self.hh_v_q4, self.hh_v_scale = cand_vq.contiguous(), cand_vs.contiguous()
                self.hh_cum_score, self.hh_exposure = cand_s.contiguous(), cand_e.contiguous()
                if cand_tag is not None:
                    self.hh_pos_tag = cand_tag.contiguous()
        else:
            if self.hh_k_bf16 is None:
                cand_k, cand_v = _compact(mk), _compact(mv)
                cand_s, cand_e = _compact(ms), _compact(me)
                cand_tag = mpos_tag
            else:
                assert self.hh_v_bf16 is not None and self.hh_cum_score is not None and self.hh_exposure is not None
                cand_k = torch.cat([self.hh_k_bf16, mk], dim=2)
                cand_v = torch.cat([self.hh_v_bf16, mv], dim=2)
                cand_s = torch.cat([self.hh_cum_score, ms], dim=1)
                cand_e = torch.cat([self.hh_exposure, me], dim=1)
                cand_tag = (
                    torch.cat([self.hh_pos_tag, mpos_tag], dim=1)
                    if (self.uses_replay and self.hh_pos_tag is not None and mpos_tag is not None)
                    else mpos_tag
                )

            if cand_k.shape[2] > self.hh_cap:
                if self.uses_replay:
                    is_pin = cand_e < 0
                    e_abs = torch.where(is_pin, -1 - cand_e, cand_e).to(torch.float32).clamp(min=1.0)
                    rates = (cand_s / e_abs).masked_fill(is_pin, float("inf"))
                else:
                    rates = cand_s / cand_e.to(torch.float32).clamp(min=1.0)
                top_i = torch.topk(rates, k=self.hh_cap, dim=-1, largest=True, sorted=False).indices
                top_i, _ = torch.sort(top_i, dim=-1)
                g_k = top_i.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, self.hh_cap, d_h)
                self.hh_k_bf16 = torch.gather(cand_k, 2, g_k).contiguous()
                self.hh_v_bf16 = torch.gather(cand_v, 2, g_k).contiguous()
                self.hh_cum_score = torch.gather(cand_s, 1, top_i).contiguous()
                self.hh_exposure = torch.gather(cand_e, 1, top_i).contiguous()
                if cand_tag is not None:
                    self.hh_pos_tag = torch.gather(cand_tag, 1, top_i).contiguous()
                self.compactions += 1
            else:
                self.hh_k_bf16, self.hh_v_bf16 = cand_k.contiguous(), cand_v.contiguous()
                self.hh_cum_score, self.hh_exposure = cand_s.contiguous(), cand_e.contiguous()
                if cand_tag is not None:
                    self.hh_pos_tag = cand_tag.contiguous()

    def check_replay_needed(self, cand_positions: list[int]) -> tuple[list[int], bool]:
        """Filter replay positions, enforce replay_max_tokens, and apply Atoms-Win check on HH pool."""
        if not self.uses_replay:
            return [], False
        local_start = self.committed_pos - self.active_local_len
        cap_r = min(self.replay_max_tokens, self.hh_cap) if self.replay_max_tokens > 0 else 0
        cand: list[int] = []
        seen_c: set[int] = set()
        for p_raw in cand_positions:
            pi = int(p_raw)
            if self.n_sink <= pi < local_start and pi not in seen_c:
                seen_c.add(pi)
                cand.append(pi)
                if len(cand) >= cap_r:
                    break
        if not cand:
            return [], False
        if self.hh_pos_tag is None or self.active_hh_len == 0:
            return cand, True
        hh_abs = self._tag16_to_abs_pos(self.hh_pos_tag, self.committed_pos).detach().cpu().tolist()
        for h in range(self.num_kv_heads):
            exact_h = set(int(p) for p in hh_abs[h])
            if any(p not in exact_h for p in cand):
                return cand, True
        # Every requested position is ALREADY in the HH pool in every head -> Atoms-Win skips replay forward!
        cand_t = self._pos_to_tag16(torch.tensor(cand, device=self.hh_pos_tag.device, dtype=torch.int64))
        is_hit = torch.isin(self.hh_pos_tag, cand_t)
        assert self.hh_exposure is not None
        self.hh_exposure = torch.where(is_hit & (self.hh_exposure >= 0), -1 - self.hh_exposure, self.hh_exposure)
        self._n_pinned_replay = len(cand)
        self._last_atoms_kept = len(cand)
        return cand, False

    def apply_replay_kv(
        self,
        k_rec: torch.Tensor,         # [1, H_kv, R, d_h] UNROTATED native KV from replay forward
        v_rec: torch.Tensor,         # [1, H_kv, R, d_h] UNROTATED native KV from replay forward
        rec_pos_ids: torch.Tensor,   # [R] int64
        *,
        priority_map: Optional[dict[int, int]] = None,
    ) -> None:
        """1:1 pinned slot swap into H2O-Q4 HH pool evicting lowest-priority unpinned slots (zero folding/bias)."""
        if not self.uses_replay:
            return
        R = int(k_rec.shape[2])
        cur_n = self.active_hh_len
        if R <= 0 or self.hh_cap <= 0 or cur_n <= 0:
            return
        if self.hh_pos_tag is None or self.hh_cum_score is None or self.hh_exposure is None:
            return

        device = k_rec.device
        H_kv = self.num_kv_heads
        pos_list = [int(p) for p in rec_pos_ids.detach().to("cpu").tolist()]
        if len(pos_list) != R:
            return
        if priority_map is not None:
            default_base = len(priority_map)
            req_order = sorted(range(R), key=lambda i: (priority_map.get(pos_list[i], default_base + i), i))
        else:
            req_order = list(range(R))

        if self.use_q4:
            rep_kq, rep_ks = quantize_rht4(k_rec[0], layer_id=self.layer_idx, stream=0)
            rep_vq, rep_vs = quantize_rht4(v_rec[0], layer_id=self.layer_idx, stream=1)
        else:
            rep_kq = rep_ks = rep_vq = rep_vs = None

        hh_abs_l = self._tag16_to_abs_pos(self.hh_pos_tag, self.committed_pos).detach().cpu().tolist()
        rec_tags_t = self._pos_to_tag16(rec_pos_ids.to(device=device, dtype=torch.int64))
        total_kept = 0

        for h in range(H_kv):
            abs_h = hh_abs_l[h]
            pos_to_slot: dict[int, int] = {int(p): sl for sl, p in enumerate(abs_h)}
            to_insert: list[int] = []
            pin_hits: list[int] = []

            for r_i in req_order:
                p = pos_list[r_i]
                sl = pos_to_slot.get(p)
                if sl is not None:
                    pin_hits.append(sl)
                    total_kept += 1
                else:
                    to_insert.append(r_i)

            if pin_hits:
                hit_idx = torch.tensor(pin_hits, device=device, dtype=torch.long)
                cur_e = self.hh_exposure[h, hit_idx]
                self.hh_exposure[h, hit_idx] = torch.where(cur_e >= 0, -1 - cur_e, cur_e)

            if not to_insert:
                continue

            exp_h = self.hh_exposure[h]
            unpinned = exp_h >= 0
            unpinned_idx = torch.nonzero(unpinned, as_tuple=False).squeeze(-1)
            avail = int(unpinned_idx.numel())
            k_swap = min(len(to_insert), avail)
            if k_swap <= 0:
                continue

            elig_rates = self.hh_cum_score[h, unpinned_idx].to(torch.float64) / exp_h[unpinned_idx].clamp(min=1).to(torch.float64)
            if not bool(torch.isfinite(elig_rates).all().item()):
                continue
            victims = unpinned_idx[torch.argsort(elig_rates, dim=-1, descending=False, stable=True)[:k_swap]]
            src_rt = torch.tensor(to_insert[:k_swap], device=device, dtype=torch.long)

            if self.use_q4:
                assert self.hh_k_q4 is not None and self.hh_k_scale is not None
                assert self.hh_v_q4 is not None and self.hh_v_scale is not None
                assert rep_kq is not None and rep_ks is not None and rep_vq is not None and rep_vs is not None
                self.hh_k_q4[h, victims] = rep_kq[h, src_rt]
                self.hh_k_scale[h, victims] = rep_ks[h, src_rt]
                self.hh_v_q4[h, victims] = rep_vq[h, src_rt]
                self.hh_v_scale[h, victims] = rep_vs[h, src_rt]
            else:
                assert self.hh_k_bf16 is not None and self.hh_v_bf16 is not None
                self.hh_k_bf16[0, h, victims] = k_rec[0, h, src_rt].to(self.kv_dtype)
                self.hh_v_bf16[0, h, victims] = v_rec[0, h, src_rt].to(self.kv_dtype)

            self.hh_pos_tag[h, victims] = rec_tags_t[src_rt]
            self.hh_cum_score[h, victims] = 0.0
            self.hh_exposure[h, victims] = -1  # pinned!

        self._n_pinned_replay = R
        self._last_atoms_kept = total_kept // max(1, H_kv)
        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        pos_ids: Optional[torch.Tensor] = None,
        valid_rec_mask: Optional[torch.Tensor] = None,
        priority_map: Optional[dict[int, int]] = None,
    ) -> torch.Tensor:
        """Causal replay forward pass against unrotated BF16 sinks (single-span or batched multi-span)."""
        _ = priority_map
        B_sp, _, q_len, _ = q_rope.shape
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            sk = self.sink_k.expand(B_sp, -1, -1, -1) if B_sp > 1 else self.sink_k
            sv = self.sink_v.expand(B_sp, -1, -1, -1) if B_sp > 1 else self.sink_v
            k_ctx = torch.cat([sk, k_rope], dim=2)
            v_ctx = torch.cat([sv, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        if valid_rec_mask is not None and pos_ids is not None:
            k_flat = k_rope.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            v_flat = v.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            p_flat = pos_ids[valid_rec_mask]
            k_rec = k_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            v_rec = v_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            if priority_map is not None:
                self.apply_replay_kv(k_rec, v_rec, p_flat, priority_map=priority_map)
            else:
                self.apply_replay_kv(k_rec, v_rec, p_flat)
        else:
            k_rec = _compact(k_rope[:1, :, warm_len:, :].detach())
            v_rec = _compact(v[:1, :, warm_len:, :].detach())
            if pos_ids is not None:
                p_1d = pos_ids[0, warm_len:] if pos_ids.ndim == 2 else pos_ids[warm_len:]
                if priority_map is not None:
                    self.apply_replay_kv(k_rec, v_rec, p_1d, priority_map=priority_map)
                else:
                    self.apply_replay_kv(k_rec, v_rec, p_1d)
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        device = q_rope.device
        H_kv, H_q, d_h = self.num_kv_heads, self.num_q_heads, self.head_dim
        G = H_q // H_kv
        orig_dtype = q_rope.dtype

        sink_cur = 0 if self.sink_k is None else int(self.sink_k.shape[2])
        loc_cur = 0 if self.local_k is None else int(self.local_k.shape[2])
        hh_cur = self.active_hh_len

        # Append incoming tokens to sink then local (clone slices into owned compact storage!)
        take_sink = min(q_len, max(0, self.n_sink - sink_cur))
        if take_sink > 0:
            sk, sv = _compact(k_rope[:, :, :take_sink, :]), _compact(v[:, :, :take_sink, :])
            zs = torch.zeros((H_kv, take_sink), device=device, dtype=torch.float32)
            ze = torch.zeros((H_kv, take_sink), device=device, dtype=torch.int32)
            if self.sink_k is None:
                self.sink_k, self.sink_v, self.sink_cum_score, self.sink_exposure = sk, sv, zs, ze
            else:
                assert self.sink_v is not None and self.sink_cum_score is not None and self.sink_exposure is not None
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)
                self.sink_cum_score = torch.cat([self.sink_cum_score, zs], dim=1)
                self.sink_exposure = torch.cat([self.sink_exposure, ze], dim=1)
        if take_sink < q_len:
            loc_add = q_len - take_sink
            lk, lv = _compact(k_rope[:, :, take_sink:, :]), _compact(v[:, :, take_sink:, :])
            zs = torch.zeros((H_kv, loc_add), device=device, dtype=torch.float32)
            ze = torch.zeros((H_kv, loc_add), device=device, dtype=torch.int32)
            if self.local_k is None:
                self.local_k, self.local_v, self.local_cum_score, self.local_exposure = lk, lv, zs, ze
            else:
                assert self.local_v is not None and self.local_cum_score is not None and self.local_exposure is not None
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)
                self.local_cum_score = torch.cat([self.local_cum_score, zs], dim=1)
                self.local_exposure = torch.cat([self.local_exposure, ze], dim=1)

        sink_now = 0 if self.sink_k is None else int(self.sink_k.shape[2])
        loc_now = 0 if self.local_k is None else int(self.local_k.shape[2])
        tot_toks = sink_now + hh_cur + loc_now
        self.committed_pos += q_len
        if tot_toks > self.peak_kv_tokens:
            self.peak_kv_tokens = tot_toks

        # Assemble BF16 exact part (sinks + [optional Layer-0 BF16 HH] + local)
        bf_parts_k: list[torch.Tensor] = []
        bf_parts_v: list[torch.Tensor] = []
        if self.sink_k is not None and sink_now > 0:
            assert self.sink_v is not None
            bf_parts_k.append(self.sink_k)
            bf_parts_v.append(self.sink_v)
        if not self.use_q4 and self.hh_k_bf16 is not None and hh_cur > 0:
            assert self.hh_v_bf16 is not None
            bf_parts_k.append(self.hh_k_bf16)
            bf_parts_v.append(self.hh_v_bf16)
        if self.local_k is not None and loc_now > 0:
            assert self.local_v is not None
            bf_parts_k.append(self.local_k)
            bf_parts_v.append(self.local_v)

        k_bf = bf_parts_k[0] if len(bf_parts_k) == 1 else torch.cat(bf_parts_k, dim=2)
        v_bf = bf_parts_v[0] if len(bf_parts_v) == 1 else torch.cat(bf_parts_v, dim=2)
        C_bf = k_bf.shape[2]
        past_bf = C_bf - q_len

        has_q4 = self.use_q4 and hh_cur > 0 and self.hh_k_q4 is not None and self.hh_v_q4 is not None
        if has_q4:
            assert self.hh_k_q4 is not None and self.hh_k_scale is not None
            assert self.hh_v_q4 is not None and self.hh_v_scale is not None
            # Unpack directly in RHT space (ZERO Hadamard transform on stored keys/values!)
            k_q4_rht = unpack_lloyd4(self.hh_k_q4, self.hh_k_scale, dtype=torch.float32)  # [H_kv, hh_cur, d_h]
            v_q4_rht = unpack_lloyd4(self.hh_v_q4, self.hh_v_scale, dtype=torch.float32)
            k_q4_t = k_q4_rht.transpose(1, 2)
        else:
            k_q4_t = v_q4_rht = None

        q_g = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32)
        k_bf_f = k_bf[0].to(torch.float32)
        v_bf_f = v_bf[0].to(torch.float32)
        k_bf_t = k_bf_f.transpose(1, 2)

        mass_bf = torch.zeros((H_kv, C_bf), device=device, dtype=torch.float32)
        mass_q4 = torch.zeros((H_kv, hh_cur), device=device, dtype=torch.float32) if has_q4 else None
        out_chunks = []
        q_tile = 128

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
            logits_bf = torch.bmm(q_blk, k_bf_t).view(H_kv, G, qt, C_bf) * float(scaling)
            if q_len > 1:
                q_idx = torch.arange(q0, q1, device=device) + past_bf
                k_idx = torch.arange(C_bf, device=device)
                logits_bf = logits_bf.masked_fill((k_idx[None, :] > q_idx[:, None])[None, None, :, :], float("-inf"))

            mx_bf = logits_bf.max(dim=-1).values
            exp_bf = torch.exp(logits_bf - mx_bf.unsqueeze(-1))
            den_bf = exp_bf.sum(dim=-1)
            acc_bf = torch.bmm(exp_bf.reshape(H_kv, G * qt, C_bf), v_bf_f).view(H_kv, G, qt, d_h)

            if has_q4 and k_q4_t is not None and v_q4_rht is not None and mass_q4 is not None:
                # Query-side RHT rotation!
                q_rht = rht_forward(q_blk, layer_id=self.layer_idx, stream=0)
                logits_q4 = torch.bmm(q_rht, k_q4_t).view(H_kv, G, qt, hh_cur) * float(scaling)
                mx_q4 = logits_q4.max(dim=-1).values
                exp_q4 = torch.exp(logits_q4 - mx_q4.unsqueeze(-1))
                den_q4 = exp_q4.sum(dim=-1)
                acc_q4_rht = torch.bmm(exp_q4.reshape(H_kv, G * qt, hh_cur), v_q4_rht)
                acc_q4 = rht_inverse(acc_q4_rht, layer_id=self.layer_idx, stream=1).view(H_kv, G, qt, d_h)

                m_star = torch.maximum(mx_bf, mx_q4)
                w_bf = torch.exp(mx_bf - m_star)
                w_q4 = torch.exp(mx_q4 - m_star)
                denom = (w_bf * den_bf + w_q4 * den_q4).clamp(min=1e-30)
                out_blk = (w_bf.unsqueeze(-1) * acc_bf + w_q4.unsqueeze(-1) * acc_q4) / denom.unsqueeze(-1)

                p_bf = (w_bf.unsqueeze(-1) * exp_bf) / denom.unsqueeze(-1)
                p_q4 = (w_q4.unsqueeze(-1) * exp_q4) / denom.unsqueeze(-1)
                mass_bf.add_(p_bf.mean(dim=1).sum(dim=1))
                mass_q4.add_(p_q4.mean(dim=1).sum(dim=1))
            else:
                denom = den_bf.clamp(min=1e-30)
                out_blk = acc_bf / denom.unsqueeze(-1)
                p_bf = exp_bf / denom.unsqueeze(-1)
                mass_bf.add_(p_bf.mean(dim=1).sum(dim=1))

            out_chunks.append(out_blk)

        # Update cumulative scores & exact causal exposures
        off_b = 0
        if self.sink_cum_score is not None and self.sink_exposure is not None and sink_now > 0:
            self.sink_cum_score.add_(mass_bf[:, :sink_now])
            old_s = min(sink_cur, sink_now)
            if old_s > 0:
                self.sink_exposure[:, :old_s].add_(q_len)
            if sink_now > old_s:
                add_s = sink_now - old_s
                exp_add = torch.arange(q_len, q_len - add_s, -1, device=device, dtype=torch.int32).unsqueeze(0)
                self.sink_exposure[:, old_s:sink_now].add_(exp_add)
            off_b += sink_now

        if has_q4 and mass_q4 is not None and self.hh_cum_score is not None and self.hh_exposure is not None:
            self.hh_cum_score.add_(mass_q4)
            if self.uses_replay:
                is_pin = self.hh_exposure < 0
                e_abs = torch.where(is_pin, -1 - self.hh_exposure, self.hh_exposure)
                e_next = e_abs + q_len
                self.hh_exposure.copy_(torch.where(is_pin, -1 - e_next, e_next))
            else:
                self.hh_exposure.add_(q_len)
        elif not self.use_q4 and hh_cur > 0 and self.hh_cum_score is not None and self.hh_exposure is not None:
            self.hh_cum_score.add_(mass_bf[:, off_b : off_b + hh_cur])
            if self.uses_replay:
                is_pin = self.hh_exposure < 0
                e_abs = torch.where(is_pin, -1 - self.hh_exposure, self.hh_exposure)
                e_next = e_abs + q_len
                self.hh_exposure.copy_(torch.where(is_pin, -1 - e_next, e_next))
            else:
                self.hh_exposure.add_(q_len)
            off_b += hh_cur

        if self.local_cum_score is not None and self.local_exposure is not None and loc_now > 0:
            self.local_cum_score.add_(mass_bf[:, off_b : off_b + loc_now])
            if loc_cur > 0:
                self.local_exposure[:, :loc_cur].add_(q_len)
            if loc_now > loc_cur:
                loc_new = loc_now - loc_cur
                exp_loc = torch.arange(loc_new, 0, -1, device=device, dtype=torch.int32).unsqueeze(0)
                self.local_exposure[:, loc_cur:].add_(exp_loc)

        self._evict_local_to_hh()
        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()

        out_full = torch.cat(out_chunks, dim=2)
        return out_full.reshape(H_q, q_len, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)


# ==============================================================================
# 8. Context Folding 2.0 Engine ("v2_bf16", "v2_rht_q4", "v2_tape_replay", "v2_full")
# ==============================================================================


class V2ContextFoldingLayerState(BaseLayerKVState):
    """
    Context Folding 2.0 Unified 3-Tier Rate-Distortion + Optional Detachable Tape Replay Engine:
      - Tier 0 (BF16): n_sink + W_hot uncompressed exact tokens (0-ULP pre-fold stock parity).
      - Tier 1 (BF16 or RHT-Q4 with query-side rotation): Split Shared Adaptive Viterbi Clause Core
        (with Joint Priority Admission & Nested-Prefix Layer-0 Coherence) + Disjoint Head-Private
        Age-Normalized H2O Heavy-Hitter Pool.
      - Tier 2 (V2FoldedBulkState): Active-FP32 / Cold-Q4 Operator-Ward + Detachable Page Bases +
        Theorem 3 Plane-Wise Circular Bessel Cumulant with fold-boundary cached (log_nc, r_band).
      - Demand-Paged Native Replay ("v2_tape_replay", "v2_full"): Dynamically swaps arena bytes
        for 1-2 replayed 128-token pages with 64-token causal left warm-up and zero double-counting!
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spec = self.budget["v2_layer0_spec"] if self.layer_idx == 0 else self.budget["v2_std_spec"]
        self.use_q4 = bool(self.spec["use_q4"])
        self.n_sink = int(self.budget["effective_n_sink"])
        self.eff_window = int(self.budget["effective_window"])
        self.eff_page_size = int(self.budget["effective_page_size"])
        self.replay_page_size = int(self.budget.get("v2_replay_page_size", 128))
        self.base_core_cap = int(self.spec["core_cap"])
        self.base_hh_cap = int(self.spec["hh_cap"])
        self.core_cap = self.base_core_cap
        self.hh_cap = self.base_hh_cap
        self.eff_sparse_cap = int(self.spec["total_tier1_cap"])
        self.bytes_per_kv_token = int(self.budget["bytes_per_kv_token"])
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        # Uniform bounded causal horizon <= min(32, eff_window - eff_page_size) -> 100% T4 query-blindness!
        self.hh_horizon = min(32, max(16, self.eff_window - self.eff_page_size))
        self._q2_ring_slots = 8
        self._last_loc_add = 0
        self._next_gid = 1

        # Tier 0
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_surprisal: Optional[torch.Tensor] = None  # [1, L_loc] FP32
        self.local_hh_score: Optional[torch.Tensor] = None   # [H_kv, L_loc] FP32
        self.local_hh_exp: Optional[torch.Tensor] = None     # [H_kv, L_loc] int32
        self.local_page_q2: Optional[torch.Tensor] = None    # [8, H_kv, d_h] FP16
        self.local_page_qcnt: Optional[torch.Tensor] = None  # [8] int32

        # Tier 1A: Shared Adaptive Viterbi Clause Core
        self.core_k_bf16: Optional[torch.Tensor] = None
        self.core_v_bf16: Optional[torch.Tensor] = None
        self.core_k_q4: Optional[torch.Tensor] = None
        self.core_k_scale: Optional[torch.Tensor] = None
        self.core_v_q4: Optional[torch.Tensor] = None
        self.core_v_scale: Optional[torch.Tensor] = None
        self.core_pos: Optional[np.ndarray] = None           # [1, N_core] int32
        self.core_prio: Optional[np.ndarray] = None          # [1, N_core] float32
        self.core_gid: Optional[np.ndarray] = None           # [1, N_core] int32

        # Tier 1B: Disjoint Head-Private Age-Normalized H2O Heavy Hitters
        self.hh_k_bf16: Optional[torch.Tensor] = None
        self.hh_v_bf16: Optional[torch.Tensor] = None
        self.hh_k_q4: Optional[torch.Tensor] = None
        self.hh_k_scale: Optional[torch.Tensor] = None
        self.hh_v_q4: Optional[torch.Tensor] = None
        self.hh_v_scale: Optional[torch.Tensor] = None
        self.hh_pos: Optional[torch.Tensor] = None           # [H_kv, N_hh] int32
        self.hh_cum_score: Optional[torch.Tensor] = None     # [H_kv, N_hh] float32
        self.hh_exposure: Optional[torch.Tensor] = None      # [H_kv, N_hh] int32

        # Demand-Paged Native Replay Buffer (populated ONLY at read time after query arrival)
        self.replay_k: Optional[torch.Tensor] = None         # [1, H_kv, k*128, d_h] BF16
        self.replay_v: Optional[torch.Tensor] = None         # [1, H_kv, k*128, d_h] BF16
        self.replayed_pages: set[int] = set()

        # Tier 2: V2FoldedBulkState
        self.fold_watermark = 0
        self.bulk_state: Optional[V2FoldedBulkState] = None

    def reset(self) -> None:
        super().reset()
        self._last_loc_add = 0
        self._next_gid = 1
        self.sink_k = self.sink_v = self.local_k = self.local_v = None
        self.local_surprisal = self.local_hh_score = self.local_hh_exp = None
        self.local_page_q2 = self.local_page_qcnt = None
        self.core_k_bf16 = self.core_v_bf16 = None
        self.core_k_q4 = self.core_k_scale = self.core_v_q4 = self.core_v_scale = None
        self.core_pos = self.core_prio = self.core_gid = None
        self.hh_k_bf16 = self.hh_v_bf16 = None
        self.hh_k_q4 = self.hh_k_scale = self.hh_v_q4 = self.hh_v_scale = None
        self.hh_pos = self.hh_cum_score = self.hh_exposure = None
        self.replay_k = self.replay_v = None
        self.replayed_pages.clear()
        self.core_cap = self.base_core_cap
        self.hh_cap = self.base_hh_cap
        self.eff_sparse_cap = self.base_core_cap + self.base_hh_cap
        self.fold_watermark = 0
        self.bulk_state = None

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_core_len(self) -> int:
        if self.use_q4:
            return 0 if self.core_k_q4 is None else int(self.core_k_q4.shape[1])
        return 0 if self.core_k_bf16 is None else int(self.core_k_bf16.shape[2])

    @property
    def active_hh_len(self) -> int:
        if self.use_q4:
            return 0 if self.hh_k_q4 is None else int(self.hh_k_q4.shape[1])
        return 0 if self.hh_k_bf16 is None else int(self.hh_k_bf16.shape[2])

    @property
    def active_replay_len(self) -> int:
        return 0 if self.replay_k is None else int(self.replay_k.shape[2])

    @property
    def active_sp_len(self) -> int:
        return self.active_core_len + self.active_hh_len + self.active_replay_len

    def live_retained_bytes(self) -> int:
        total = (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_surprisal)
            + _obj_bytes(self.local_hh_score)
            + _obj_bytes(self.local_hh_exp)
            + _obj_bytes(self.local_page_q2)
            + _obj_bytes(self.local_page_qcnt)
            + _obj_bytes(self.core_k_bf16)
            + _obj_bytes(self.core_v_bf16)
            + _obj_bytes(self.core_k_q4)
            + _obj_bytes(self.core_k_scale)
            + _obj_bytes(self.core_v_q4)
            + _obj_bytes(self.core_v_scale)
            + _obj_bytes(self.core_pos)
            + _obj_bytes(self.core_prio)
            + _obj_bytes(self.core_gid)
            + _obj_bytes(self.hh_k_bf16)
            + _obj_bytes(self.hh_v_bf16)
            + _obj_bytes(self.hh_k_q4)
            + _obj_bytes(self.hh_k_scale)
            + _obj_bytes(self.hh_v_q4)
            + _obj_bytes(self.hh_v_scale)
            + _obj_bytes(self.hh_pos)
            + _obj_bytes(self.hh_cum_score)
            + _obj_bytes(self.hh_exposure)
            + _obj_bytes(self.replay_k)
            + _obj_bytes(self.replay_v)
        )
        if self.bulk_state is not None:
            total += self.bulk_state.live_bytes()
        return total

    def _tier1_live_bytes(self) -> int:
        return (
            _obj_bytes(self.core_k_bf16)
            + _obj_bytes(self.core_v_bf16)
            + _obj_bytes(self.core_k_q4)
            + _obj_bytes(self.core_k_scale)
            + _obj_bytes(self.core_v_q4)
            + _obj_bytes(self.core_v_scale)
            + _obj_bytes(self.core_pos)
            + _obj_bytes(self.core_prio)
            + _obj_bytes(self.core_gid)
            + _obj_bytes(self.hh_k_bf16)
            + _obj_bytes(self.hh_v_bf16)
            + _obj_bytes(self.hh_k_q4)
            + _obj_bytes(self.hh_k_scale)
            + _obj_bytes(self.hh_v_q4)
            + _obj_bytes(self.hh_v_scale)
            + _obj_bytes(self.hh_pos)
            + _obj_bytes(self.hh_cum_score)
            + _obj_bytes(self.hh_exposure)
        )

    def _ensure_bulk_state(self, device: torch.device) -> V2FoldedBulkState:
        if self.bulk_state is None:
            self.bulk_state = V2FoldedBulkState.create(
                self.num_kv_heads,
                self.head_dim,
                device,
                layer_id=self.layer_idx,
                spec=self.spec,
                kv_dtype=self.kv_dtype,
            )
        return self.bulk_state

    def _ensure_q2_ring(self, device: torch.device) -> None:
        if self.local_page_q2 is None:
            self.local_page_q2 = torch.zeros(
                (self._q2_ring_slots, self.num_kv_heads, self.head_dim), device=device, dtype=torch.float16
            )
            self.local_page_qcnt = torch.zeros((self._q2_ring_slots,), device=device, dtype=torch.int32)

    def _append_incoming(self, k_rope: torch.Tensor, v: torch.Tensor) -> None:
        q_len = k_rope.shape[2]
        device = k_rope.device
        self._ensure_q2_ring(device)
        sink_cur = self.active_sink_len
        take_sink = min(q_len, max(0, self.n_sink - sink_cur))
        if take_sink > 0:
            sk, sv = _compact(k_rope[:, :, :take_sink, :]), _compact(v[:, :, :take_sink, :])
            if self.sink_k is None:
                self.sink_k, self.sink_v = sk, sv
            else:
                assert self.sink_v is not None
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)

        if take_sink < q_len:
            loc_add = q_len - take_sink
            self._last_loc_add = loc_add
            lk, lv = _compact(k_rope[:, :, take_sink:, :]), _compact(v[:, :, take_sink:, :])
            zs = torch.zeros((self.num_kv_heads, loc_add), device=device, dtype=torch.float32)
            ze = torch.zeros((self.num_kv_heads, loc_add), device=device, dtype=torch.int32)
            if self.local_k is None:
                self.local_k, self.local_v = lk, lv
                self.local_hh_score, self.local_hh_exp = zs, ze
            else:
                assert self.local_v is not None and self.local_hh_score is not None and self.local_hh_exp is not None
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)
                self.local_hh_score = torch.cat([self.local_hh_score, zs], dim=1)
                self.local_hh_exp = torch.cat([self.local_hh_exp, ze], dim=1)
        else:
            self._last_loc_add = 0

    def append_local_surprisal(self, chunk_surprisal: torch.Tensor) -> None:
        if self._last_loc_add <= 0:
            return
        s_add = _compact(chunk_surprisal[-self._last_loc_add :].to(dtype=torch.float32).unsqueeze(0))
        if self.local_surprisal is None:
            self.local_surprisal = s_add
        else:
            self.local_surprisal = torch.cat([self.local_surprisal, s_add], dim=1)

    def extract_page_local_salience(self, B: int) -> Optional[torch.Tensor]:
        if self.local_hh_score is None or self.local_hh_exp is None or self.local_hh_score.shape[1] < B:
            return None
        return self.local_hh_score[:, :B] / self.local_hh_exp[:, :B].to(torch.float32).clamp(min=1.0)

    def _record_causal_page_q2(self, q_rope: torch.Tensor, pos_ids: torch.Tensor, scaling: float) -> None:
        """Record per-subpage query energy strictly from queries belonging to each subpage (100% T4 blind)."""
        if self.local_page_q2 is None or self.local_page_qcnt is None or self.eff_page_size <= 0:
            return
        H_kv = self.num_kv_heads
        G = self.num_q_heads // H_kv
        q_len = q_rope.shape[2]
        q_g = q_rope[0].view(H_kv, G, q_len, self.head_dim).to(torch.float32) * float(scaling)
        q2_tok = (q_g * q_g).mean(dim=1)  # [H_kv, q_len, d_h]
        p_sub = pos_ids.reshape(-1)[:q_len]
        sp_ids = torch.div(p_sub.to(torch.int64) - int(self.n_sink), int(self.eff_page_size), rounding_mode="floor")
        valid = (sp_ids >= int(self.pages_folded)) & (sp_ids < int(self.pages_folded) + self._q2_ring_slots)
        if not bool(valid.any()):
            return
        for sp_val in torch.unique(sp_ids[valid]).detach().to("cpu").tolist():
            sp_int = int(sp_val)
            slot = sp_int % self._q2_ring_slots
            m = sp_ids == sp_int
            cnt = int(m.sum().item())
            q2_add = q2_tok[:, m, :].sum(dim=1)
            cur_f32 = self.local_page_q2[slot].to(torch.float32) + q2_add
            self.local_page_q2[slot] = cur_f32.clamp(max=65000.0).to(torch.float16)
            self.local_page_qcnt[slot] = self.local_page_qcnt[slot] + cnt

    def _update_prefold_local_hh(
        self,
        q_rope: torch.Tensor,
        k_all: torch.Tensor,
        past_len: int,
        scaling: float,
        local_offset: int,
        q_tile: int = 128,
    ) -> None:
        """Detached bounded-horizon H2O mass accumulator pre-fold (preserves 0-ULP sdpa_fn parity!)."""
        if self.local_hh_score is None or self.local_hh_exp is None:
            return
        _, H_q, Q, d_h = q_rope.shape
        _, H_kv, C, _ = k_all.shape
        if local_offset >= C:
            return
        G = H_q // H_kv
        device = q_rope.device
        q_g = q_rope[0].view(H_kv, G, Q, d_h).to(torch.float32)
        k_t = k_all[0].to(torch.float32).transpose(1, 2)
        k_loc_idx = torch.arange(local_offset, C, device=device)

        for q0 in range(0, Q, q_tile):
            q1 = min(Q, q0 + q_tile)
            qt = q1 - q0
            if ((past_len + q1 - 1) - local_offset < 1) or ((past_len + q0) - (C - 1) > self.hh_horizon):
                continue
            q_col = torch.arange(q0, q1, device=device) + past_len
            delta = q_col.unsqueeze(1) - k_loc_idx.unsqueeze(0)
            valid_band = (delta >= 1) & (delta <= self.hh_horizon)
            if not bool(valid_band.any()):
                continue
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
            logits = torch.bmm(q_blk, k_t).view(H_kv, G, qt, C) * float(scaling)
            if Q > 1:
                k_idx = torch.arange(C, device=device)
                logits = logits.masked_fill((k_idx[None, :] > q_col[:, None])[None, None, :, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            p_loc = probs[:, :, :, local_offset:].mean(dim=1) * valid_band.unsqueeze(0).to(torch.float32)
            self.local_hh_score.add_(p_loc.sum(dim=1))
            self.local_hh_exp.add_(valid_band.sum(dim=0, keepdim=True).to(torch.int32).expand(H_kv, -1))

    def apply_v2_consensus_fold_page(
        self,
        B: int,
        run_starts: np.ndarray,
        run_lens: np.ndarray,
        run_prios: np.ndarray,
    ) -> None:
        """
        Single-pass Context Folding 2.0 page fold:
          1. Joint Priority Admission into Shared Adaptive Viterbi Clause Core (Nested-Prefix Layer-0 safe).
          2. Disjoint Head-Private Age-Normalized H2O Heavy-Hitter update.
          3. Single batched fold of (page drops + evicted Core + evicted Private HH) into V2FoldedBulkState!
        """
        assert self.local_k is not None and self.local_v is not None
        assert self.local_hh_score is not None and self.local_hh_exp is not None
        device = self.local_k.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2
        next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
        next_end = next_start + B
        bulk = self._ensure_bulk_state(device)

        if self.local_page_q2 is not None and self.local_page_qcnt is not None:
            sp_slot = int(self.pages_folded) % self._q2_ring_slots
            qcnt = int(self.local_page_qcnt[sp_slot].item())
            if qcnt > 0:
                bulk.update_query_energy(self.local_page_q2[sp_slot], qcnt)
            self.local_page_q2[sp_slot].zero_()
            self.local_page_qcnt[sp_slot] = 0

        k_page_bf16 = self.local_k[:, :, :B, :]
        v_page_bf16 = self.local_v[:, :, :B, :]
        k_page_f32 = k_page_bf16[0].to(torch.float32)
        v_page_f32 = v_page_bf16[0].to(torch.float32)

        adm = joint_admit_clauses(
            self.core_pos,
            self.core_prio,
            self.core_gid,
            run_starts,
            run_lens,
            run_prios,
            page_start=next_start,
            B=B,
            core_cap=self.core_cap,
            next_gid_base=self._next_gid,
            F_ref=next_end,
            age_slope=float(self.cfg.age_slope),
        )
        self._next_gid = int(adm["next_gid"])
        keep_old_mask: np.ndarray = adm["keep_old_mask"]
        keep_old_idx: np.ndarray = adm["keep_old_idx"]
        admit_new_mask: np.ndarray = adm["admit_new_mask"]
        admit_new_idx: np.ndarray = adm["admit_new_idx"]

        evict_parts_k: list[torch.Tensor] = []
        evict_parts_v: list[torch.Tensor] = []
        evict_parts_pos: list[torch.Tensor] = []
        evict_parts_w: list[torch.Tensor] = []

        ln_a = math.log(max(1e-6, min(1.0, float(self.cfg.alpha))))

        n_old_core = self.active_core_len
        if n_old_core > 0 and not bool(keep_old_mask.all()):
            assert self.core_pos is not None
            ev_idx = np.flatnonzero(~keep_old_mask).astype(np.int64)
            ev_t = torch.from_numpy(ev_idx).to(device=device, dtype=torch.long)
            if self.use_q4:
                assert self.core_k_q4 is not None and self.core_k_scale is not None
                assert self.core_v_q4 is not None and self.core_v_scale is not None
                ek = dequantize_rht4_unrotated(
                    self.core_k_q4.index_select(1, ev_t),
                    self.core_k_scale.index_select(1, ev_t),
                    layer_id=self.layer_idx,
                    stream=0,
                )
                ev = dequantize_rht4_unrotated(
                    self.core_v_q4.index_select(1, ev_t),
                    self.core_v_scale.index_select(1, ev_t),
                    layer_id=self.layer_idx,
                    stream=1,
                )
            else:
                assert self.core_k_bf16 is not None and self.core_v_bf16 is not None
                ek = self.core_k_bf16[0].index_select(1, ev_t).to(torch.float32)
                ev = self.core_v_bf16[0].index_select(1, ev_t).to(torch.float32)
            epos = torch.from_numpy(self.core_pos[0, ev_idx]).to(device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, -1)
            eage = ((next_end - 1) - epos.to(torch.float32)).clamp(min=0.0)
            ew = torch.exp(eage * ln_a)
            evict_parts_k.append(ek)
            evict_parts_v.append(ev)
            evict_parts_pos.append(epos)
            evict_parts_w.append(ew)

        if self.core_cap > 0 and (keep_old_idx.size > 0 or admit_new_idx.size > 0):
            kept_t = torch.from_numpy(keep_old_idx).to(device=device, dtype=torch.long) if keep_old_idx.size > 0 else None
            new_t = torch.from_numpy(admit_new_idx).to(device=device, dtype=torch.long) if admit_new_idx.size > 0 else None

            if self.use_q4:
                kq_list, ks_list, vq_list, vs_list = [], [], [], []
                if kept_t is not None and self.core_k_q4 is not None:
                    assert self.core_k_scale is not None and self.core_v_q4 is not None and self.core_v_scale is not None
                    kq_list.append(self.core_k_q4.index_select(1, kept_t))
                    ks_list.append(self.core_k_scale.index_select(1, kept_t))
                    vq_list.append(self.core_v_q4.index_select(1, kept_t))
                    vs_list.append(self.core_v_scale.index_select(1, kept_t))
                if new_t is not None:
                    nk, nks = quantize_rht4(k_page_f32.index_select(1, new_t), layer_id=self.layer_idx, stream=0)
                    nv, nvs = quantize_rht4(v_page_f32.index_select(1, new_t), layer_id=self.layer_idx, stream=1)
                    kq_list.append(nk)
                    ks_list.append(nks)
                    vq_list.append(nv)
                    vs_list.append(nvs)
                self.core_k_q4 = (kq_list[0] if len(kq_list) == 1 else torch.cat(kq_list, dim=1)).contiguous()
                self.core_k_scale = (ks_list[0] if len(ks_list) == 1 else torch.cat(ks_list, dim=1)).contiguous()
                self.core_v_q4 = (vq_list[0] if len(vq_list) == 1 else torch.cat(vq_list, dim=1)).contiguous()
                self.core_v_scale = (vs_list[0] if len(vs_list) == 1 else torch.cat(vs_list, dim=1)).contiguous()
            else:
                kb_list, vb_list = [], []
                if kept_t is not None and self.core_k_bf16 is not None:
                    assert self.core_v_bf16 is not None
                    kb_list.append(self.core_k_bf16.index_select(2, kept_t))
                    vb_list.append(self.core_v_bf16.index_select(2, kept_t))
                if new_t is not None:
                    kb_list.append(k_page_bf16.index_select(2, new_t))
                    vb_list.append(v_page_bf16.index_select(2, new_t))
                self.core_k_bf16 = (kb_list[0] if len(kb_list) == 1 else torch.cat(kb_list, dim=2)).contiguous()
                self.core_v_bf16 = (vb_list[0] if len(vb_list) == 1 else torch.cat(vb_list, dim=2)).contiguous()

            pos_parts, prio_parts, gid_parts = [], [], []
            if keep_old_idx.size > 0 and self.core_pos is not None and self.core_prio is not None and self.core_gid is not None:
                pos_parts.append(self.core_pos[:, keep_old_idx])
                prio_parts.append(self.core_prio[:, keep_old_idx])
                gid_parts.append(self.core_gid[:, keep_old_idx])
            if admit_new_idx.size > 0:
                pos_parts.append(adm["admit_new_pos"][None, :])
                prio_parts.append(adm["admit_new_prio"][None, :])
                gid_parts.append(adm["admit_new_gid"][None, :])
            self.core_pos = np.ascontiguousarray(np.concatenate(pos_parts, axis=1) if len(pos_parts) > 1 else pos_parts[0])
            self.core_prio = np.ascontiguousarray(np.concatenate(prio_parts, axis=1) if len(prio_parts) > 1 else prio_parts[0])
            self.core_gid = np.ascontiguousarray(np.concatenate(gid_parts, axis=1) if len(gid_parts) > 1 else gid_parts[0])
        else:
            self.core_k_bf16 = self.core_v_bf16 = None
            self.core_k_q4 = self.core_k_scale = self.core_v_q4 = self.core_v_scale = None
            self.core_pos = self.core_prio = self.core_gid = None

        if n_old_core > 0 and not bool(keep_old_mask.all()):
            self.compactions += 1

        rem_idx_np = np.flatnonzero(~admit_new_mask).astype(np.int64)
        n_rem_page = int(rem_idx_np.size)
        if self.hh_cap > 0 and n_rem_page > 0:
            rem_t = torch.from_numpy(rem_idx_np).to(device=device, dtype=torch.long)
            rem_k_f32 = k_page_f32.index_select(1, rem_t)
            rem_v_f32 = v_page_f32.index_select(1, rem_t)
            rem_sc = self.local_hh_score[:, :B].index_select(1, rem_t)
            rem_ex = self.local_hh_exp[:, :B].index_select(1, rem_t)
            rem_pos = (rem_t.to(torch.int32) + int(next_start)).unsqueeze(0).expand(H_kv, n_rem_page)

            n_old_hh = self.active_hh_len
            if n_old_hh == 0:
                total_cand = n_rem_page
                if total_cand <= self.hh_cap:
                    if self.use_q4:
                        self.hh_k_q4, self.hh_k_scale = quantize_rht4(rem_k_f32, layer_id=self.layer_idx, stream=0)
                        self.hh_v_q4, self.hh_v_scale = quantize_rht4(rem_v_f32, layer_id=self.layer_idx, stream=1)
                    else:
                        self.hh_k_bf16 = k_page_bf16.index_select(2, rem_t).contiguous()
                        self.hh_v_bf16 = v_page_bf16.index_select(2, rem_t).contiguous()
                    self.hh_pos = rem_pos.contiguous()
                    self.hh_cum_score = rem_sc.contiguous()
                    self.hh_exposure = rem_ex.contiguous()
                else:
                    rates = rem_sc / rem_ex.to(torch.float32).clamp(min=1.0)
                    top_i = torch.topk(rates, k=self.hh_cap, dim=-1, largest=True, sorted=False).indices
                    top_i, _ = torch.sort(top_i, dim=-1)
                    keep_mask_hh = torch.zeros((H_kv, total_cand), device=device, dtype=torch.bool)
                    keep_mask_hh.scatter_(1, top_i, True)
                    drop_w = (~keep_mask_hh).to(torch.float32)

                    d_age = ((next_end - 1) - rem_pos.to(torch.float32)).clamp(min=0.0)
                    evict_parts_k.append(rem_k_f32)
                    evict_parts_v.append(rem_v_f32)
                    evict_parts_pos.append(rem_pos.to(torch.int64))
                    evict_parts_w.append(torch.exp(d_age * ln_a) * drop_w)

                    g_d = top_i.unsqueeze(-1).expand(H_kv, self.hh_cap, d_h)
                    kept_k = torch.gather(rem_k_f32, 1, g_d)
                    kept_v = torch.gather(rem_v_f32, 1, g_d)
                    if self.use_q4:
                        self.hh_k_q4, self.hh_k_scale = quantize_rht4(kept_k, layer_id=self.layer_idx, stream=0)
                        self.hh_v_q4, self.hh_v_scale = quantize_rht4(kept_v, layer_id=self.layer_idx, stream=1)
                    else:
                        self.hh_k_bf16 = kept_k.to(self.kv_dtype).unsqueeze(0).contiguous()
                        self.hh_v_bf16 = kept_v.to(self.kv_dtype).unsqueeze(0).contiguous()
                    self.hh_pos = torch.gather(rem_pos, 1, top_i).contiguous()
                    self.hh_cum_score = torch.gather(rem_sc, 1, top_i).contiguous()
                    self.hh_exposure = torch.gather(rem_ex, 1, top_i).contiguous()
            else:
                assert self.hh_pos is not None and self.hh_cum_score is not None and self.hh_exposure is not None
                cand_pos = torch.cat([self.hh_pos, rem_pos], dim=1)
                cand_sc = torch.cat([self.hh_cum_score, rem_sc], dim=1)
                cand_ex = torch.cat([self.hh_exposure, rem_ex], dim=1)
                total_cand = n_old_hh + n_rem_page

                if total_cand <= self.hh_cap:
                    if self.use_q4:
                        assert self.hh_k_q4 is not None and self.hh_k_scale is not None
                        assert self.hh_v_q4 is not None and self.hh_v_scale is not None
                        nkq, nks = quantize_rht4(rem_k_f32, layer_id=self.layer_idx, stream=0)
                        nvq, nvs = quantize_rht4(rem_v_f32, layer_id=self.layer_idx, stream=1)
                        self.hh_k_q4 = torch.cat([self.hh_k_q4, nkq], dim=1).contiguous()
                        self.hh_k_scale = torch.cat([self.hh_k_scale, nks], dim=1).contiguous()
                        self.hh_v_q4 = torch.cat([self.hh_v_q4, nvq], dim=1).contiguous()
                        self.hh_v_scale = torch.cat([self.hh_v_scale, nvs], dim=1).contiguous()
                    else:
                        assert self.hh_k_bf16 is not None and self.hh_v_bf16 is not None
                        self.hh_k_bf16 = torch.cat([self.hh_k_bf16, k_page_bf16.index_select(2, rem_t)], dim=2).contiguous()
                        self.hh_v_bf16 = torch.cat([self.hh_v_bf16, v_page_bf16.index_select(2, rem_t)], dim=2).contiguous()
                    self.hh_pos = cand_pos.contiguous()
                    self.hh_cum_score = cand_sc.contiguous()
                    self.hh_exposure = cand_ex.contiguous()
                else:
                    rates = cand_sc / cand_ex.to(torch.float32).clamp(min=1.0)
                    top_i = torch.topk(rates, k=self.hh_cap, dim=-1, largest=True, sorted=False).indices
                    top_i, _ = torch.sort(top_i, dim=-1)
                    keep_mask_hh = torch.zeros((H_kv, total_cand), device=device, dtype=torch.bool)
                    keep_mask_hh.scatter_(1, top_i, True)
                    drop_mask_old = ~keep_mask_hh[:, :n_old_hh]
                    drop_mask_new = ~keep_mask_hh[:, n_old_hh:]

                    if bool(drop_mask_new.any()):
                        d_age_new = ((next_end - 1) - rem_pos.to(torch.float32)).clamp(min=0.0)
                        evict_parts_k.append(rem_k_f32)
                        evict_parts_v.append(rem_v_f32)
                        evict_parts_pos.append(rem_pos.to(torch.int64))
                        evict_parts_w.append(torch.exp(d_age_new * ln_a) * drop_mask_new.to(torch.float32))

                    if bool(drop_mask_old.any()):
                        if self.use_q4:
                            assert self.hh_k_q4 is not None and self.hh_k_scale is not None
                            assert self.hh_v_q4 is not None and self.hh_v_scale is not None
                            old_k_f32 = dequantize_rht4_unrotated(self.hh_k_q4, self.hh_k_scale, layer_id=self.layer_idx, stream=0)
                            old_v_f32 = dequantize_rht4_unrotated(self.hh_v_q4, self.hh_v_scale, layer_id=self.layer_idx, stream=1)
                        else:
                            assert self.hh_k_bf16 is not None and self.hh_v_bf16 is not None
                            old_k_f32 = self.hh_k_bf16[0].to(torch.float32)
                            old_v_f32 = self.hh_v_bf16[0].to(torch.float32)
                        d_age_old = ((next_end - 1) - self.hh_pos.to(torch.float32)).clamp(min=0.0)
                        evict_parts_k.append(old_k_f32)
                        evict_parts_v.append(old_v_f32)
                        evict_parts_pos.append(self.hh_pos.to(torch.int64))
                        evict_parts_w.append(torch.exp(d_age_old * ln_a) * drop_mask_old.to(torch.float32))

                    if self.use_q4:
                        assert self.hh_k_q4 is not None and self.hh_k_scale is not None
                        assert self.hh_v_q4 is not None and self.hh_v_scale is not None
                        nkq, nks = quantize_rht4(rem_k_f32, layer_id=self.layer_idx, stream=0)
                        nvq, nvs = quantize_rht4(rem_v_f32, layer_id=self.layer_idx, stream=1)
                        all_kq = torch.cat([self.hh_k_q4, nkq], dim=1)
                        all_ks = torch.cat([self.hh_k_scale, nks], dim=1)
                        all_vq = torch.cat([self.hh_v_q4, nvq], dim=1)
                        all_vs = torch.cat([self.hh_v_scale, nvs], dim=1)
                        g_q = top_i.unsqueeze(-1).expand(H_kv, self.hh_cap, half)
                        self.hh_k_q4 = torch.gather(all_kq, 1, g_q).contiguous()
                        self.hh_k_scale = torch.gather(all_ks, 1, top_i).contiguous()
                        self.hh_v_q4 = torch.gather(all_vq, 1, g_q).contiguous()
                        self.hh_v_scale = torch.gather(all_vs, 1, top_i).contiguous()
                    else:
                        assert self.hh_k_bf16 is not None and self.hh_v_bf16 is not None
                        all_kb = torch.cat([self.hh_k_bf16, k_page_bf16.index_select(2, rem_t)], dim=2)
                        all_vb = torch.cat([self.hh_v_bf16, v_page_bf16.index_select(2, rem_t)], dim=2)
                        g_b = top_i.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, self.hh_cap, d_h)
                        self.hh_k_bf16 = torch.gather(all_kb, 2, g_b).contiguous()
                        self.hh_v_bf16 = torch.gather(all_vb, 2, g_b).contiguous()
                    self.hh_pos = torch.gather(cand_pos, 1, top_i).contiguous()
                    self.hh_cum_score = torch.gather(cand_sc, 1, top_i).contiguous()
                    self.hh_exposure = torch.gather(cand_ex, 1, top_i).contiguous()
        elif n_rem_page > 0:
            rem_t = torch.from_numpy(rem_idx_np).to(device=device, dtype=torch.long)
            rem_pos = (rem_t.to(torch.int64) + int(next_start)).unsqueeze(0).expand(H_kv, n_rem_page)
            d_age = ((next_end - 1) - rem_pos.to(torch.float32)).clamp(min=0.0)
            evict_parts_k.append(k_page_f32.index_select(1, rem_t))
            evict_parts_v.append(v_page_f32.index_select(1, rem_t))
            evict_parts_pos.append(rem_pos)
            evict_parts_w.append(torch.exp(d_age * ln_a))

        gamma_B = torch.full((H_kv,), float(self.cfg.alpha) ** B, device=device, dtype=torch.float32)
        cur_rep_page = (next_start - self.n_sink) // self.replay_page_size if bulk.m_pages > 0 else None
        if evict_parts_k:
            K_fold = evict_parts_k[0] if len(evict_parts_k) == 1 else torch.cat(evict_parts_k, dim=1)
            V_fold = evict_parts_v[0] if len(evict_parts_v) == 1 else torch.cat(evict_parts_v, dim=1)
            P_fold = evict_parts_pos[0] if len(evict_parts_pos) == 1 else torch.cat(evict_parts_pos, dim=1)
            W_fold = evict_parts_w[0] if len(evict_parts_w) == 1 else torch.cat(evict_parts_w, dim=1)
        else:
            K_fold = k_page_f32[:, :0, :]
            V_fold = v_page_f32[:, :0, :]
            P_fold = torch.empty((H_kv, 0), device=device, dtype=torch.int64)
            W_fold = torch.empty((H_kv, 0), device=device, dtype=torch.float32)

        v2_fold_tokens(
            bulk,
            K_fold,
            V_fold,
            P_fold,
            W_fold,
            gamma_B,
            self.cfg,
            n_sink=self.n_sink,
            replay_page_size=self.replay_page_size,
            current_replay_page=cur_rep_page,
            detached_pages=self.replayed_pages,
        )

        self.local_k = _compact(self.local_k[:, :, B:, :])
        self.local_v = _compact(self.local_v[:, :, B:, :])
        self.local_hh_score = _compact(self.local_hh_score[:, B:])
        self.local_hh_exp = _compact(self.local_hh_exp[:, B:])
        if self.local_surprisal is not None:
            self.local_surprisal = _compact(self.local_surprisal[:, B:])

        self.fold_watermark = next_end
        self.pages_folded += 1
        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()

    def _worst_case_non_tier1_bytes(self) -> int:
        """Full worst-case Tier-0 (sink + full eff_window + full local aux) + Tier-2 folded bytes."""
        live_bulk = self.bulk_state.live_bytes() if self.bulk_state is not None else 0
        return (
            int(self.spec["sink_kv_bytes"])
            + int(self.spec["local_kv_bytes"])
            + int(self.spec["local_aux_bytes"])
            + max(int(self.spec["folded_state_bytes"]), live_bulk)
        )

    def max_affordable_replay_pages(self) -> int:
        page_bytes = self.replay_page_size * self.bytes_per_kv_token
        if page_bytes <= 0:
            return 0
        cur_non_tier1 = (
            self.live_retained_bytes()
            - self._tier1_live_bytes()
            - _obj_bytes(self.replay_k)
            - _obj_bytes(self.replay_v)
        )
        reserved_non_tier1 = max(cur_non_tier1, self._worst_case_non_tier1_bytes())
        avail = max(0, int(self.spec["total_bytes"]) - reserved_non_tier1)
        return avail // page_bytes

    def prepare_replay_arena(self, selected_pages: list[int]) -> None:
        self.replay_k = None
        self.replay_v = None
        self.replayed_pages = set(int(p) for p in selected_pages)
        if not self.replayed_pages:
            self.core_cap = self.base_core_cap
            self.hh_cap = self.base_hh_cap
            self.eff_sparse_cap = self.base_core_cap + self.base_hh_cap
            if self.bulk_state is not None:
                self.bulk_state.refresh_cumulant_cache(self.cfg, detached_pages=None)
            return

        device = self.sink_k.device if self.sink_k is not None else (self.local_k.device if self.local_k is not None else torch.device("cpu"))
        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2

        if self.active_core_len > 0 and self.core_pos is not None:
            c_pages = (self.core_pos[0] - self.n_sink) // self.replay_page_size
            keep_c = np.array([int(p) not in self.replayed_pages for p in c_pages], dtype=bool)
            if not bool(keep_c.all()):
                k_idx = np.flatnonzero(keep_c).astype(np.int64)
                if k_idx.size == 0:
                    self.core_k_bf16 = self.core_v_bf16 = None
                    self.core_k_q4 = self.core_k_scale = self.core_v_q4 = self.core_v_scale = None
                    self.core_pos = self.core_prio = self.core_gid = None
                else:
                    kt = torch.from_numpy(k_idx).to(device=device, dtype=torch.long)
                    if self.use_q4 and self.core_k_q4 is not None:
                        assert self.core_k_scale is not None and self.core_v_q4 is not None and self.core_v_scale is not None
                        self.core_k_q4 = self.core_k_q4.index_select(1, kt).contiguous()
                        self.core_k_scale = self.core_k_scale.index_select(1, kt).contiguous()
                        self.core_v_q4 = self.core_v_q4.index_select(1, kt).contiguous()
                        self.core_v_scale = self.core_v_scale.index_select(1, kt).contiguous()
                    elif self.core_k_bf16 is not None:
                        assert self.core_v_bf16 is not None
                        self.core_k_bf16 = self.core_k_bf16.index_select(2, kt).contiguous()
                        self.core_v_bf16 = self.core_v_bf16.index_select(2, kt).contiguous()
                    assert self.core_prio is not None and self.core_gid is not None
                    self.core_pos = np.ascontiguousarray(self.core_pos[:, k_idx])
                    self.core_prio = np.ascontiguousarray(self.core_prio[:, k_idx])
                    self.core_gid = np.ascontiguousarray(self.core_gid[:, k_idx])

        needed_replay_bytes = len(self.replayed_pages) * self.replay_page_size * self.bytes_per_kv_token
        bulk = self._ensure_bulk_state(device)
        cur_non_tier1 = self.live_retained_bytes() - self._tier1_live_bytes()
        reserved_non_tier1 = max(cur_non_tier1, self._worst_case_non_tier1_bytes())
        allowed_tier1_bytes = max(0, int(self.spec["total_bytes"]) - reserved_non_tier1 - needed_replay_bytes)

        ev_k_list: list[torch.Tensor] = []
        ev_v_list: list[torch.Tensor] = []
        ev_pos_list: list[torch.Tensor] = []
        ev_w_list: list[torch.Tensor] = []

        cur_hh_len = self.active_hh_len
        hh_slot_bytes = int(self.spec["hh_slot_total_bytes"])
        core_slot_bytes = int(self.spec["core_slot_total_bytes"])

        # Persist reduced Tier-1 caps so subsequent query prefill & decode folds NEVER breach budget!
        reduced_hh_cap = min(
            self.base_hh_cap,
            int(allowed_tier1_bytes * (1.0 - float(self.cfg.v2_core_fraction))) // max(1, hh_slot_bytes),
        )
        rem_for_core_cap = max(0, allowed_tier1_bytes - reduced_hh_cap * hh_slot_bytes)
        reduced_core_cap = min(self.base_core_cap, rem_for_core_cap // max(1, core_slot_bytes))
        self.hh_cap = int(reduced_hh_cap)
        self.core_cap = int(reduced_core_cap)
        self.eff_sparse_cap = self.core_cap + self.hh_cap

        target_hh_len = min(cur_hh_len, self.hh_cap)
        if cur_hh_len > 0 and self.hh_pos is not None and self.hh_cum_score is not None and self.hh_exposure is not None:
            hh_pages = torch.div(self.hh_pos.to(torch.int64) - self.n_sink, self.replay_page_size, rounding_mode="floor")
            in_rep = torch.zeros_like(hh_pages, dtype=torch.bool)
            for rp in self.replayed_pages:
                in_rep |= (hh_pages == int(rp))
            max_non_rep_min = int((~in_rep).sum(dim=-1).min().item())
            keep_hh_k = min(target_hh_len, max_non_rep_min)

            if keep_hh_k < cur_hh_len:
                rates = self.hh_cum_score / self.hh_exposure.to(torch.float32).clamp(min=1.0)
                rates = rates.masked_fill(in_rep, float("-inf"))
                if keep_hh_k > 0:
                    top_i = torch.topk(rates, k=keep_hh_k, dim=-1, largest=True, sorted=False).indices
                    top_i, _ = torch.sort(top_i, dim=-1)
                    km = torch.zeros((H_kv, cur_hh_len), device=device, dtype=torch.bool)
                    km.scatter_(1, top_i, True)
                else:
                    top_i = None
                    km = torch.zeros((H_kv, cur_hh_len), device=device, dtype=torch.bool)

                fold_hh_mask = (~km) & (~in_rep)
                if bool(fold_hh_mask.any()):
                    if self.use_q4:
                        assert self.hh_k_q4 is not None and self.hh_k_scale is not None
                        assert self.hh_v_q4 is not None and self.hh_v_scale is not None
                        ok = dequantize_rht4_unrotated(self.hh_k_q4, self.hh_k_scale, layer_id=self.layer_idx, stream=0)
                        ov = dequantize_rht4_unrotated(self.hh_v_q4, self.hh_v_scale, layer_id=self.layer_idx, stream=1)
                    else:
                        assert self.hh_k_bf16 is not None and self.hh_v_bf16 is not None
                        ok = self.hh_k_bf16[0].to(torch.float32)
                        ov = self.hh_v_bf16[0].to(torch.float32)
                    ev_k_list.append(ok)
                    ev_v_list.append(ov)
                    ev_pos_list.append(self.hh_pos.to(torch.int64))
                    ev_w_list.append(fold_hh_mask.to(torch.float32))

                if keep_hh_k > 0 and top_i is not None:
                    if self.use_q4:
                        assert self.hh_k_q4 is not None and self.hh_k_scale is not None
                        assert self.hh_v_q4 is not None and self.hh_v_scale is not None
                        gq = top_i.unsqueeze(-1).expand(H_kv, keep_hh_k, half)
                        self.hh_k_q4 = torch.gather(self.hh_k_q4, 1, gq).contiguous()
                        self.hh_k_scale = torch.gather(self.hh_k_scale, 1, top_i).contiguous()
                        self.hh_v_q4 = torch.gather(self.hh_v_q4, 1, gq).contiguous()
                        self.hh_v_scale = torch.gather(self.hh_v_scale, 1, top_i).contiguous()
                    else:
                        assert self.hh_k_bf16 is not None and self.hh_v_bf16 is not None
                        gb = top_i.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, keep_hh_k, d_h)
                        self.hh_k_bf16 = torch.gather(self.hh_k_bf16, 2, gb).contiguous()
                        self.hh_v_bf16 = torch.gather(self.hh_v_bf16, 2, gb).contiguous()
                    self.hh_pos = torch.gather(self.hh_pos, 1, top_i).contiguous()
                    self.hh_cum_score = torch.gather(self.hh_cum_score, 1, top_i).contiguous()
                    self.hh_exposure = torch.gather(self.hh_exposure, 1, top_i).contiguous()
                else:
                    self.hh_k_bf16 = self.hh_v_bf16 = None
                    self.hh_k_q4 = self.hh_k_scale = self.hh_v_q4 = self.hh_v_scale = None
                    self.hh_pos = self.hh_cum_score = self.hh_exposure = None

        target_core_len = self.core_cap
        if self.active_core_len > target_core_len and self.core_pos is not None and self.core_prio is not None and self.core_gid is not None:
            adm_trim = joint_admit_clauses(
                self.core_pos,
                self.core_prio,
                self.core_gid,
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
                page_start=self.fold_watermark,
                B=0,
                core_cap=target_core_len,
                next_gid_base=self._next_gid,
                F_ref=self.fold_watermark,
                age_slope=float(self.cfg.age_slope),
            )
            km_c = adm_trim["keep_old_mask"]
            ki_c = adm_trim["keep_old_idx"]
            if not bool(km_c.all()):
                ev_c = np.flatnonzero(~km_c).astype(np.int64)
                ev_ct = torch.from_numpy(ev_c).to(device=device, dtype=torch.long)
                if self.use_q4:
                    assert self.core_k_q4 is not None and self.core_k_scale is not None
                    assert self.core_v_q4 is not None and self.core_v_scale is not None
                    ck = dequantize_rht4_unrotated(self.core_k_q4.index_select(1, ev_ct), self.core_k_scale.index_select(1, ev_ct), layer_id=self.layer_idx, stream=0)
                    cv = dequantize_rht4_unrotated(self.core_v_q4.index_select(1, ev_ct), self.core_v_scale.index_select(1, ev_ct), layer_id=self.layer_idx, stream=1)
                else:
                    assert self.core_k_bf16 is not None and self.core_v_bf16 is not None
                    ck = self.core_k_bf16[0].index_select(1, ev_ct).to(torch.float32)
                    cv = self.core_v_bf16[0].index_select(1, ev_ct).to(torch.float32)
                cpos = torch.from_numpy(self.core_pos[0, ev_c]).to(device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, -1)
                ev_k_list.append(ck)
                ev_v_list.append(cv)
                ev_pos_list.append(cpos)
                ev_w_list.append(torch.ones((H_kv, ev_c.size), device=device, dtype=torch.float32))

                if ki_c.size > 0:
                    kt = torch.from_numpy(ki_c).to(device=device, dtype=torch.long)
                    if self.use_q4 and self.core_k_q4 is not None:
                        assert self.core_k_scale is not None and self.core_v_q4 is not None and self.core_v_scale is not None
                        self.core_k_q4 = self.core_k_q4.index_select(1, kt).contiguous()
                        self.core_k_scale = self.core_k_scale.index_select(1, kt).contiguous()
                        self.core_v_q4 = self.core_v_q4.index_select(1, kt).contiguous()
                        self.core_v_scale = self.core_v_scale.index_select(1, kt).contiguous()
                    elif self.core_k_bf16 is not None:
                        assert self.core_v_bf16 is not None
                        self.core_k_bf16 = self.core_k_bf16.index_select(2, kt).contiguous()
                        self.core_v_bf16 = self.core_v_bf16.index_select(2, kt).contiguous()
                    self.core_pos = np.ascontiguousarray(self.core_pos[:, ki_c])
                    self.core_prio = np.ascontiguousarray(self.core_prio[:, ki_c])
                    self.core_gid = np.ascontiguousarray(self.core_gid[:, ki_c])
                else:
                    self.core_k_bf16 = self.core_v_bf16 = None
                    self.core_k_q4 = self.core_k_scale = self.core_v_q4 = self.core_v_scale = None
                    self.core_pos = self.core_prio = self.core_gid = None

        if ev_k_list:
            v2_fold_tokens(
                bulk,
                torch.cat(ev_k_list, dim=1),
                torch.cat(ev_v_list, dim=1),
                torch.cat(ev_pos_list, dim=1),
                torch.cat(ev_w_list, dim=1),
                torch.ones((H_kv,), device=device, dtype=torch.float32),
                self.cfg,
                n_sink=self.n_sink,
                replay_page_size=self.replay_page_size,
                current_replay_page=None,
                detached_pages=self.replayed_pages,
            )
        else:
            bulk.refresh_cumulant_cache(self.cfg, detached_pages=self.replayed_pages)

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            k_ctx = torch.cat([self.sink_k, k_rope], dim=2)
            v_ctx = torch.cat([self.sink_v, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        k_rec = _compact(k_rope[:, :, warm_len:, :].detach())
        v_rec = _compact(v[:, :, warm_len:, :].detach())
        if self.replay_k is None:
            self.replay_k = k_rec
            self.replay_v = v_rec
        else:
            assert self.replay_v is not None
            self.replay_k = torch.cat([self.replay_k, k_rec], dim=2).contiguous()
            self.replay_v = torch.cat([self.replay_v, v_rec], dim=2).contiguous()

        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        device = q_rope.device
        H_kv, H_q, d_h = self.num_kv_heads, self.num_q_heads, self.head_dim
        G = H_q // H_kv
        orig_dtype = q_rope.dtype

        past_bf_pre = self.active_sink_len + self.active_local_len
        self._append_incoming(k_rope, v)
        self.committed_pos += q_len
        self._record_causal_page_q2(q_rope, pos_ids, scaling)

        total_exact = self.active_sink_len + self.active_sp_len + self.active_local_len
        if total_exact > self.peak_kv_tokens:
            self.peak_kv_tokens = total_exact

        if self.fold_watermark == 0:
            parts_k, parts_v = [], []
            if self.sink_k is not None and self.sink_k.shape[2] > 0:
                assert self.sink_v is not None
                parts_k.append(self.sink_k)
                parts_v.append(self.sink_v)
            if self.local_k is not None and self.local_k.shape[2] > 0:
                assert self.local_v is not None
                parts_k.append(self.local_k)
                parts_v.append(self.local_v)
            k_all = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=2)
            v_all = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=2)
            if past_bf_pre == 0:
                attn_out, _ = sdpa_fn(
                    attn_module, q_rope, k_all, v_all, attention_mask, dropout=0.0, scaling=scaling
                )
            else:
                mask = _causal_chunk_mask(q_len, past_bf_pre, device, q_rope.dtype)
                attn_out, _ = sdpa_fn(
                    attn_module, q_rope, k_all, v_all, mask, dropout=0.0, scaling=scaling, is_causal=False
                )
            self._update_prefold_local_hh(
                q_rope, k_all, past_len=past_bf_pre, scaling=scaling, local_offset=self.active_sink_len
            )
            self._record_peak_live()
            self.last_active_read_bytes = self.live_retained_bytes()
            return attn_out

        bf_k_list: list[torch.Tensor] = []
        bf_v_list: list[torch.Tensor] = []
        off_bf = 0
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            bf_k_list.append(self.sink_k)
            bf_v_list.append(self.sink_v)
            off_bf += int(self.sink_k.shape[2])
        if not self.use_q4:
            if self.core_k_bf16 is not None and self.core_k_bf16.shape[2] > 0:
                assert self.core_v_bf16 is not None
                bf_k_list.append(self.core_k_bf16)
                bf_v_list.append(self.core_v_bf16)
                off_bf += int(self.core_k_bf16.shape[2])
            if self.hh_k_bf16 is not None and self.hh_k_bf16.shape[2] > 0:
                assert self.hh_v_bf16 is not None
                bf_k_list.append(self.hh_k_bf16)
                bf_v_list.append(self.hh_v_bf16)
                off_bf += int(self.hh_k_bf16.shape[2])
        if self.replay_k is not None and self.replay_k.shape[2] > 0:
            assert self.replay_v is not None
            bf_k_list.append(self.replay_k)
            bf_v_list.append(self.replay_v)
            off_bf += int(self.replay_k.shape[2])

        local_offset_bf = off_bf
        loc_now = self.active_local_len
        if self.local_k is not None and loc_now > 0:
            assert self.local_v is not None
            bf_k_list.append(self.local_k)
            bf_v_list.append(self.local_v)

        k_bf = bf_k_list[0] if len(bf_k_list) == 1 else torch.cat(bf_k_list, dim=2)
        v_bf = bf_v_list[0] if len(bf_v_list) == 1 else torch.cat(bf_v_list, dim=2)
        C_bf = k_bf.shape[2]
        past_bf = C_bf - q_len

        k_q4_t: Optional[torch.Tensor] = None
        v_q4_rht: Optional[torch.Tensor] = None
        C_q4 = 0
        if self.use_q4:
            q4_k_parts: list[torch.Tensor] = []
            q4_v_parts: list[torch.Tensor] = []
            if self.core_k_q4 is not None and self.core_k_q4.shape[1] > 0:
                assert self.core_k_scale is not None and self.core_v_q4 is not None and self.core_v_scale is not None
                q4_k_parts.append(unpack_lloyd4(self.core_k_q4, self.core_k_scale, dtype=torch.float32))
                q4_v_parts.append(unpack_lloyd4(self.core_v_q4, self.core_v_scale, dtype=torch.float32))
            if self.hh_k_q4 is not None and self.hh_k_q4.shape[1] > 0:
                assert self.hh_k_scale is not None and self.hh_v_q4 is not None and self.hh_v_scale is not None
                q4_k_parts.append(unpack_lloyd4(self.hh_k_q4, self.hh_k_scale, dtype=torch.float32))
                q4_v_parts.append(unpack_lloyd4(self.hh_v_q4, self.hh_v_scale, dtype=torch.float32))
            if q4_k_parts:
                k_q4_rht = q4_k_parts[0] if len(q4_k_parts) == 1 else torch.cat(q4_k_parts, dim=1)
                v_q4_rht = q4_v_parts[0] if len(q4_v_parts) == 1 else torch.cat(q4_v_parts, dim=1)
                C_q4 = int(k_q4_rht.shape[1])
                k_q4_t = k_q4_rht.transpose(1, 2)

        q_g = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32)
        proto_k = proto_v = proto_bias = None
        proto_active = False
        if self.bulk_state is not None and self.cfg.gamma_fold > 0.0 and self.bulk_state.has_mass():
            q_tilde = q_g * float(scaling)
            proto_k, proto_v, proto_bias, proto_active = v2_plane_bessel_readout(
                self.bulk_state,
                q_tilde,
                self.cfg,
                detached_pages=self.replayed_pages if self.replayed_pages else None,
            )
        proto_kt = proto_k.transpose(1, 2) if (proto_active and proto_k is not None) else None

        k_bf_f = k_bf[0].to(torch.float32)
        v_bf_f = v_bf[0].to(torch.float32)
        k_bf_t = k_bf_f.transpose(1, 2)
        k_loc_idx = torch.arange(local_offset_bf, C_bf, device=device) if loc_now > 0 else None

        out_chunks = []
        fold_share_acc_t: Optional[torch.Tensor] = None
        q_tile = 128

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)

            logits_bf = torch.bmm(q_blk, k_bf_t).view(H_kv, G, qt, C_bf) * float(scaling)
            if q_len > 1:
                q_idx = torch.arange(q0, q1, device=device) + past_bf
                k_idx = torch.arange(C_bf, device=device)
                logits_bf = logits_bf.masked_fill((k_idx[None, :] > q_idx[:, None])[None, None, :, :], float("-inf"))
            mx_bf = logits_bf.max(dim=-1).values
            exp_bf = torch.exp(logits_bf - mx_bf.unsqueeze(-1))
            den_bf = exp_bf.sum(dim=-1)
            acc_bf = torch.bmm(exp_bf.reshape(H_kv, G * qt, C_bf), v_bf_f).view(H_kv, G, qt, d_h)

            if C_q4 > 0 and k_q4_t is not None and v_q4_rht is not None:
                q_rht = rht_forward(q_blk, layer_id=self.layer_idx, stream=0)
                logits_q4 = torch.bmm(q_rht, k_q4_t).view(H_kv, G, qt, C_q4) * float(scaling)
                mx_q4 = logits_q4.max(dim=-1).values
                exp_q4 = torch.exp(logits_q4 - mx_q4.unsqueeze(-1))
                den_q4 = exp_q4.sum(dim=-1)
                acc_q4_rht = torch.bmm(exp_q4.reshape(H_kv, G * qt, C_q4), v_q4_rht)
                acc_q4 = rht_inverse(acc_q4_rht, layer_id=self.layer_idx, stream=1).view(H_kv, G, qt, d_h)

                mx_ex = torch.maximum(mx_bf, mx_q4)
                w0 = torch.exp(mx_bf - mx_ex)
                w1 = torch.exp(mx_q4 - mx_ex)
                den_ex = w0 * den_bf + w1 * den_q4
                acc_ex = w0.unsqueeze(-1) * acc_bf + w1.unsqueeze(-1) * acc_q4
            else:
                mx_ex = mx_bf
                den_ex = den_bf
                acc_ex = acc_bf
                w0 = torch.ones_like(mx_bf)

            if proto_active and proto_kt is not None and proto_v is not None and proto_bias is not None:
                M_eff = proto_v.shape[1]
                p_logits = (
                    torch.bmm(q_blk, proto_kt).view(H_kv, G, qt, M_eff) * float(scaling)
                    + proto_bias[:, :, q0:q1, :]
                )
                sg = min(max(float(self.cfg.sharp_gate), 0.0), 0.99)
                if sg > 0.0:
                    g_sharp = (1.0 - sg / den_ex.clamp(min=1.0)).clamp(min=1.0 - sg, max=1.0)
                    p_logits = p_logits + torch.log(g_sharp).unsqueeze(-1)

                mx_p = p_logits.max(dim=-1).values
                valid_p = torch.isfinite(mx_p)
                safe_mx_p = torch.where(valid_p, mx_p, torch.zeros_like(mx_p))
                exp_p = torch.where(
                    valid_p.unsqueeze(-1),
                    torch.exp((p_logits - safe_mx_p.unsqueeze(-1)).clamp(max=0.0)),
                    torch.zeros_like(p_logits),
                )
                den_p = exp_p.sum(dim=-1)
                acc_p = torch.bmm(exp_p.reshape(H_kv, G * qt, M_eff), proto_v).view(H_kv, G, qt, d_h)

                m_star = torch.where(valid_p, torch.maximum(mx_ex, mx_p), mx_ex)
                w_ex = torch.exp(mx_ex - m_star)
                w_p = torch.where(valid_p, torch.exp((mx_p - m_star).clamp(max=0.0)), torch.zeros_like(mx_ex))
                denom = (w_ex * den_ex + w_p * den_p).clamp(min=1e-30)
                out_blk = (w_ex.unsqueeze(-1) * acc_ex + w_p.unsqueeze(-1) * acc_p) / denom.unsqueeze(-1)
                f_term = ((w_p * den_p) / denom).mean() * float(qt)
                fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)
            else:
                w_ex = torch.ones_like(mx_ex)
                denom = den_ex.clamp(min=1e-30)
                out_blk = acc_ex / denom.unsqueeze(-1)

            if (
                k_loc_idx is not None
                and self.local_hh_score is not None
                and self.local_hh_exp is not None
                and ((past_bf + q1 - 1) - local_offset_bf >= 1)
                and ((past_bf + q0) - (C_bf - 1) <= self.hh_horizon)
            ):
                q_col = torch.arange(q0, q1, device=device) + past_bf
                delta = q_col.unsqueeze(1) - k_loc_idx.unsqueeze(0)
                valid_band = (delta >= 1) & (delta <= self.hh_horizon)
                if bool(valid_band.any()):
                    scale_bf = (w_ex * w0 / denom).unsqueeze(-1)
                    p_loc = (exp_bf[:, :, :, local_offset_bf:] * scale_bf).mean(dim=1)
                    p_band = p_loc * valid_band.unsqueeze(0).to(torch.float32)
                    self.local_hh_score.add_(p_band.sum(dim=1))
                    self.local_hh_exp.add_(valid_band.sum(dim=0, keepdim=True).to(torch.int32).expand(H_kv, -1))

            out_chunks.append(out_blk)

        if proto_active and fold_share_acc_t is not None:
            if self.fold_weight_sum_t is None:
                self.fold_weight_sum_t = fold_share_acc_t
            else:
                self.fold_weight_sum_t = self.fold_weight_sum_t + fold_share_acc_t
            self.fold_weight_steps += q_len

        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()
        out_full = torch.cat(out_chunks, dim=2)
        return out_full.reshape(H_q, q_len, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)


# ==============================================================================
# 9. Fable 48/48 Real-Head Winner: CF2-Safe INT8 ("cf2_safe_int8")
# ==============================================================================


class CF2SafeInt8LayerState(BaseLayerKVState):
    """
    Fable Dossier Section 4.1 & 4.2 CF2-Safe INT8 Engine (48/48 real Qwen heads winner!):
      - Tier 0 (Model-wide 12 KiB uint24 TokenTape): lossless 3 B/token ring, 0 distortion.
      - Tier 1 (Per-head INT8 Measure):
          (a) M=125 INT8 v1 Ward-Boltzmann prototypes with kappa_tail=0.5, tau_cap=6.0,
              and Theorem 3 dynamic N_coh(T) RoPE coherent-plane split.
          (b) ~320-340 per-head INT8 age-normalized H2O heavy-hitter atoms.
          Zero consensus surprisal and zero `logits_to_keep=0`!
      - Tier 2 (BF16 Working Set): 16 sinks + 256 recency window + 107 BF16 page reserve
          (serves as 363-token hot BF16 window while idle; shrinks cleanly when demand-paged
          `route_v3` spans are spliced in at query time with zero duplicate exact atoms!).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spec = self.budget["cf2_spec"]
        self.n_sink = int(self.budget["effective_n_sink"])
        self.base_win = int(self.spec["base_win"])
        self.page_reserve = int(self.spec["page_reserve"])
        self.idle_win = int(self.spec["idle_win"])
        self.m_proto = int(self.spec["m_proto"])
        self.m_ward = int(self.spec.get("m_ward", self.m_proto))
        self.m_block = int(self.spec.get("m_block", 0))
        self.replay_block_size = int(self.spec.get("replay_block_size", max(16, self.page_reserve // 2)))
        self.atom_cap = int(self.spec["atom_cap"])
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        # Tier 2 BF16 working set
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_score: Optional[torch.Tensor] = None     # [H_kv, L_loc] FP32
        self.local_exp: Optional[torch.Tensor] = None       # [H_kv, L_loc] uint16 (stored as int16 view)
        self.replay_k: Optional[torch.Tensor] = None
        self.replay_v: Optional[torch.Tensor] = None
        self._reserved_for_replay: int = 0
        self.detached_blocks: set[int] = set()
        self._pending_folded_pos_per_head: Optional[list[set[int]]] = None
        self._last_shape_sig: Optional[tuple[int, int, int, int, bool]] = None
        self._decode_steps: int = 0

        # Tier 1B: Per-head INT8 H2O Heavy-Hitter Atoms
        self.atom_k_i8: Optional[torch.Tensor] = None       # [H_kv, N_a, d_h] int8
        self.atom_v_i8: Optional[torch.Tensor] = None       # [H_kv, N_a, d_h] int8
        self.atom_k_scale: Optional[torch.Tensor] = None    # [H_kv, d_h] float16
        self.atom_v_scale: Optional[torch.Tensor] = None    # [H_kv, d_h] float16
        self.atom_score: Optional[torch.Tensor] = None      # [H_kv, N_a] float32
        self.atom_exp: Optional[torch.Tensor] = None        # [H_kv, N_a] int16 (unsigned 0..65535 clamped to 32767)
        self.atom_pos_tag: Optional[torch.Tensor] = None    # [H_kv, N_a] int16 ((pos & 0xFFFF) - 32768)

        # Tier 1A: Per-head INT8 v1 Ward-Boltzmann Bank [0..m_ward) + Detachable Block Bases [m_ward..m_proto)
        self.proto_k_i8: Optional[torch.Tensor] = None      # [H_kv, M, d_h] int8
        self.proto_v_i8: Optional[torch.Tensor] = None      # [H_kv, M, d_h] int8
        self.proto_k_scale: Optional[torch.Tensor] = None   # [H_kv, d_h] float16
        self.proto_v_scale: Optional[torch.Tensor] = None   # [H_kv, d_h] float16
        self.proto_n: Optional[torch.Tensor] = None         # [H_kv, M] float32
        self.proto_k2_low: Optional[torch.Tensor] = None    # [H_kv, M] float32
        self.proto_k2_hi: Optional[torch.Tensor] = None     # [H_kv, M] float32
        self.block_id: Optional[torch.Tensor] = None        # [m_block] int32 (-1 = empty)
        self.proto_filled: int = 0
        self.fold_watermark: int = 0
        self.current_n_low: int = max(2, self.head_dim // 4)
        self._last_inv_freq: Optional[torch.Tensor] = None

    def reset(self) -> None:
        super().reset()
        self.sink_k = self.sink_v = self.local_k = self.local_v = None
        self.local_score = self.local_exp = None
        self.replay_k = self.replay_v = None
        self._reserved_for_replay = 0
        self.detached_blocks.clear()
        self._pending_folded_pos_per_head = None
        self._last_shape_sig = None
        self._decode_steps = 0
        self.atom_k_i8 = self.atom_v_i8 = self.atom_k_scale = self.atom_v_scale = None
        self.atom_score = self.atom_exp = self.atom_pos_tag = None
        self.proto_k_i8 = self.proto_v_i8 = self.proto_k_scale = self.proto_v_scale = None
        self.proto_n = self.proto_k2_low = self.proto_k2_hi = None
        self.block_id = None
        self.proto_filled = 0
        self.fold_watermark = 0
        self.current_n_low = max(2, self.head_dim // 4)
        self._last_inv_freq = None

    @staticmethod
    def _pos_to_tag16(pos: torch.Tensor) -> torch.Tensor:
        return ((pos.to(torch.int64) & 0xFFFF) - 32768).to(torch.int16)

    @staticmethod
    def _pos_int_to_tag16(pos: int) -> int:
        return int((int(pos) & 0xFFFF) - 32768)

    @staticmethod
    def _tag16_to_abs_pos(tag16: torch.Tensor, ref_pos: int) -> torch.Tensor:
        u16 = tag16.to(torch.int64) + 32768
        base = int(ref_pos) - (int(ref_pos) & 0xFFFF)
        cand = base + u16
        return torch.where(cand > int(ref_pos), cand - 65536, cand)

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_atom_len(self) -> int:
        return 0 if self.atom_k_i8 is None else int(self.atom_k_i8.shape[1])

    @property
    def active_replay_len(self) -> int:
        return 0 if self.replay_k is None else int(self.replay_k.shape[2])

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_score)
            + _obj_bytes(self.local_exp)
            + _obj_bytes(self.replay_k)
            + _obj_bytes(self.replay_v)
            + _obj_bytes(self.atom_k_i8)
            + _obj_bytes(self.atom_v_i8)
            + _obj_bytes(self.atom_k_scale)
            + _obj_bytes(self.atom_v_scale)
            + _obj_bytes(self.atom_score)
            + _obj_bytes(self.atom_exp)
            + _obj_bytes(self.atom_pos_tag)
            + _obj_bytes(self.proto_k_i8)
            + _obj_bytes(self.proto_v_i8)
            + _obj_bytes(self.proto_k_scale)
            + _obj_bytes(self.proto_v_scale)
            + _obj_bytes(self.proto_n)
            + _obj_bytes(self.proto_k2_low)
            + _obj_bytes(self.proto_k2_hi)
            + _obj_bytes(self.block_id)
        )

    def _ensure_proto_bank(self, device: torch.device) -> None:
        if self.proto_k_i8 is not None or self.m_proto <= 0:
            return
        H_kv, M, d_h = self.num_kv_heads, self.m_proto, self.head_dim
        self.proto_k_i8 = torch.zeros((H_kv, M, d_h), device=device, dtype=torch.int8)
        self.proto_v_i8 = torch.zeros((H_kv, M, d_h), device=device, dtype=torch.int8)
        self.proto_k_scale = torch.ones((H_kv, d_h), device=device, dtype=torch.float16)
        self.proto_v_scale = torch.ones((H_kv, d_h), device=device, dtype=torch.float16)
        self.proto_n = torch.zeros((H_kv, M), device=device, dtype=torch.float32)
        self.proto_k2_low = torch.zeros((H_kv, M), device=device, dtype=torch.float32)
        self.proto_k2_hi = torch.zeros((H_kv, M), device=device, dtype=torch.float32)
        if self.m_block > 0:
            self.block_id = torch.full((self.m_block,), -1, device=device, dtype=torch.int32)

    def _make_temp_v1_state(
        self,
        pk_f32: torch.Tensor,
        pv_f32: torch.Tensor,
        pn: torch.Tensor,
        pk2_low: torch.Tensor,
        pk2_hi: torch.Tensor,
        filled: int,
    ) -> FoldedBulkState:
        return FoldedBulkState(
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            device=pk_f32.device,
            state_dtype=torch.float32,
            boltz_kv_dtype=torch.float32,
            n_eff=pn.sum(dim=-1),
            folded_count=torch.zeros((self.num_kv_heads,), device=pk_f32.device, dtype=torch.int32),
            var_v_sum=torch.ones((self.num_kv_heads,), device=pk_f32.device, dtype=torch.float32),
            sal_sq_ema=torch.zeros((self.num_kv_heads,), device=pk_f32.device, dtype=torch.float32),
            proto_k=pk_f32,
            proto_v=pv_f32,
            proto_n=pn,
            proto_k2_low=pk2_low,
            proto_k2_hi=pk2_hi,
            proto_filled=filled,
            _has_mass_flag=(filled > 0 and bool((pn[:, :filled] > 0.0).any())),
        )

    def _sync_dynamic_n_coh(self, pk_f32: torch.Tensor, next_end: int) -> int:
        half = self.head_dim // 2
        if not self.cfg.cf2_dynamic_n_coh:
            return max(2, half // 2)
        span_t = max(128, next_end - self.n_sink)
        new_n_low = compute_dynamic_n_coh(half, span_t, self._last_inv_freq)
        has_any_mass = self.proto_n is not None and bool((self.proto_n > 0.0).any())
        if has_any_mass and new_n_low < self.current_n_low:
            assert self.proto_k2_low is not None and self.proto_k2_hi is not None and self.proto_n is not None
            M = self.m_proto
            old_split = half - self.current_n_low
            new_split = half - new_n_low
            kv_view = pk_f32.view(self.num_kv_heads, M, 2, half)
            kc_old_low = kv_view[:, :, :, old_split:]
            r2_low_old = (self.proto_k2_low - (kc_old_low * kc_old_low).sum(dim=(-2, -1))).clamp(min=0.0)
            trans_slice = kv_view[:, :, :, old_split:new_split]
            trans_c2 = (trans_slice * trans_slice).sum(dim=(-2, -1))
            frac = float(self.current_n_low - new_n_low) / float(max(1, self.current_n_low))
            delta_k2 = trans_c2 + frac * r2_low_old
            active_m = self.proto_n > 0.0
            self.proto_k2_low.copy_(torch.where(active_m, (self.proto_k2_low - delta_k2).clamp(min=0.0), self.proto_k2_low))
            self.proto_k2_hi.copy_(torch.where(active_m, self.proto_k2_hi + delta_k2, self.proto_k2_hi))
        if (not has_any_mass) or new_n_low < self.current_n_low:
            self.current_n_low = new_n_low
        return self.current_n_low

    def _evict_local_to_limit(self, max_local: int, exclude_pos_tags: Optional[set[int]] = None) -> None:
        if self.local_k is None or self.local_v is None or self.local_score is None or self.local_exp is None:
            return
        loc_len = int(self.local_k.shape[2])
        if loc_len <= max_local:
            return

        n_move = loc_len - max_local
        device = self.local_k.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2
        next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
        next_end = next_start + n_move

        mk_f32 = self.local_k[0, :, :n_move, :].to(torch.float32)
        mv_f32 = self.local_v[0, :, :n_move, :].to(torch.float32)
        ms = self.local_score[:, :n_move]
        me = self.local_exp[:, :n_move]
        mpos_abs = torch.arange(next_start, next_end, device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, n_move)
        mpos_tag = self._pos_to_tag16(mpos_abs).contiguous()

        self.local_k = _compact(self.local_k[:, :, n_move:, :])
        self.local_v = _compact(self.local_v[:, :, n_move:, :])
        self.local_score = _compact(self.local_score[:, n_move:])
        self.local_exp = _compact(self.local_exp[:, n_move:])

        self._ensure_proto_bank(device)
        has_proto_bank = self.m_proto > 0 and self.proto_k_i8 is not None
        if has_proto_bank:
            assert self.proto_k_i8 is not None and self.proto_v_i8 is not None
            assert self.proto_k_scale is not None and self.proto_v_scale is not None
            assert self.proto_n is not None and self.proto_k2_low is not None and self.proto_k2_hi is not None
            pk_f32 = dequantize_int8_per_channel(self.proto_k_i8, self.proto_k_scale, torch.float32)
            pv_f32 = dequantize_int8_per_channel(self.proto_v_i8, self.proto_v_scale, torch.float32)
            n_low = self._sync_dynamic_n_coh(pk_f32, next_end)
            split_idx = half - n_low

            # Apply step decay once to all existing prototype masses (both Ward and detachable blocks)
            gamma_step = torch.full((H_kv,), float(self.cfg.alpha) ** n_move, device=device, dtype=torch.float32)
            self.proto_n.mul_(gamma_step.unsqueeze(-1))
        else:
            pk_f32 = pv_f32 = None
            n_low = self.current_n_low
            split_idx = half - n_low

        # Register detachable block slots for every incoming block BEFORE atom filtering (P0 #4 invariant!)
        flushed_k: list[torch.Tensor] = []
        flushed_v: list[torch.Tensor] = []
        flushed_w: list[torch.Tensor] = []
        if self.m_block > 0 and has_proto_bank and self.block_id is not None and next_end > self.n_sink:
            assert pk_f32 is not None and pv_f32 is not None
            assert self.proto_n is not None and self.proto_k2_low is not None and self.proto_k2_hi is not None
            b_first = max(0, (next_start - self.n_sink) // self.replay_block_size)
            b_last = max(0, (next_end - 1 - self.n_sink) // self.replay_block_size)
            for b in range(b_first, b_last + 1):
                slot = b % self.m_block
                old_bid = int(self.block_id[slot].item())
                if old_bid != b:
                    col = self.m_ward + slot
                    if old_bid >= 0 and old_bid not in self.detached_blocks and bool((self.proto_n[:, col] > 0.0).any()):
                        flushed_k.append(pk_f32[:, col : col + 1, :].clone())
                        flushed_v.append(pv_f32[:, col : col + 1, :].clone())
                        flushed_w.append(self.proto_n[:, col : col + 1].clone())
                    self.block_id[slot] = b
                    self.proto_n[:, col] = 0.0
                    self.proto_k2_low[:, col] = 0.0
                    self.proto_k2_hi[:, col] = 0.0
                    pk_f32[:, col, :].zero_()
                    pv_f32[:, col, :].zero_()

        # Mask out any token that is about to be replayed natively in BF16 (0 double-counting!)
        if exclude_pos_tags:
            excl_list = sorted(exclude_pos_tags)
            excl_t = torch.tensor(excl_list, device=device, dtype=torch.int16)
            move_is_rep = torch.isin(mpos_tag, excl_t)
        else:
            excl_t = None
            move_is_rep = torch.zeros((H_kv, n_move), device=device, dtype=torch.bool)

        fold_k_parts: list[torch.Tensor] = []
        fold_v_parts: list[torch.Tensor] = []
        fold_w_parts: list[torch.Tensor] = []
        fold_p_parts: list[torch.Tensor] = []

        if self.atom_cap > 0:
            if self.atom_k_i8 is None:
                cand_k, cand_v = mk_f32, mv_f32
                cand_s, cand_e, cand_p = ms, me, mpos_tag
                cand_abs = mpos_abs
                cand_rep = move_is_rep
            else:
                assert self.atom_v_i8 is not None and self.atom_k_scale is not None and self.atom_v_scale is not None
                assert self.atom_score is not None and self.atom_exp is not None and self.atom_pos_tag is not None
                old_k = dequantize_int8_per_channel(self.atom_k_i8, self.atom_k_scale, torch.float32)
                old_v = dequantize_int8_per_channel(self.atom_v_i8, self.atom_v_scale, torch.float32)
                old_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
                old_rep = torch.isin(self.atom_pos_tag, excl_t) if excl_t is not None else torch.zeros_like(self.atom_pos_tag, dtype=torch.bool)
                cand_k = torch.cat([old_k, mk_f32], dim=1)
                cand_v = torch.cat([old_v, mv_f32], dim=1)
                cand_s = torch.cat([self.atom_score, ms], dim=1)
                cand_e = torch.cat([self.atom_exp, me], dim=1)
                cand_p = torch.cat([self.atom_pos_tag, mpos_tag], dim=1)
                cand_abs = torch.cat([old_abs, mpos_abs], dim=1)
                cand_rep = torch.cat([old_rep, move_is_rep], dim=1)

            tot_cand = int(cand_k.shape[1])
            non_rep_min = int((~cand_rep).sum(dim=-1).min().item())
            keep_k = min(self.atom_cap, non_rep_min)

            if keep_k < tot_cand:
                rates = cand_s / cand_e.to(torch.float32).clamp(min=1.0)
                rates = rates.masked_fill(cand_rep, float("-inf"))
                if keep_k > 0:
                    top_i = torch.topk(rates, k=keep_k, dim=-1, largest=True, sorted=False).indices
                    top_i, _ = torch.sort(top_i, dim=-1)
                    km = torch.zeros((H_kv, tot_cand), device=device, dtype=torch.bool)
                    km.scatter_(1, top_i, True)
                else:
                    top_i = None
                    km = torch.zeros((H_kv, tot_cand), device=device, dtype=torch.bool)

                drop_to_fold = (~km) & (~cand_rep)
                if bool(drop_to_fold.any()):
                    if self.m_block == 0 and keep_k > 0:
                        # Compact dropped subset directly (at most n_move tokens) for fast pure-Ward merge!
                        n_drop = tot_cand - keep_k
                        drop_order = torch.argsort(km.to(torch.int8), dim=-1, descending=False)[:, :n_drop]
                        gd_drop = drop_order.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                        fold_k_parts.append(torch.gather(cand_k, 1, gd_drop))
                        fold_v_parts.append(torch.gather(cand_v, 1, gd_drop))
                        fold_w_parts.append((~torch.gather(cand_rep, 1, drop_order)).to(torch.float32))
                        fold_p_parts.append(torch.gather(cand_abs, 1, drop_order))
                    else:
                        fold_k_parts.append(cand_k)
                        fold_v_parts.append(cand_v)
                        fold_w_parts.append(drop_to_fold.to(torch.float32))
                        fold_p_parts.append(cand_abs)

                if keep_k > 0 and top_i is not None:
                    gd = top_i.unsqueeze(-1).expand(H_kv, keep_k, d_h)
                    kept_k = torch.gather(cand_k, 1, gd)
                    kept_v = torch.gather(cand_v, 1, gd)
                    self.atom_k_i8, self.atom_k_scale = quantize_int8_per_channel(kept_k)
                    self.atom_v_i8, self.atom_v_scale = quantize_int8_per_channel(kept_v)
                    self.atom_score = torch.gather(cand_s, 1, top_i).contiguous()
                    self.atom_exp = torch.gather(cand_e, 1, top_i).contiguous()
                    self.atom_pos_tag = torch.gather(cand_p, 1, top_i).contiguous()
                else:
                    self.atom_k_i8 = self.atom_v_i8 = self.atom_k_scale = self.atom_v_scale = None
                    self.atom_score = self.atom_exp = self.atom_pos_tag = None
                self.compactions += 1
            else:
                self.atom_k_i8, self.atom_k_scale = quantize_int8_per_channel(cand_k)
                self.atom_v_i8, self.atom_v_scale = quantize_int8_per_channel(cand_v)
                self.atom_score = cand_s.contiguous()
                self.atom_exp = cand_e.contiguous()
                self.atom_pos_tag = cand_p.contiguous()
        else:
            fold_k_parts.append(mk_f32)
            fold_v_parts.append(mv_f32)
            fold_w_parts.append((~move_is_rep).to(torch.float32))
            fold_p_parts.append(mpos_abs)

        ward_k_parts: list[torch.Tensor] = list(flushed_k)
        ward_v_parts: list[torch.Tensor] = list(flushed_v)
        ward_w_parts: list[torch.Tensor] = list(flushed_w)
        bank_dirty = bool(flushed_k)

        if has_proto_bank and fold_k_parts:
            assert pk_f32 is not None and pv_f32 is not None
            assert self.proto_n is not None and self.proto_k2_low is not None and self.proto_k2_hi is not None
            fk = fold_k_parts[0] if len(fold_k_parts) == 1 else torch.cat(fold_k_parts, dim=1)
            fv = fold_v_parts[0] if len(fold_v_parts) == 1 else torch.cat(fold_v_parts, dim=1)
            fw = fold_w_parts[0] if len(fold_w_parts) == 1 else torch.cat(fold_w_parts, dim=1)
            fp = fold_p_parts[0] if len(fold_p_parts) == 1 else torch.cat(fold_p_parts, dim=1)

            if self.m_block > 0 and self.block_id is not None:
                b_tok = torch.div(fp - int(self.n_sink), int(self.replay_block_size), rounding_mode="floor")
                slots_tok = torch.remainder(b_tok.clamp(min=0), self.m_block)
                res_bids = self.block_id[slots_tok]
                is_res = (b_tok >= 0) & (res_bids == b_tok) & (fw > 0.0)

                if bool(is_res.any()):
                    bank_dirty = True
                    fk_view = fk.view(H_kv, fk.shape[1], 2, half)
                    k2_low_tok = (fk_view[:, :, :, split_idx:] ** 2).sum(dim=(-2, -1))
                    k2_hi_tok = (fk_view[:, :, :, :split_idx] ** 2).sum(dim=(-2, -1))
                    for sl in torch.unique(slots_tok[is_res]).detach().to("cpu").tolist():
                        s_int = int(sl)
                        bid_exp = int(self.block_id[s_int].item())
                        if bid_exp < 0:
                            continue
                        col = self.m_ward + s_int
                        m_sl = (b_tok == bid_exp) & (fw > 0.0)
                        w_sl = fw * m_sl.to(torch.float32)
                        w_add = w_sl.sum(dim=-1)
                        if not bool((w_add > 0.0).any()):
                            continue
                        old_n = self.proto_n[:, col]
                        new_n = old_n + w_add
                        upd = w_add > 0.0
                        inv_n = torch.where(new_n > 0.0, 1.0 / new_n.clamp(min=1e-30), torch.zeros_like(new_n))
                        k_sum = (w_sl.unsqueeze(-1) * fk).sum(dim=1)
                        v_sum = (w_sl.unsqueeze(-1) * fv).sum(dim=1)
                        kl_sum = (w_sl * k2_low_tok).sum(dim=1)
                        kh_sum = (w_sl * k2_hi_tok).sum(dim=1)
                        pk_f32[:, col, :] = torch.where(
                            upd.unsqueeze(-1), (old_n.unsqueeze(-1) * pk_f32[:, col, :] + k_sum) * inv_n.unsqueeze(-1), pk_f32[:, col, :]
                        )
                        pv_f32[:, col, :] = torch.where(
                            upd.unsqueeze(-1), (old_n.unsqueeze(-1) * pv_f32[:, col, :] + v_sum) * inv_n.unsqueeze(-1), pv_f32[:, col, :]
                        )
                        self.proto_k2_low[:, col] = torch.where(upd, (old_n * self.proto_k2_low[:, col] + kl_sum) * inv_n, self.proto_k2_low[:, col])
                        self.proto_k2_hi[:, col] = torch.where(upd, (old_n * self.proto_k2_hi[:, col] + kh_sum) * inv_n, self.proto_k2_hi[:, col])
                        self.proto_n[:, col] = torch.where(upd, new_n, old_n)

                w_ward = fw * (~is_res).to(torch.float32)
                if bool((w_ward > 0.0).any()):
                    ward_k_parts.append(fk)
                    ward_v_parts.append(fv)
                    ward_w_parts.append(w_ward)
            else:
                ward_k_parts.append(fk)
                ward_v_parts.append(fv)
                ward_w_parts.append(fw)

        if has_proto_bank and ward_k_parts:
            assert pk_f32 is not None and pv_f32 is not None
            assert self.proto_n is not None and self.proto_k2_low is not None and self.proto_k2_hi is not None
            bank_dirty = True
            wk = ward_k_parts[0] if len(ward_k_parts) == 1 else torch.cat(ward_k_parts, dim=1)
            wv = ward_v_parts[0] if len(ward_v_parts) == 1 else torch.cat(ward_v_parts, dim=1)
            ww = ward_w_parts[0] if len(ward_w_parts) == 1 else torch.cat(ward_w_parts, dim=1)
            ward_k = pk_f32[:, : self.m_ward, :].contiguous()
            ward_v = pv_f32[:, : self.m_ward, :].contiguous()
            ward_n = self.proto_n[:, : self.m_ward].contiguous()
            ward_kl = self.proto_k2_low[:, : self.m_ward].contiguous()
            ward_kh = self.proto_k2_hi[:, : self.m_ward].contiguous()
            tmp_st = self._make_temp_v1_state(ward_k, ward_v, ward_n, ward_kl, ward_kh, self.proto_filled)
            boltzmann_merge_tokens(
                tmp_st,
                wk,
                wv,
                ww,
                torch.ones((H_kv,), device=device, dtype=torch.float32),
                self.cfg,
                allow_seed_or_replace=True,
                n_low=n_low,
            )
            self.proto_filled = int(tmp_st.proto_filled)
            assert tmp_st.proto_k is not None and tmp_st.proto_v is not None
            assert tmp_st.proto_n is not None and tmp_st.proto_k2_low is not None and tmp_st.proto_k2_hi is not None
            pk_f32[:, : self.m_ward, :] = tmp_st.proto_k
            pv_f32[:, : self.m_ward, :] = tmp_st.proto_v
            self.proto_n[:, : self.m_ward] = tmp_st.proto_n
            self.proto_k2_low[:, : self.m_ward] = tmp_st.proto_k2_low
            self.proto_k2_hi[:, : self.m_ward] = tmp_st.proto_k2_hi

        if has_proto_bank and bank_dirty:
            assert pk_f32 is not None and pv_f32 is not None
            self.proto_k_i8, self.proto_k_scale = quantize_int8_per_channel(pk_f32)
            self.proto_v_i8, self.proto_v_scale = quantize_int8_per_channel(pv_f32)

        self.fold_watermark = next_end
        self.pages_folded += 1

    def is_exact_atom_in_all_heads(self, pos: int) -> bool:
        """True iff `pos` is currently retained as an INT8 H2O atom in EVERY KV head."""
        if self.atom_pos_tag is None or self.atom_pos_tag.numel() == 0:
            return False
        tag = self._pos_int_to_tag16(pos)
        return bool((self.atom_pos_tag == tag).any(dim=-1).all().item())

    def resident_block_range(self, block_id_val: int) -> Optional[tuple[int, int]]:
        """If `block_id_val` currently owns a resident detachable slot, return its [start, end) doc range."""
        if self.m_block <= 0 or self.block_id is None or block_id_val < 0:
            return None
        slot = int(block_id_val) % self.m_block
        if int(self.block_id[slot].item()) != int(block_id_val):
            return None
        s_pos = self.n_sink + int(block_id_val) * self.replay_block_size
        e_pos = min(self.committed_pos, s_pos + self.replay_block_size)
        return (s_pos, e_pos) if e_pos > s_pos else None

    def prepare_cf2_replay_arena(self, replayed_positions: list[int]) -> list[int]:
        """Shrink idle window extension, detach resident blocks, and deduplicate INT8 atoms.

        Guarantees ZERO local-window overlap AND ZERO prototype double-counting:
          - Every position remaining in `local_k` (`pos >= committed_pos - retained_local_len`) is excluded.
          - A non-local position is accepted ONLY if its old contribution is cleanly removed in EVERY KV head:
            (a) it is currently in `local_k` and evicted during arena shrink, OR
            (b) it is currently an exact INT8 H2O atom in EVERY KV head, OR
            (c) it belongs to a resident detachable block whose ENTIRE non-local extent is included in the replay set.
        Returns the sorted list of accepted positions to capture into `replay_k` / `replay_v`.
        """
        self.replay_k = None
        self.replay_v = None
        self.detached_blocks.clear()
        self._reserved_for_replay = 0

        cand = sorted(set(int(p) for p in replayed_positions if self.n_sink <= int(p) < self.committed_pos))
        if not cand or self.page_reserve <= 0:
            return []

        local_start_cur = self.committed_pos - self.active_local_len
        atom_tag_sets: Optional[list[set[int]]] = None
        if self.atom_pos_tag is not None and self.atom_pos_tag.numel() > 0:
            atom_tag_sets = [set(int(x) for x in row) for row in self.atom_pos_tag.detach().to("cpu").tolist()]

        res_block_ids: dict[int, int] = {}
        if self.m_block > 0 and self.block_id is not None:
            for sl, bid in enumerate(self.block_id.detach().to("cpu").tolist()):
                if int(bid) >= 0:
                    res_block_ids[int(bid)] = sl

        accepted_blocks: set[int] = set()
        for _ in range(4):
            if not cand:
                break
            p_cnt = min(len(cand), self.page_reserve)
            target_local = max(self.base_win, self.idle_win - p_cnt)
            eff_retained_local = min(self.active_local_len, target_local)
            retained_local_start = self.committed_pos - eff_retained_local

            # 1. Exclude ALL positions that remain in retained local_k!
            cand = [p for p in cand if p < retained_local_start]
            if not cand:
                accepted_blocks.clear()
                break

            cand_set = set(cand)
            # 2. Identify resident detachable blocks whose ENTIRE non-local extent is present in cand_set
            full_blocks: set[int] = set()
            touched_bids = set((p - self.n_sink) // self.replay_block_size for p in cand)
            for bid in touched_bids:
                if bid not in res_block_ids:
                    continue
                b_s = self.n_sink + bid * self.replay_block_size
                b_e = min(retained_local_start, b_s + self.replay_block_size)
                if b_e > b_s and all(pp in cand_set for pp in range(b_s, b_e)):
                    full_blocks.add(bid)

            # 3. Require per-head removable provenance for EVERY accepted position!
            next_cand: list[int] = []
            for p in cand:
                if p >= local_start_cur:
                    # Will be evicted from local_k with move_is_rep=True -> cleanly removed in all heads
                    next_cand.append(p)
                    continue
                bid = (p - self.n_sink) // self.replay_block_size
                if bid in full_blocks:
                    # Resident detachable block is fully replayed -> block proto detached + atoms removed
                    next_cand.append(p)
                    continue
                if atom_tag_sets is not None:
                    tag = self._pos_int_to_tag16(p)
                    if all(tag in h_set for h_set in atom_tag_sets):
                        next_cand.append(p)
                        continue
            accepted_blocks = full_blocks
            if len(next_cand) == len(cand) and len(next_cand) <= self.page_reserve:
                break
            # If over page_reserve, drop whole blocks / trailing atoms cleanly without half-splitting a block
            if len(next_cand) > self.page_reserve:
                trimmed: list[int] = []
                used_blocks: set[int] = set()
                seen_p: set[int] = set()
                for p in next_cand:
                    if p in seen_p:
                        continue
                    bid = (p - self.n_sink) // self.replay_block_size
                    if bid in full_blocks:
                        b_s = self.n_sink + bid * self.replay_block_size
                        b_e = min(retained_local_start, b_s + self.replay_block_size)
                        blk_ps = [pp for pp in range(b_s, b_e) if pp not in seen_p]
                        if len(trimmed) + len(blk_ps) <= self.page_reserve:
                            trimmed.extend(blk_ps)
                            seen_p.update(blk_ps)
                            used_blocks.add(bid)
                    else:
                        if len(trimmed) + 1 <= self.page_reserve:
                            trimmed.append(p)
                            seen_p.add(p)
                cand = sorted(trimmed)
                accepted_blocks = used_blocks
            else:
                cand = next_cand

        if not cand:
            return []

        p_cnt = len(cand)
        self._reserved_for_replay = p_cnt
        self.detached_blocks = set(accepted_blocks)
        pos_tags = set(self._pos_int_to_tag16(p) for p in cand)
        target_local = max(self.base_win, self.idle_win - p_cnt)
        self._evict_local_to_limit(target_local, exclude_pos_tags=pos_tags)

        # Also remove any existing INT8 H2O atom whose position tag matches a replayed token!
        if self.atom_k_i8 is not None and self.atom_pos_tag is not None and pos_tags:
            assert self.atom_v_i8 is not None and self.atom_k_scale is not None and self.atom_v_scale is not None
            assert self.atom_score is not None and self.atom_exp is not None
            device = self.atom_k_i8.device
            H_kv, cur_a, d_h = self.atom_k_i8.shape
            excl_t = torch.tensor(sorted(pos_tags), device=device, dtype=torch.int16)
            is_dup = torch.isin(self.atom_pos_tag, excl_t)
            if bool(is_dup.any()):
                keep_a = int((~is_dup).sum(dim=-1).min().item())
                if keep_a <= 0:
                    self.atom_k_i8 = self.atom_v_i8 = self.atom_k_scale = self.atom_v_scale = None
                    self.atom_score = self.atom_exp = self.atom_pos_tag = None
                else:
                    rates = (self.atom_score / self.atom_exp.to(torch.float32).clamp(min=1.0)).masked_fill(is_dup, float("-inf"))
                    top_i = torch.topk(rates, k=keep_a, dim=-1, largest=True, sorted=False).indices
                    top_i, _ = torch.sort(top_i, dim=-1)
                    gd = top_i.unsqueeze(-1).expand(H_kv, keep_a, d_h)
                    ok = dequantize_int8_per_channel(self.atom_k_i8, self.atom_k_scale, torch.float32)
                    ov = dequantize_int8_per_channel(self.atom_v_i8, self.atom_v_scale, torch.float32)
                    self.atom_k_i8, self.atom_k_scale = quantize_int8_per_channel(torch.gather(ok, 1, gd))
                    self.atom_v_i8, self.atom_v_scale = quantize_int8_per_channel(torch.gather(ov, 1, gd))
                    self.atom_score = torch.gather(self.atom_score, 1, top_i).contiguous()
                    self.atom_exp = torch.gather(self.atom_exp, 1, top_i).contiguous()
                    self.atom_pos_tag = torch.gather(self.atom_pos_tag, 1, top_i).contiguous()

        return cand

    def _maybe_record_peak_live(self, force: bool = False) -> None:
        sig = (
            self.active_sink_len,
            self.active_local_len,
            self.active_atom_len,
            self.active_replay_len,
            self.proto_k_i8 is not None,
        )
        if force or sig != self._last_shape_sig:
            self._last_shape_sig = sig
            cur = self.live_retained_bytes()
            if cur > self.peak_live_bytes:
                self.peak_live_bytes = cur
            self.last_active_read_bytes = cur

    def prepare_unaligned_replay_arena(self, replayed_positions: list[int]) -> list[int]:
        """Unaligned exact `route_v3` span replay arena for pure-Ward (`cf2_int8_pure_ward`, `m_block=0`).

        Shrinks `local_k` to `max(base_win, idle_win - len(cand))`, excludes replayed positions from
        folding, removes matching exact INT8 atoms, and records per-head folded positions so
        `forward_replay_capture` subtracts exact `1.0` mass from each token's nearest Ward prototype.
        """
        self.replay_k = None
        self.replay_v = None
        self.detached_blocks.clear()
        self._reserved_for_replay = 0
        self._pending_folded_pos_per_head = None

        cand = sorted(set(int(p) for p in replayed_positions if self.n_sink <= int(p) < self.committed_pos))
        if not cand or self.page_reserve <= 0:
            return []
        cand = cand[: self.page_reserve]

        for _ in range(3):
            if not cand:
                break
            target_local = max(self.base_win, self.idle_win - len(cand))
            eff_retained_local = min(self.active_local_len, target_local)
            retained_local_start = self.committed_pos - eff_retained_local
            filtered = [p for p in cand if p < retained_local_start]
            if len(filtered) == len(cand):
                break
            cand = filtered

        if not cand:
            return []

        local_start_cur = self.committed_pos - self.active_local_len
        atom_pos_sets: Optional[list[set[int]]] = None
        if self.atom_pos_tag is not None and self.atom_pos_tag.numel() > 0:
            atom_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
            atom_pos_sets = [set(int(x) for x in row) for row in atom_abs.detach().to("cpu").tolist()]

        self._pending_folded_pos_per_head = [
            {p for p in cand if p < local_start_cur and (atom_pos_sets is None or p not in atom_pos_sets[h])}
            for h in range(self.num_kv_heads)
        ]

        p_cnt = len(cand)
        self._reserved_for_replay = p_cnt
        pos_tags = set(self._pos_int_to_tag16(p) for p in cand)
        target_local = max(self.base_win, self.idle_win - p_cnt)
        self._evict_local_to_limit(target_local, exclude_pos_tags=pos_tags)

        # Remove any existing INT8 H2O atom matching a replayed token (folding any non-dup overflow!)
        if self.atom_k_i8 is not None and self.atom_pos_tag is not None and pos_tags:
            assert self.atom_v_i8 is not None and self.atom_k_scale is not None and self.atom_v_scale is not None
            assert self.atom_score is not None and self.atom_exp is not None
            device = self.atom_k_i8.device
            H_kv, cur_a, d_h = self.atom_k_i8.shape
            excl_t = torch.tensor(sorted(pos_tags), device=device, dtype=torch.int16)
            is_dup = torch.isin(self.atom_pos_tag, excl_t)
            if bool(is_dup.any()):
                ok = dequantize_int8_per_channel(self.atom_k_i8, self.atom_k_scale, torch.float32)
                ov = dequantize_int8_per_channel(self.atom_v_i8, self.atom_v_scale, torch.float32)
                keep_a = int((~is_dup).sum(dim=-1).min().item())
                if keep_a <= 0:
                    km = torch.zeros((H_kv, cur_a), device=device, dtype=torch.bool)
                    self.atom_k_i8 = self.atom_v_i8 = self.atom_k_scale = self.atom_v_scale = None
                    self.atom_score = self.atom_exp = self.atom_pos_tag = None
                else:
                    rates = (self.atom_score / self.atom_exp.to(torch.float32).clamp(min=1.0)).masked_fill(is_dup, float("-inf"))
                    top_i = torch.topk(rates, k=keep_a, dim=-1, largest=True, sorted=False).indices
                    top_i, _ = torch.sort(top_i, dim=-1)
                    km = torch.zeros((H_kv, cur_a), device=device, dtype=torch.bool)
                    km.scatter_(1, top_i, True)
                    gd = top_i.unsqueeze(-1).expand(H_kv, keep_a, d_h)
                    self.atom_k_i8, self.atom_k_scale = quantize_int8_per_channel(torch.gather(ok, 1, gd))
                    self.atom_v_i8, self.atom_v_scale = quantize_int8_per_channel(torch.gather(ov, 1, gd))
                    self.atom_score = torch.gather(self.atom_score, 1, top_i).contiguous()
                    self.atom_exp = torch.gather(self.atom_exp, 1, top_i).contiguous()
                    self.atom_pos_tag = torch.gather(self.atom_pos_tag, 1, top_i).contiguous()

                extra_drop = (~km) & (~is_dup)
                if bool(extra_drop.any()) and self.m_proto > 0:
                    self._ensure_proto_bank(device)
                    assert self.proto_k_i8 is not None and self.proto_v_i8 is not None
                    assert self.proto_k_scale is not None and self.proto_v_scale is not None
                    assert self.proto_n is not None and self.proto_k2_low is not None and self.proto_k2_hi is not None
                    pk_f32 = dequantize_int8_per_channel(self.proto_k_i8, self.proto_k_scale, torch.float32)
                    pv_f32 = dequantize_int8_per_channel(self.proto_v_i8, self.proto_v_scale, torch.float32)
                    tmp_st = self._make_temp_v1_state(
                        pk_f32[:, : self.m_ward, :].contiguous(),
                        pv_f32[:, : self.m_ward, :].contiguous(),
                        self.proto_n[:, : self.m_ward].contiguous(),
                        self.proto_k2_low[:, : self.m_ward].contiguous(),
                        self.proto_k2_hi[:, : self.m_ward].contiguous(),
                        self.proto_filled,
                    )
                    boltzmann_merge_tokens(
                        tmp_st,
                        ok,
                        ov,
                        extra_drop.to(torch.float32),
                        torch.ones((H_kv,), device=device, dtype=torch.float32),
                        self.cfg,
                        allow_seed_or_replace=True,
                        n_low=self.current_n_low,
                    )
                    self.proto_filled = int(tmp_st.proto_filled)
                    assert tmp_st.proto_k is not None and tmp_st.proto_v is not None
                    assert tmp_st.proto_n is not None and tmp_st.proto_k2_low is not None and tmp_st.proto_k2_hi is not None
                    pk_f32[:, : self.m_ward, :] = tmp_st.proto_k
                    pv_f32[:, : self.m_ward, :] = tmp_st.proto_v
                    self.proto_n[:, : self.m_ward] = tmp_st.proto_n
                    self.proto_k2_low[:, : self.m_ward] = tmp_st.proto_k2_low
                    self.proto_k2_hi[:, : self.m_ward] = tmp_st.proto_k2_hi
                    self.proto_k_i8, self.proto_k_scale = quantize_int8_per_channel(pk_f32)
                    self.proto_v_i8, self.proto_v_scale = quantize_int8_per_channel(pv_f32)

        self._maybe_record_peak_live(force=True)
        return cand

    def _subtract_ward_mass_for_replay(self, k_rec: torch.Tensor, rec_pos_ids: torch.Tensor) -> None:
        """Subtract 1.0 mass from each folded replayed token's nearest positive-mass Ward prototype."""
        if (
            self._pending_folded_pos_per_head is None
            or self.proto_k_i8 is None
            or self.proto_k_scale is None
            or self.proto_n is None
            or self.proto_filled <= 0
        ):
            return
        R = int(k_rec.shape[2])
        if R <= 0:
            return
        H_kv = self.num_kv_heads
        device = k_rec.device
        pos_list = [int(p) for p in rec_pos_ids.detach().to("cpu").tolist()]
        if len(pos_list) != R:
            return

        mask_rows: list[list[bool]] = []
        any_folded = False
        for h in range(H_kv):
            pend_h = self._pending_folded_pos_per_head[h]
            row = []
            for p in pos_list:
                if p in pend_h:
                    row.append(True)
                    pend_h.discard(p)
                    any_folded = True
                else:
                    row.append(False)
            mask_rows.append(row)
        if not any_folded:
            return

        mf = self.proto_filled
        folded_mask = torch.tensor(mask_rows, device=device, dtype=torch.bool)
        k_rec_f32 = k_rec[0].to(torch.float32)  # [H_kv, R, d_h]
        pk_f32 = dequantize_int8_per_channel(self.proto_k_i8, self.proto_k_scale, torch.float32)[:, :mf, :]
        kr_low, _ = _split_rope_low_hi_views(k_rec_f32, n_low=self.current_n_low)
        kc_low, _ = _split_rope_low_hi_views(pk_f32, n_low=self.current_n_low)
        d_low = kr_low.shape[-2] * kr_low.shape[-1]
        kr_n = F.normalize(kr_low.reshape(H_kv, R, d_low), dim=-1, eps=1e-6)
        kc_n = F.normalize(kc_low.reshape(H_kv, mf, d_low), dim=-1, eps=1e-6)
        sim = torch.bmm(kr_n, kc_n.transpose(1, 2))  # [H_kv, R, mf]
        pn = self.proto_n[:, :mf]
        sim = sim.masked_fill((pn <= 0.0).unsqueeze(1), float("-inf"))
        max_sim, nearest = sim.max(dim=-1)  # [H_kv, R]
        valid_sub = folded_mask & torch.isfinite(max_sim)
        sub_counts = torch.zeros_like(pn)
        sub_counts.scatter_add_(1, nearest, valid_sub.to(torch.float32))
        self.proto_n[:, :mf].copy_((pn - sub_counts).clamp(min=0.0))

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            k_ctx = torch.cat([self.sink_k, k_rope], dim=2)
            v_ctx = torch.cat([self.sink_v, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        k_rec = _compact(k_rope[:, :, warm_len:, :].detach())
        v_rec = _compact(v[:, :, warm_len:, :].detach())
        if self.replay_k is None:
            self.replay_k = k_rec
            self.replay_v = v_rec
        else:
            assert self.replay_v is not None
            self.replay_k = torch.cat([self.replay_k, k_rec], dim=2).contiguous()
            self.replay_v = torch.cat([self.replay_v, v_rec], dim=2).contiguous()
        if self.m_block == 0 and pos_ids is not None and self._pending_folded_pos_per_head is not None:
            self._subtract_ward_mass_for_replay(k_rec, pos_ids[warm_len:])
        self._maybe_record_peak_live(force=True)
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._last_inv_freq = inv_freq
        q_len = q_rope.shape[2]
        device = q_rope.device
        H_kv, H_q, d_h = self.num_kv_heads, self.num_q_heads, self.head_dim
        G = H_q // H_kv
        orig_dtype = q_rope.dtype

        sink_cur = self.active_sink_len
        loc_cur = self.active_local_len
        atom_cur = self.active_atom_len
        rep_cur = self.active_replay_len

        take_sink = min(q_len, max(0, self.n_sink - sink_cur))
        if take_sink > 0:
            sk, sv = _compact(k_rope[:, :, :take_sink, :]), _compact(v[:, :, :take_sink, :])
            if self.sink_k is None:
                self.sink_k, self.sink_v = sk, sv
            else:
                assert self.sink_v is not None
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)
        if take_sink < q_len:
            loc_add = q_len - take_sink
            lk, lv = _compact(k_rope[:, :, take_sink:, :]), _compact(v[:, :, take_sink:, :])
            zs = torch.zeros((H_kv, loc_add), device=device, dtype=torch.float32)
            ze = torch.zeros((H_kv, loc_add), device=device, dtype=torch.int16)
            if self.local_k is None:
                self.local_k, self.local_v, self.local_score, self.local_exp = lk, lv, zs, ze
            else:
                assert self.local_v is not None and self.local_score is not None and self.local_exp is not None
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)
                self.local_score = torch.cat([self.local_score, zs], dim=1)
                self.local_exp = torch.cat([self.local_exp, ze], dim=1)

        sink_now = self.active_sink_len
        loc_now = self.active_local_len
        self.committed_pos += q_len
        tot_exact = sink_now + atom_cur + rep_cur + loc_now
        if tot_exact > self.peak_kv_tokens:
            self.peak_kv_tokens = tot_exact

        # Assemble exact + dequantized INT8 atoms: [sinks, atoms, replay, local]
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        off = 0
        if self.sink_k is not None and sink_now > 0:
            assert self.sink_v is not None
            k_parts.append(self.sink_k.to(torch.float32))
            v_parts.append(self.sink_v.to(torch.float32))
            off += sink_now
        atom_off = off
        if atom_cur > 0 and self.atom_k_i8 is not None and self.atom_v_i8 is not None and self.atom_k_scale is not None and self.atom_v_scale is not None:
            k_parts.append(dequantize_int8_per_channel(self.atom_k_i8, self.atom_k_scale, torch.float32).unsqueeze(0))
            v_parts.append(dequantize_int8_per_channel(self.atom_v_i8, self.atom_v_scale, torch.float32).unsqueeze(0))
            off += atom_cur
        if rep_cur > 0 and self.replay_k is not None and self.replay_v is not None:
            k_parts.append(self.replay_k.to(torch.float32))
            v_parts.append(self.replay_v.to(torch.float32))
            off += rep_cur
        loc_off = off
        if self.local_k is not None and loc_now > 0:
            assert self.local_v is not None
            k_parts.append(self.local_k.to(torch.float32))
            v_parts.append(self.local_v.to(torch.float32))
            off += loc_now

        k_ex = (k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2))[0]  # [H_kv, C_ex, d_h]
        v_ex = (v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2))[0]
        C_ex = int(k_ex.shape[1])
        past_ex = C_ex - q_len
        k_ex_t = k_ex.transpose(1, 2)

        q_g = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32)

        proto_k = proto_v = proto_bias = None
        proto_active = False
        if (
            self.cfg.gamma_fold > 0.0
            and self.proto_k_i8 is not None
            and self.proto_v_i8 is not None
            and self.proto_k_scale is not None
            and self.proto_v_scale is not None
            and self.proto_n is not None
            and self.proto_k2_low is not None
            and self.proto_k2_hi is not None
        ):
            if self.m_block == 0:
                if self.proto_filled > 0:
                    mf = self.proto_filled
                    pk_f32 = dequantize_int8_per_channel(self.proto_k_i8[:, :mf, :], self.proto_k_scale, torch.float32)
                    pv_f32 = dequantize_int8_per_channel(self.proto_v_i8[:, :mf, :], self.proto_v_scale, torch.float32)
                    tmp_st = self._make_temp_v1_state(
                        pk_f32,
                        pv_f32,
                        self.proto_n[:, :mf],
                        self.proto_k2_low[:, :mf],
                        self.proto_k2_hi[:, :mf],
                        mf,
                    )
                    proto_k, proto_v, proto_bias, proto_active = boltzmann_prototype_readout(
                        tmp_st, q_g * float(scaling), self.cfg, n_low=self.current_n_low
                    )
            else:
                active_cols: list[int] = list(range(self.proto_filled))
                if self.block_id is not None:
                    for sl, bid in enumerate(self.block_id.detach().to("cpu").tolist()):
                        if int(bid) >= 0 and int(bid) not in self.detached_blocks:
                            col = self.m_ward + sl
                            if bool((self.proto_n[:, col] > 0.0).any()):
                                active_cols.append(col)
                if active_cols:
                    col_t = torch.tensor(active_cols, device=device, dtype=torch.long)
                    pk_f32 = dequantize_int8_per_channel(self.proto_k_i8, self.proto_k_scale, torch.float32).index_select(1, col_t)
                    pv_f32 = dequantize_int8_per_channel(self.proto_v_i8, self.proto_v_scale, torch.float32).index_select(1, col_t)
                    pn_sel = self.proto_n.index_select(1, col_t)
                    pkl_sel = self.proto_k2_low.index_select(1, col_t)
                    pkh_sel = self.proto_k2_hi.index_select(1, col_t)
                    tmp_st = self._make_temp_v1_state(pk_f32, pv_f32, pn_sel, pkl_sel, pkh_sel, len(active_cols))
                    proto_k, proto_v, proto_bias, proto_active = boltzmann_prototype_readout(
                        tmp_st, q_g * float(scaling), self.cfg, n_low=self.current_n_low
                    )
        proto_kt = proto_k.transpose(1, 2) if (proto_active and proto_k is not None) else None

        mass_ex = torch.zeros((H_kv, C_ex), device=device, dtype=torch.float32)
        out_chunks = []
        fold_share_acc_t: Optional[torch.Tensor] = None
        q_tile = 128
        inv_g = 1.0 / float(G)
        k_idx_all = torch.arange(C_ex, device=device) if q_len > 1 else None

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
            logits_ex = torch.bmm(q_blk, k_ex_t).view(H_kv, G, qt, C_ex)
            logits_ex.mul_(float(scaling))
            if q_len > 1 and k_idx_all is not None:
                q_idx = torch.arange(q0, q1, device=device) + past_ex
                logits_ex.masked_fill_((k_idx_all[None, :] > q_idx[:, None])[None, None, :, :], float("-inf"))
            mx_ex = logits_ex.max(dim=-1).values
            logits_ex.sub_(mx_ex.unsqueeze(-1)).exp_()
            exp_ex = logits_ex
            den_ex = exp_ex.sum(dim=-1)
            acc_ex = torch.bmm(exp_ex.reshape(H_kv, G * qt, C_ex), v_ex).view(H_kv, G, qt, d_h)

            if proto_active and proto_kt is not None and proto_v is not None and proto_bias is not None:
                M_eff = proto_v.shape[1]
                p_logits = torch.bmm(q_blk, proto_kt).view(H_kv, G, qt, M_eff)
                p_logits.mul_(float(scaling)).add_(proto_bias[:, :, q0:q1, :])
                mx_p = p_logits.max(dim=-1).values
                valid_p = torch.isfinite(mx_p)
                safe_mx_p = torch.where(valid_p, mx_p, torch.zeros_like(mx_p))
                p_logits.sub_(safe_mx_p.unsqueeze(-1)).clamp_(max=0.0).exp_()
                p_logits.masked_fill_(~valid_p.unsqueeze(-1), 0.0)
                exp_p = p_logits
                den_p = exp_p.sum(dim=-1)
                acc_p = torch.bmm(exp_p.reshape(H_kv, G * qt, M_eff), proto_v).view(H_kv, G, qt, d_h)

                m_star = torch.where(valid_p, torch.maximum(mx_ex, mx_p), mx_ex)
                w_ex = torch.exp(mx_ex - m_star)
                w_p = torch.where(valid_p, torch.exp((mx_p - m_star).clamp(max=0.0)), torch.zeros_like(mx_ex))
                denom = (w_ex * den_ex + w_p * den_p).clamp(min=1e-30)
                out_blk = (w_ex.unsqueeze(-1) * acc_ex + w_p.unsqueeze(-1) * acc_p) / denom.unsqueeze(-1)
                exp_ex.mul_((w_ex / denom).unsqueeze(-1))
                f_term = ((w_p * den_p) / denom).mean() * float(qt)
                fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)
            else:
                denom = den_ex.clamp(min=1e-30)
                out_blk = acc_ex / denom.unsqueeze(-1)
                exp_ex.div_(denom.unsqueeze(-1))

            mass_ex.add_(exp_ex.sum(dim=(1, 2)), alpha=inv_g)
            out_chunks.append(out_blk)

        if proto_active and fold_share_acc_t is not None:
            if self.fold_weight_sum_t is None:
                self.fold_weight_sum_t = fold_share_acc_t
            else:
                self.fold_weight_sum_t = self.fold_weight_sum_t + fold_share_acc_t
            self.fold_weight_steps += q_len

        if atom_cur > 0 and self.atom_score is not None and self.atom_exp is not None:
            self.atom_score.add_(mass_ex[:, atom_off : atom_off + atom_cur])
            self.atom_exp.copy_((self.atom_exp.to(torch.int32) + q_len).clamp(max=32767).to(torch.int16))

        if loc_now > 0 and self.local_score is not None and self.local_exp is not None:
            self.local_score.add_(mass_ex[:, loc_off : loc_off + loc_now])
            if loc_cur > 0:
                self.local_exp[:, :loc_cur] = (self.local_exp[:, :loc_cur].to(torch.int32) + q_len).clamp(max=32767).to(torch.int16)
            if loc_now > loc_cur:
                loc_new = loc_now - loc_cur
                exp_add = torch.arange(loc_new, 0, -1, device=device, dtype=torch.int32).clamp(max=32767).to(torch.int16).unsqueeze(0)
                self.local_exp[:, loc_cur:] = (self.local_exp[:, loc_cur:].to(torch.int32) + exp_add.to(torch.int32)).clamp(max=32767).to(torch.int16)

        max_loc_now = max(self.base_win, self.idle_win - max(self._reserved_for_replay, self.active_replay_len))
        self._evict_local_to_limit(max_loc_now)
        if is_decode:
            self._decode_steps += 1
            self._maybe_record_peak_live(force=(self._decode_steps == 1))
        else:
            self._maybe_record_peak_live(force=True)

        out_full = torch.cat(out_chunks, dim=2)
        return out_full.reshape(H_q, q_len, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)


# ==============================================================================
# 10. Context Folding 2.0 Cycle 1 Unified Engine ("cf2_q4_unified", "cf2_q4_ward_heavy")
# ==============================================================================


class CF2Q4UnifiedLayerState(BaseLayerKVState):
    """
    Context Folding 2.0 Cycle 1 Unified 3-Tier Engine (`cf2_q4_unified`, `cf2_q4_ward_heavy`):
      - Tier 0 (BF16 Working Set): 48 sinks (system-prompt safe) + base_win + page_reserve
        idle window extension, with 128-token eviction batching.
      - Tier 1 (Exact RHT-Q4 Age-Normalized H2O Atoms, Layer 0 Protected BF16):
        query-side orthogonal RHT rotation (zero per-atom inverse Hadamard), compact 8B/head meta.
      - Tier 2 (Pure Operator-Norm Ward + Plane-Bessel Prototypes, m_pages = 0):
        Active FP32 + Cold RHT-Q4 Ward prototypes with zero naive page ring.
      - Query-time unaligned `route_v3` span replay into the BF16 page_reserve with exact
        replay-time nearest-Ward prototype mass subtraction for folded replayed tokens.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spec = self.budget["v2_layer0_spec"] if self.layer_idx == 0 else self.budget["v2_std_spec"]
        self.use_q4 = bool(self.spec["use_q4"])
        self.n_sink = int(self.budget["effective_n_sink"])
        self.base_win = int(self.spec["base_win"])
        self.page_reserve = int(self.spec["page_reserve"])
        self.idle_win = int(self.spec["idle_win"])
        self.evict_batch = int(self.spec.get("evict_batch", 128))
        self.atom_cap = int(self.spec["atom_cap"])
        self.m_act = int(self.spec["m_act"])
        self.m_cold = int(self.spec["m_cold"])
        self.m_pages = 0
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32
        self.effective_sharp_gate = (
            0.0 if self.cfg.method == "cf2_q4_ward_heavy" else min(max(float(self.cfg.sharp_gate), 0.0), 0.99)
        )

        # Tier 0 BF16 working set
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_score: Optional[torch.Tensor] = None   # [H_kv, L_loc] FP32
        self.local_exp: Optional[torch.Tensor] = None     # [H_kv, L_loc] int16
        self.replay_k: Optional[torch.Tensor] = None
        self.replay_v: Optional[torch.Tensor] = None

        # Tier 1 exact H2O atoms (RHT-Q4 for standard layers, BF16 for protected Layer 0)
        self.atom_k_q4: Optional[torch.Tensor] = None     # [H_kv, N_a, d_h // 2] uint8
        self.atom_k_scale: Optional[torch.Tensor] = None  # [H_kv, N_a] float16
        self.atom_v_q4: Optional[torch.Tensor] = None     # [H_kv, N_a, d_h // 2] uint8
        self.atom_v_scale: Optional[torch.Tensor] = None  # [H_kv, N_a] float16
        self.atom_k_bf16: Optional[torch.Tensor] = None   # [1, H_kv, N_a, d_h] kv_dtype
        self.atom_v_bf16: Optional[torch.Tensor] = None   # [1, H_kv, N_a, d_h] kv_dtype
        self.atom_score: Optional[torch.Tensor] = None    # [H_kv, N_a] float32
        self.atom_exp: Optional[torch.Tensor] = None      # [H_kv, N_a] int16
        self.atom_pos_tag: Optional[torch.Tensor] = None  # [H_kv, N_a] int16

        # Tier 2 pure Operator-Norm Ward + Plane-Bessel prototypes (m_pages = 0)
        self.bulk_state: Optional[V2FoldedBulkState] = None

        # Runtime scalars / transient state (underscore-prefixed -> 0 retained bytes)
        self.fold_watermark: int = 0
        self._reserved_for_replay: int = 0
        self._pending_folded_pos_per_head: Optional[list[set[int]]] = None
        self._last_shape_sig: Optional[tuple[int, int, int, int, bool]] = None
        self._decode_steps: int = 0

    def reset(self) -> None:
        super().reset()
        self.sink_k = self.sink_v = self.local_k = self.local_v = None
        self.local_score = self.local_exp = None
        self.replay_k = self.replay_v = None
        self.atom_k_q4 = self.atom_k_scale = self.atom_v_q4 = self.atom_v_scale = None
        self.atom_k_bf16 = self.atom_v_bf16 = None
        self.atom_score = self.atom_exp = self.atom_pos_tag = None
        self.bulk_state = None
        self.fold_watermark = 0
        self._reserved_for_replay = 0
        self._pending_folded_pos_per_head = None
        self._last_shape_sig = None
        self._decode_steps = 0

    @staticmethod
    def _pos_to_tag16(pos: torch.Tensor) -> torch.Tensor:
        return ((pos.to(torch.int64) & 0xFFFF) - 32768).to(torch.int16)

    @staticmethod
    def _pos_int_to_tag16(pos: int) -> int:
        return int((int(pos) & 0xFFFF) - 32768)

    @staticmethod
    def _tag16_to_abs_pos(tag16: torch.Tensor, ref_pos: int) -> torch.Tensor:
        u16 = tag16.to(torch.int64) + 32768
        base = int(ref_pos) - (int(ref_pos) & 0xFFFF)
        cand = base + u16
        return torch.where(cand > int(ref_pos), cand - 65536, cand)

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_atom_len(self) -> int:
        if self.use_q4:
            return 0 if self.atom_k_q4 is None else int(self.atom_k_q4.shape[1])
        return 0 if self.atom_k_bf16 is None else int(self.atom_k_bf16.shape[2])

    @property
    def active_replay_len(self) -> int:
        return 0 if self.replay_k is None else int(self.replay_k.shape[2])

    def live_retained_bytes(self) -> int:
        total = (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_score)
            + _obj_bytes(self.local_exp)
            + _obj_bytes(self.replay_k)
            + _obj_bytes(self.replay_v)
            + _obj_bytes(self.atom_k_q4)
            + _obj_bytes(self.atom_k_scale)
            + _obj_bytes(self.atom_v_q4)
            + _obj_bytes(self.atom_v_scale)
            + _obj_bytes(self.atom_k_bf16)
            + _obj_bytes(self.atom_v_bf16)
            + _obj_bytes(self.atom_score)
            + _obj_bytes(self.atom_exp)
            + _obj_bytes(self.atom_pos_tag)
        )
        if self.bulk_state is not None:
            total += self.bulk_state.live_bytes()
        return total

    def _maybe_record_peak_live(self, force: bool = False) -> None:
        sig = (
            self.active_sink_len,
            self.active_local_len,
            self.active_atom_len,
            self.active_replay_len,
            self.bulk_state is not None,
        )
        if force or sig != self._last_shape_sig:
            self._last_shape_sig = sig
            cur = self.live_retained_bytes()
            if cur > self.peak_live_bytes:
                self.peak_live_bytes = cur
            self.last_active_read_bytes = cur

    def _ensure_bulk_state(self, device: torch.device, q_energy_hint: Optional[torch.Tensor] = None) -> Optional[V2FoldedBulkState]:
        if self.m_act <= 0:
            return None
        if self.bulk_state is None:
            self.bulk_state = V2FoldedBulkState.create(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                device=device,
                layer_id=self.layer_idx,
                spec=self.spec,
                kv_dtype=self.kv_dtype,
            )
            if q_energy_hint is not None:
                self.bulk_state.q_energy.copy_(q_energy_hint.to(device=device, dtype=torch.float32).clamp(min=1e-8))
        return self.bulk_state

    def _evict_local_to_limit(
        self,
        max_local: int,
        exclude_pos_tags: Optional[set[int]] = None,
        q_energy_hint: Optional[torch.Tensor] = None,
    ) -> None:
        if self.local_k is None or self.local_v is None or self.local_score is None or self.local_exp is None:
            return

        device = self.local_k.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2

        if exclude_pos_tags:
            excl_t = torch.tensor(sorted(exclude_pos_tags), device=device, dtype=torch.int16)
        else:
            excl_t = None

        while self.local_k is not None and int(self.local_k.shape[2]) > max_local:
            assert self.local_v is not None and self.local_score is not None and self.local_exp is not None
            loc_len = int(self.local_k.shape[2])
            excess = loc_len - max_local
            if excl_t is None and excess > self.evict_batch:
                n_move = self.evict_batch
            else:
                n_move = excess

            next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
            next_end = next_start + n_move

            mk_bf = self.local_k[:, :, :n_move, :]
            mv_bf = self.local_v[:, :, :n_move, :]
            mk_f32 = mk_bf[0].to(torch.float32)
            mv_f32 = mv_bf[0].to(torch.float32)
            ms = self.local_score[:, :n_move]
            me = self.local_exp[:, :n_move]
            mpos_abs = torch.arange(next_start, next_end, device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, n_move)
            mpos_tag = self._pos_to_tag16(mpos_abs).contiguous()

            rem_loc = loc_len - n_move
            if rem_loc > 0:
                self.local_k = _compact(self.local_k[:, :, n_move:, :])
                self.local_v = _compact(self.local_v[:, :, n_move:, :])
                self.local_score = _compact(self.local_score[:, n_move:])
                self.local_exp = _compact(self.local_exp[:, n_move:])
            else:
                self.local_k = self.local_v = self.local_score = self.local_exp = None

            if excl_t is not None:
                move_is_rep = torch.isin(mpos_tag, excl_t)
            else:
                move_is_rep = torch.zeros((H_kv, n_move), device=device, dtype=torch.bool)

            drop_k: Optional[torch.Tensor] = None
            drop_v: Optional[torch.Tensor] = None
            drop_w: Optional[torch.Tensor] = None
            drop_p: Optional[torch.Tensor] = None

            if self.atom_cap > 0:
                if self.use_q4:
                    nk_q4, nk_sc = quantize_rht4(mk_f32, layer_id=self.layer_idx, stream=0)
                    nv_q4, nv_sc = quantize_rht4(mv_f32, layer_id=self.layer_idx, stream=1)
                    old_len = 0 if self.atom_k_q4 is None else int(self.atom_k_q4.shape[1])
                    if old_len == 0:
                        cand_kq, cand_ks = nk_q4, nk_sc
                        cand_vq, cand_vs = nv_q4, nv_sc
                        cand_s, cand_e, cand_p = ms.contiguous(), me.contiguous(), mpos_tag
                        cand_abs = mpos_abs
                        cand_rep = move_is_rep
                    else:
                        assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                        assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                        assert self.atom_score is not None and self.atom_exp is not None and self.atom_pos_tag is not None
                        old_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
                        old_rep = (
                            torch.isin(self.atom_pos_tag, excl_t)
                            if excl_t is not None
                            else torch.zeros_like(self.atom_pos_tag, dtype=torch.bool)
                        )
                        cand_kq = torch.cat([self.atom_k_q4, nk_q4], dim=1)
                        cand_ks = torch.cat([self.atom_k_scale, nk_sc], dim=1)
                        cand_vq = torch.cat([self.atom_v_q4, nv_q4], dim=1)
                        cand_vs = torch.cat([self.atom_v_scale, nv_sc], dim=1)
                        cand_s = torch.cat([self.atom_score, ms], dim=1)
                        cand_e = torch.cat([self.atom_exp, me], dim=1)
                        cand_p = torch.cat([self.atom_pos_tag, mpos_tag], dim=1)
                        cand_abs = torch.cat([old_abs, mpos_abs], dim=1)
                        cand_rep = torch.cat([old_rep, move_is_rep], dim=1)

                    tot_cand = int(cand_kq.shape[1])
                    non_rep_min = int((~cand_rep).sum(dim=-1).min().item()) if excl_t is not None else tot_cand
                    keep_k = min(self.atom_cap, non_rep_min)

                    if keep_k < tot_cand:
                        rates = cand_s / cand_e.to(torch.float32).clamp(min=1.0)
                        if excl_t is not None:
                            rates = rates.masked_fill(cand_rep, float("-inf"))
                        order = torch.argsort(rates, dim=-1, descending=True)
                        drop_i = order[:, keep_k:]  # [H_kv, n_drop]
                        n_drop = int(drop_i.shape[1])
                        drop_w_cand = (~torch.gather(cand_rep, 1, drop_i)).to(torch.float32) if excl_t is not None else torch.ones((H_kv, n_drop), device=device, dtype=torch.float32)
                        if excl_t is None or bool((drop_w_cand > 0.0).any()):
                            if old_len == 0:
                                gd = drop_i.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                                drop_k = torch.gather(mk_f32, 1, gd)
                                drop_v = torch.gather(mv_f32, 1, gd)
                            else:
                                assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                                assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                                from_new = drop_i >= old_len
                                old_idx = drop_i.clamp(max=old_len - 1)
                                new_idx = (drop_i - old_len).clamp(min=0)
                                g_old_q = old_idx.unsqueeze(-1).expand(H_kv, n_drop, half)
                                old_k_sel = dequantize_rht4_unrotated(
                                    torch.gather(self.atom_k_q4, 1, g_old_q),
                                    torch.gather(self.atom_k_scale, 1, old_idx),
                                    layer_id=self.layer_idx,
                                    stream=0,
                                )
                                old_v_sel = dequantize_rht4_unrotated(
                                    torch.gather(self.atom_v_q4, 1, g_old_q),
                                    torch.gather(self.atom_v_scale, 1, old_idx),
                                    layer_id=self.layer_idx,
                                    stream=1,
                                )
                                g_new_d = new_idx.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                                new_k_sel = torch.gather(mk_f32, 1, g_new_d)
                                new_v_sel = torch.gather(mv_f32, 1, g_new_d)
                                drop_k = torch.where(from_new.unsqueeze(-1), new_k_sel, old_k_sel)
                                drop_v = torch.where(from_new.unsqueeze(-1), new_v_sel, old_v_sel)
                            drop_w = drop_w_cand
                            drop_p = torch.gather(cand_abs, 1, drop_i)

                        if keep_k > 0:
                            top_i, _ = torch.sort(order[:, :keep_k], dim=-1)
                            g_q = top_i.unsqueeze(-1).expand(H_kv, keep_k, half)
                            self.atom_k_q4 = torch.gather(cand_kq, 1, g_q).contiguous()
                            self.atom_k_scale = torch.gather(cand_ks, 1, top_i).contiguous()
                            self.atom_v_q4 = torch.gather(cand_vq, 1, g_q).contiguous()
                            self.atom_v_scale = torch.gather(cand_vs, 1, top_i).contiguous()
                            self.atom_score = torch.gather(cand_s, 1, top_i).contiguous()
                            self.atom_exp = torch.gather(cand_e, 1, top_i).contiguous()
                            self.atom_pos_tag = torch.gather(cand_p, 1, top_i).contiguous()
                        else:
                            self.atom_k_q4 = self.atom_k_scale = self.atom_v_q4 = self.atom_v_scale = None
                            self.atom_score = self.atom_exp = self.atom_pos_tag = None
                        self.compactions += 1
                    else:
                        self.atom_k_q4, self.atom_k_scale = cand_kq.contiguous(), cand_ks.contiguous()
                        self.atom_v_q4, self.atom_v_scale = cand_vq.contiguous(), cand_vs.contiguous()
                        self.atom_score, self.atom_exp, self.atom_pos_tag = (
                            cand_s.contiguous(),
                            cand_e.contiguous(),
                            cand_p.contiguous(),
                        )
                else:
                    # Protected Layer 0 BF16 atoms
                    old_len = 0 if self.atom_k_bf16 is None else int(self.atom_k_bf16.shape[2])
                    if old_len == 0:
                        cand_k = _compact(mk_bf)
                        cand_v = _compact(mv_bf)
                        cand_s, cand_e, cand_p = _compact(ms), _compact(me), mpos_tag
                        cand_abs = mpos_abs
                        cand_rep = move_is_rep
                    else:
                        assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                        assert self.atom_score is not None and self.atom_exp is not None and self.atom_pos_tag is not None
                        old_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
                        old_rep = (
                            torch.isin(self.atom_pos_tag, excl_t)
                            if excl_t is not None
                            else torch.zeros_like(self.atom_pos_tag, dtype=torch.bool)
                        )
                        cand_k = torch.cat([self.atom_k_bf16, mk_bf], dim=2)
                        cand_v = torch.cat([self.atom_v_bf16, mv_bf], dim=2)
                        cand_s = torch.cat([self.atom_score, ms], dim=1)
                        cand_e = torch.cat([self.atom_exp, me], dim=1)
                        cand_p = torch.cat([self.atom_pos_tag, mpos_tag], dim=1)
                        cand_abs = torch.cat([old_abs, mpos_abs], dim=1)
                        cand_rep = torch.cat([old_rep, move_is_rep], dim=1)

                    tot_cand = int(cand_k.shape[2])
                    non_rep_min = int((~cand_rep).sum(dim=-1).min().item()) if excl_t is not None else tot_cand
                    keep_k = min(self.atom_cap, non_rep_min)

                    if keep_k < tot_cand:
                        rates = cand_s / cand_e.to(torch.float32).clamp(min=1.0)
                        if excl_t is not None:
                            rates = rates.masked_fill(cand_rep, float("-inf"))
                        order = torch.argsort(rates, dim=-1, descending=True)
                        drop_i = order[:, keep_k:]
                        n_drop = int(drop_i.shape[1])
                        drop_w_cand = (~torch.gather(cand_rep, 1, drop_i)).to(torch.float32) if excl_t is not None else torch.ones((H_kv, n_drop), device=device, dtype=torch.float32)
                        if excl_t is None or bool((drop_w_cand > 0.0).any()):
                            gd = drop_i.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                            drop_k = torch.gather(cand_k[0], 1, gd).to(torch.float32)
                            drop_v = torch.gather(cand_v[0], 1, gd).to(torch.float32)
                            drop_w = drop_w_cand
                            drop_p = torch.gather(cand_abs, 1, drop_i)

                        if keep_k > 0:
                            top_i, _ = torch.sort(order[:, :keep_k], dim=-1)
                            gb = top_i.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, keep_k, d_h)
                            self.atom_k_bf16 = torch.gather(cand_k, 2, gb).contiguous()
                            self.atom_v_bf16 = torch.gather(cand_v, 2, gb).contiguous()
                            self.atom_score = torch.gather(cand_s, 1, top_i).contiguous()
                            self.atom_exp = torch.gather(cand_e, 1, top_i).contiguous()
                            self.atom_pos_tag = torch.gather(cand_p, 1, top_i).contiguous()
                        else:
                            self.atom_k_bf16 = self.atom_v_bf16 = None
                            self.atom_score = self.atom_exp = self.atom_pos_tag = None
                        self.compactions += 1
                    else:
                        self.atom_k_bf16, self.atom_v_bf16 = cand_k.contiguous(), cand_v.contiguous()
                        self.atom_score, self.atom_exp, self.atom_pos_tag = (
                            cand_s.contiguous(),
                            cand_e.contiguous(),
                            cand_p.contiguous(),
                        )
            else:
                drop_k = mk_f32
                drop_v = mv_f32
                drop_w = (~move_is_rep).to(torch.float32)
                drop_p = mpos_abs

            gamma_step = torch.full((H_kv,), float(self.cfg.alpha) ** n_move, device=device, dtype=torch.float32)
            if drop_k is not None and drop_v is not None and drop_w is not None and drop_p is not None and self.m_act > 0:
                bulk = self._ensure_bulk_state(device, q_energy_hint=q_energy_hint)
                assert bulk is not None
                v2_fold_tokens(
                    bulk,
                    drop_k,
                    drop_v,
                    drop_p,
                    drop_w,
                    gamma_step,
                    self.cfg,
                    n_sink=self.n_sink,
                    refresh_cache=(rem_loc <= max_local),
                )
            elif self.bulk_state is not None and float(self.cfg.alpha) < 1.0:
                self.bulk_state.act_n.mul_(gamma_step.unsqueeze(-1))
                if self.bulk_state.cold_n is not None:
                    self.bulk_state.cold_n.mul_(gamma_step.unsqueeze(-1))
                self.bulk_state.head_scalars[:, 0].mul_(gamma_step)
                if rem_loc <= max_local:
                    self.bulk_state.refresh_cumulant_cache(self.cfg)
                else:
                    self.bulk_state._cache_dirty = True

            self.fold_watermark = next_end
            self.pages_folded += 1

    def prepare_unaligned_replay_arena(self, replayed_positions: list[int]) -> list[int]:
        """Shrink idle window, deduplicate Tier-1 atoms, and track per-head folded replay positions."""
        self.replay_k = None
        self.replay_v = None
        self._reserved_for_replay = 0
        self._pending_folded_pos_per_head = None

        cand = sorted(set(int(p) for p in replayed_positions if self.n_sink <= int(p) < self.committed_pos))
        if not cand or self.page_reserve <= 0:
            return []
        cand = cand[: self.page_reserve]

        for _ in range(3):
            if not cand:
                break
            target_local = max(self.base_win, self.idle_win - len(cand))
            eff_retained_local = min(self.active_local_len, target_local)
            retained_local_start = self.committed_pos - eff_retained_local
            filtered = [p for p in cand if p < retained_local_start]
            if len(filtered) == len(cand):
                break
            cand = filtered

        if not cand:
            return []

        local_start_cur = self.committed_pos - self.active_local_len
        atom_pos_sets: Optional[list[set[int]]] = None
        if self.atom_pos_tag is not None and self.atom_pos_tag.numel() > 0:
            atom_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
            atom_pos_sets = [set(int(x) for x in row) for row in atom_abs.detach().to("cpu").tolist()]

        self._pending_folded_pos_per_head = [
            {p for p in cand if p < local_start_cur and (atom_pos_sets is None or p not in atom_pos_sets[h])}
            for h in range(self.num_kv_heads)
        ]

        p_cnt = len(cand)
        self._reserved_for_replay = p_cnt
        pos_tags = set(self._pos_int_to_tag16(p) for p in cand)
        target_local = max(self.base_win, self.idle_win - p_cnt)
        self._evict_local_to_limit(target_local, exclude_pos_tags=pos_tags)

        # Remove any matching exact Tier-1 atom (folding any rectangular non-dup overflow into Ward!)
        if self.atom_pos_tag is not None and self.active_atom_len > 0 and pos_tags:
            assert self.atom_score is not None and self.atom_exp is not None
            device = self.atom_pos_tag.device
            H_kv, cur_a = self.atom_pos_tag.shape
            d_h = self.head_dim
            half = d_h // 2
            excl_t = torch.tensor(sorted(pos_tags), device=device, dtype=torch.int16)
            is_dup = torch.isin(self.atom_pos_tag, excl_t)
            if bool(is_dup.any()):
                keep_a = int((~is_dup).sum(dim=-1).min().item())
                old_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
                rates = (self.atom_score / self.atom_exp.to(torch.float32).clamp(min=1.0)).masked_fill(is_dup, float("-inf"))
                order = torch.argsort(rates, dim=-1, descending=True)
                drop_i = order[:, keep_a:]
                n_drop = int(drop_i.shape[1])
                extra_w = (~torch.gather(is_dup, 1, drop_i)).to(torch.float32)
                has_extra = bool((extra_w > 0.0).any())

                extra_k = extra_v = extra_p = None
                if has_extra and self.m_act > 0:
                    extra_p = torch.gather(old_abs, 1, drop_i)
                    if self.use_q4:
                        assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                        assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                        g_dq = drop_i.unsqueeze(-1).expand(H_kv, n_drop, half)
                        extra_k = dequantize_rht4_unrotated(
                            torch.gather(self.atom_k_q4, 1, g_dq),
                            torch.gather(self.atom_k_scale, 1, drop_i),
                            layer_id=self.layer_idx,
                            stream=0,
                        )
                        extra_v = dequantize_rht4_unrotated(
                            torch.gather(self.atom_v_q4, 1, g_dq),
                            torch.gather(self.atom_v_scale, 1, drop_i),
                            layer_id=self.layer_idx,
                            stream=1,
                        )
                    else:
                        assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                        g_dd = drop_i.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                        extra_k = torch.gather(self.atom_k_bf16[0], 1, g_dd).to(torch.float32)
                        extra_v = torch.gather(self.atom_v_bf16[0], 1, g_dd).to(torch.float32)

                if keep_a <= 0:
                    self.atom_k_q4 = self.atom_k_scale = self.atom_v_q4 = self.atom_v_scale = None
                    self.atom_k_bf16 = self.atom_v_bf16 = None
                    self.atom_score = self.atom_exp = self.atom_pos_tag = None
                else:
                    top_i, _ = torch.sort(order[:, :keep_a], dim=-1)
                    if self.use_q4:
                        assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                        assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                        gq = top_i.unsqueeze(-1).expand(H_kv, keep_a, half)
                        self.atom_k_q4 = torch.gather(self.atom_k_q4, 1, gq).contiguous()
                        self.atom_k_scale = torch.gather(self.atom_k_scale, 1, top_i).contiguous()
                        self.atom_v_q4 = torch.gather(self.atom_v_q4, 1, gq).contiguous()
                        self.atom_v_scale = torch.gather(self.atom_v_scale, 1, top_i).contiguous()
                    else:
                        assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                        gb = top_i.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, keep_a, d_h)
                        self.atom_k_bf16 = torch.gather(self.atom_k_bf16, 2, gb).contiguous()
                        self.atom_v_bf16 = torch.gather(self.atom_v_bf16, 2, gb).contiguous()
                    self.atom_score = torch.gather(self.atom_score, 1, top_i).contiguous()
                    self.atom_exp = torch.gather(self.atom_exp, 1, top_i).contiguous()
                    self.atom_pos_tag = torch.gather(self.atom_pos_tag, 1, top_i).contiguous()

                if has_extra and extra_k is not None and extra_v is not None and extra_p is not None and self.m_act > 0:
                    bulk = self._ensure_bulk_state(device)
                    assert bulk is not None
                    v2_fold_tokens(
                        bulk,
                        extra_k,
                        extra_v,
                        extra_p,
                        extra_w,
                        torch.ones((H_kv,), device=device, dtype=torch.float32),
                        self.cfg,
                        n_sink=self.n_sink,
                    )

        self._maybe_record_peak_live(force=True)
        return cand

    def _subtract_ward_mass_for_replay(
        self,
        k_rec: torch.Tensor,
        v_rec: torch.Tensor,
        rec_pos_ids: torch.Tensor,
    ) -> None:
        """Subtract 1.0 mass from each folded replayed token's nearest positive-mass active/cold Ward prototype."""
        if self._pending_folded_pos_per_head is None or self.bulk_state is None or not self.bulk_state.has_mass():
            return
        R = int(k_rec.shape[2])
        if R <= 0:
            return
        H_kv = self.num_kv_heads
        device = k_rec.device
        pos_list = [int(p) for p in rec_pos_ids.detach().to("cpu").tolist()]
        if len(pos_list) != R:
            return

        mask_rows: list[list[bool]] = []
        any_folded = False
        for h in range(H_kv):
            pend_h = self._pending_folded_pos_per_head[h]
            row = []
            for p in pos_list:
                if p in pend_h:
                    row.append(True)
                    pend_h.discard(p)
                    any_folded = True
                else:
                    row.append(False)
            mask_rows.append(row)
        if not any_folded:
            return

        bulk = self.bulk_state
        af = bulk.act_filled
        cf = bulk.cold_filled if (bulk.m_cold > 0 and bulk.cold_k_q4 is not None and bulk.cold_n is not None) else 0
        if af + cf <= 0:
            return

        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        parts_n: list[torch.Tensor] = []
        if af > 0:
            parts_k.append(bulk.act_k[:, :af, :])
            parts_v.append(bulk.act_v[:, :af, :])
            parts_n.append(bulk.act_n[:, :af])
        if cf > 0:
            assert bulk.cold_k_q4 is not None and bulk.cold_k_scale is not None
            assert bulk.cold_v_q4 is not None and bulk.cold_v_scale is not None
            assert bulk.cold_n is not None
            parts_k.append(
                dequantize_rht4_unrotated(bulk.cold_k_q4[:, :cf, :], bulk.cold_k_scale[:, :cf], layer_id=bulk.layer_id, stream=0)
            )
            parts_v.append(
                dequantize_rht4_unrotated(bulk.cold_v_q4[:, :cf, :], bulk.cold_v_scale[:, :cf], layer_id=bulk.layer_id, stream=1)
            )
            parts_n.append(bulk.cold_n[:, :cf])

        K_proto = parts_k[0] if len(parts_k) == 1 else torch.cat(parts_k, dim=1)
        V_proto = parts_v[0] if len(parts_v) == 1 else torch.cat(parts_v, dim=1)
        N_proto = parts_n[0] if len(parts_n) == 1 else torch.cat(parts_n, dim=1)

        folded_mask = torch.tensor(mask_rows, device=device, dtype=torch.bool)
        k_rec_f32 = k_rec[0].to(torch.float32)  # [H_kv, R, d_h]
        v_rec_f32 = v_rec[0].to(torch.float32)

        if bool(self.cfg.v2_use_op_ward):
            qw = bulk.q_energy / bulk.q_energy.mean(dim=-1, keepdim=True).clamp(min=1e-8)
            qw_sqrt = torch.sqrt(qw.clamp(min=1e-6))
            Kw_rec = k_rec_f32 * qw_sqrt.unsqueeze(1)
            Kw_proto = K_proto * qw_sqrt.unsqueeze(1)
            dist = torch.cdist(Kw_rec, Kw_proto).pow(2)
            alpha_v = float(self.cfg.v2_op_ward_alpha_v)
            if alpha_v > 0.0:
                vs2 = bulk.head_scalars[:, 1].clamp(min=1e-6)
                dv2 = torch.cdist(v_rec_f32, V_proto).pow(2) / vs2[:, None, None]
                dist = dist * (1.0 + alpha_v * dv2)
        else:
            kr_low, _ = _split_rope_low_hi_views(k_rec_f32)
            kc_low, _ = _split_rope_low_hi_views(K_proto)
            d_low = kr_low.shape[-2] * kr_low.shape[-1]
            kr_n = F.normalize(kr_low.reshape(H_kv, R, d_low), dim=-1, eps=1e-6)
            kc_n = F.normalize(kc_low.reshape(H_kv, af + cf, d_low), dim=-1, eps=1e-6)
            dist = (2.0 * (1.0 - torch.bmm(kr_n, kc_n.transpose(1, 2)))).clamp(min=0.0)

        dist = dist.masked_fill((N_proto <= 0.0).unsqueeze(1), float("inf"))
        min_d, nearest = dist.min(dim=-1)  # [H_kv, R]
        valid_sub = folded_mask & torch.isfinite(min_d)
        sub_counts = torch.zeros_like(N_proto)
        sub_counts.scatter_add_(1, nearest, valid_sub.to(torch.float32))
        new_N = (N_proto - sub_counts).clamp(min=0.0)

        if af > 0:
            bulk.act_n[:, :af].copy_(new_N[:, :af])
        if cf > 0:
            assert bulk.cold_n is not None
            bulk.cold_n[:, :cf].copy_(new_N[:, af : af + cf])
        bulk.head_scalars[:, 0].copy_(new_N.sum(dim=-1))
        bulk._has_mass_flag = bool((new_N > 0.0).any().item())
        bulk.refresh_cumulant_cache(self.cfg)

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            k_ctx = torch.cat([self.sink_k, k_rope], dim=2)
            v_ctx = torch.cat([self.sink_v, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        k_rec = _compact(k_rope[:, :, warm_len:, :].detach())
        v_rec = _compact(v[:, :, warm_len:, :].detach())
        if self.replay_k is None:
            self.replay_k = k_rec
            self.replay_v = v_rec
        else:
            assert self.replay_v is not None
            self.replay_k = torch.cat([self.replay_k, k_rec], dim=2).contiguous()
            self.replay_v = torch.cat([self.replay_v, v_rec], dim=2).contiguous()

        if pos_ids is not None and self._pending_folded_pos_per_head is not None:
            self._subtract_ward_mass_for_replay(k_rec, v_rec, pos_ids[warm_len:])

        self._maybe_record_peak_live(force=True)
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = q_rope.shape[2]
        device = q_rope.device
        H_kv, H_q, d_h = self.num_kv_heads, self.num_q_heads, self.head_dim
        G = H_q // H_kv
        orig_dtype = q_rope.dtype

        sink_cur = self.active_sink_len
        loc_cur = self.active_local_len
        atom_cur = self.active_atom_len
        rep_cur = self.active_replay_len

        take_sink = min(q_len, max(0, self.n_sink - sink_cur))
        if take_sink > 0:
            sk, sv = _compact(k_rope[:, :, :take_sink, :]), _compact(v[:, :, :take_sink, :])
            if self.sink_k is None:
                self.sink_k, self.sink_v = sk, sv
            else:
                assert self.sink_v is not None
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)
        if take_sink < q_len:
            loc_add = q_len - take_sink
            lk, lv = _compact(k_rope[:, :, take_sink:, :]), _compact(v[:, :, take_sink:, :])
            zs = torch.zeros((H_kv, loc_add), device=device, dtype=torch.float32)
            ze = torch.zeros((H_kv, loc_add), device=device, dtype=torch.int16)
            if self.local_k is None:
                self.local_k, self.local_v, self.local_score, self.local_exp = lk, lv, zs, ze
            else:
                assert self.local_v is not None and self.local_score is not None and self.local_exp is not None
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)
                self.local_score = torch.cat([self.local_score, zs], dim=1)
                self.local_exp = torch.cat([self.local_exp, ze], dim=1)

        sink_now = self.active_sink_len
        loc_now = self.active_local_len
        self.committed_pos += q_len
        tot_exact = sink_now + atom_cur + rep_cur + loc_now
        if tot_exact > self.peak_kv_tokens:
            self.peak_kv_tokens = tot_exact

        # Assemble BF16 exact part: [sinks, (optional Layer-0 BF16 atoms), replay, local]
        bf_k_parts: list[torch.Tensor] = []
        bf_v_parts: list[torch.Tensor] = []
        off_bf = 0
        if self.sink_k is not None and sink_now > 0:
            assert self.sink_v is not None
            bf_k_parts.append(self.sink_k)
            bf_v_parts.append(self.sink_v)
            off_bf += sink_now
        bf_atom_off = off_bf
        if not self.use_q4 and atom_cur > 0 and self.atom_k_bf16 is not None and self.atom_v_bf16 is not None:
            bf_k_parts.append(self.atom_k_bf16)
            bf_v_parts.append(self.atom_v_bf16)
            off_bf += atom_cur
        if rep_cur > 0 and self.replay_k is not None and self.replay_v is not None:
            bf_k_parts.append(self.replay_k)
            bf_v_parts.append(self.replay_v)
            off_bf += rep_cur
        loc_off = off_bf
        if self.local_k is not None and loc_now > 0:
            assert self.local_v is not None
            bf_k_parts.append(self.local_k)
            bf_v_parts.append(self.local_v)
            off_bf += loc_now

        k_bf = (bf_k_parts[0] if len(bf_k_parts) == 1 else torch.cat(bf_k_parts, dim=2))[0].to(torch.float32)
        v_bf = (bf_v_parts[0] if len(bf_v_parts) == 1 else torch.cat(bf_v_parts, dim=2))[0].to(torch.float32)
        C_bf = int(k_bf.shape[1])
        past_bf = C_bf - q_len
        k_bf_t = k_bf.transpose(1, 2)

        has_q4 = self.use_q4 and atom_cur > 0 and self.atom_k_q4 is not None and self.atom_v_q4 is not None
        if has_q4:
            assert self.atom_k_q4 is not None and self.atom_k_scale is not None
            assert self.atom_v_q4 is not None and self.atom_v_scale is not None
            k_q4_rht = unpack_lloyd4(self.atom_k_q4, self.atom_k_scale, dtype=torch.float32)
            v_q4_rht = unpack_lloyd4(self.atom_v_q4, self.atom_v_scale, dtype=torch.float32)
            k_q4_t = k_q4_rht.transpose(1, 2)
        else:
            k_q4_t = v_q4_rht = None

        q_g = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32)
        q2_mean: Optional[torch.Tensor] = None
        if not is_decode:
            q2_mean = (q_g * q_g).mean(dim=(1, 2)).clamp(min=1e-8)
            if self.bulk_state is not None:
                self.bulk_state.q_energy.mul_(0.90).add_(0.10 * q2_mean)

        proto_k = proto_v = proto_bias = None
        proto_active = False
        if self.bulk_state is not None and self.cfg.gamma_fold > 0.0 and self.bulk_state.has_mass():
            proto_k, proto_v, proto_bias, proto_active = v2_plane_bessel_readout(
                self.bulk_state,
                q_g * float(scaling),
                self.cfg,
            )
        proto_kt = proto_k.transpose(1, 2) if (proto_active and proto_k is not None) else None

        mass_bf = torch.zeros((H_kv, C_bf), device=device, dtype=torch.float32)
        mass_q4 = torch.zeros((H_kv, atom_cur), device=device, dtype=torch.float32) if has_q4 else None
        out_chunks = []
        fold_share_acc_t: Optional[torch.Tensor] = None
        sg = self.effective_sharp_gate
        q_tile = 128
        inv_g = 1.0 / float(G)
        k_idx_all = torch.arange(C_bf, device=device) if q_len > 1 else None

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)

            logits_bf = torch.bmm(q_blk, k_bf_t).view(H_kv, G, qt, C_bf)
            logits_bf.mul_(float(scaling))
            if q_len > 1 and k_idx_all is not None:
                q_idx = torch.arange(q0, q1, device=device) + past_bf
                logits_bf.masked_fill_((k_idx_all[None, :] > q_idx[:, None])[None, None, :, :], float("-inf"))
            mx_bf = logits_bf.max(dim=-1).values
            logits_bf.sub_(mx_bf.unsqueeze(-1)).exp_()
            exp_bf = logits_bf
            den_bf = exp_bf.sum(dim=-1)
            acc_bf = torch.bmm(exp_bf.reshape(H_kv, G * qt, C_bf), v_bf).view(H_kv, G, qt, d_h)

            if has_q4 and k_q4_t is not None and v_q4_rht is not None:
                q_rht = rht_forward(q_blk, layer_id=self.layer_idx, stream=0)
                logits_q4 = torch.bmm(q_rht, k_q4_t).view(H_kv, G, qt, atom_cur)
                logits_q4.mul_(float(scaling))
                mx_q4 = logits_q4.max(dim=-1).values
                logits_q4.sub_(mx_q4.unsqueeze(-1)).exp_()
                exp_q4 = logits_q4
                den_q4 = exp_q4.sum(dim=-1)
                acc_q4_rht = torch.bmm(exp_q4.reshape(H_kv, G * qt, atom_cur), v_q4_rht)
                acc_q4 = rht_inverse(acc_q4_rht, layer_id=self.layer_idx, stream=1).view(H_kv, G, qt, d_h)

                mx_ex = torch.maximum(mx_bf, mx_q4)
                w0 = torch.exp(mx_bf - mx_ex)
                w1 = torch.exp(mx_q4 - mx_ex)
                den_ex = w0 * den_bf + w1 * den_q4
                acc_ex = w0.unsqueeze(-1) * acc_bf + w1.unsqueeze(-1) * acc_q4
            else:
                mx_ex = mx_bf
                w0 = torch.ones_like(mx_bf)
                w1 = None
                exp_q4 = None
                den_ex = den_bf
                acc_ex = acc_bf

            if proto_active and proto_kt is not None and proto_v is not None and proto_bias is not None:
                M_eff = proto_v.shape[1]
                p_logits = torch.bmm(q_blk, proto_kt).view(H_kv, G, qt, M_eff)
                p_logits.mul_(float(scaling)).add_(proto_bias[:, :, q0:q1, :])
                if sg > 0.0:
                    g_sharp = (1.0 - sg / den_ex.clamp(min=1.0)).clamp(min=1.0 - sg, max=1.0)
                    p_logits.add_(torch.log(g_sharp).unsqueeze(-1))

                mx_p = p_logits.max(dim=-1).values
                valid_p = torch.isfinite(mx_p)
                safe_mx_p = torch.where(valid_p, mx_p, torch.zeros_like(mx_p))
                p_logits.sub_(safe_mx_p.unsqueeze(-1)).clamp_(max=0.0).exp_()
                p_logits.masked_fill_(~valid_p.unsqueeze(-1), 0.0)
                exp_p = p_logits
                den_p = exp_p.sum(dim=-1)
                acc_p = torch.bmm(exp_p.reshape(H_kv, G * qt, M_eff), proto_v).view(H_kv, G, qt, d_h)

                m_star = torch.where(valid_p, torch.maximum(mx_ex, mx_p), mx_ex)
                w_ex = torch.exp(mx_ex - m_star)
                w_p = torch.where(valid_p, torch.exp((mx_p - m_star).clamp(max=0.0)), torch.zeros_like(mx_ex))
                denom = (w_ex * den_ex + w_p * den_p).clamp(min=1e-30)
                out_blk = (w_ex.unsqueeze(-1) * acc_ex + w_p.unsqueeze(-1) * acc_p) / denom.unsqueeze(-1)
                f_term = ((w_p * den_p) / denom).mean() * float(qt)
                fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)
            else:
                w_ex = torch.ones_like(mx_ex)
                denom = den_ex.clamp(min=1e-30)
                out_blk = acc_ex / denom.unsqueeze(-1)

            exp_bf.mul_((w_ex * w0 / denom).unsqueeze(-1))
            mass_bf.add_(exp_bf.sum(dim=(1, 2)), alpha=inv_g)
            if has_q4 and mass_q4 is not None and w1 is not None and exp_q4 is not None:
                exp_q4.mul_((w_ex * w1 / denom).unsqueeze(-1))
                mass_q4.add_(exp_q4.sum(dim=(1, 2)), alpha=inv_g)

            out_chunks.append(out_blk)

        if proto_active and fold_share_acc_t is not None:
            if self.fold_weight_sum_t is None:
                self.fold_weight_sum_t = fold_share_acc_t
            else:
                self.fold_weight_sum_t = self.fold_weight_sum_t + fold_share_acc_t
            self.fold_weight_steps += q_len

        if has_q4 and mass_q4 is not None and self.atom_score is not None and self.atom_exp is not None:
            self.atom_score.add_(mass_q4)
            self.atom_exp.copy_((self.atom_exp.to(torch.int32) + q_len).clamp(max=32767).to(torch.int16))
        elif not self.use_q4 and atom_cur > 0 and self.atom_score is not None and self.atom_exp is not None:
            self.atom_score.add_(mass_bf[:, bf_atom_off : bf_atom_off + atom_cur])
            self.atom_exp.copy_((self.atom_exp.to(torch.int32) + q_len).clamp(max=32767).to(torch.int16))

        if loc_now > 0 and self.local_score is not None and self.local_exp is not None:
            self.local_score.add_(mass_bf[:, loc_off : loc_off + loc_now])
            if loc_cur > 0:
                self.local_exp[:, :loc_cur] = (
                    (self.local_exp[:, :loc_cur].to(torch.int32) + q_len).clamp(max=32767).to(torch.int16)
                )
            if loc_now > loc_cur:
                loc_new = loc_now - loc_cur
                exp_add = (
                    torch.arange(loc_new, 0, -1, device=device, dtype=torch.int32)
                    .clamp(max=32767)
                    .to(torch.int16)
                    .unsqueeze(0)
                )
                self.local_exp[:, loc_cur:] = (
                    (self.local_exp[:, loc_cur:].to(torch.int32) + exp_add.to(torch.int32))
                    .clamp(max=32767)
                    .to(torch.int16)
                )

        max_loc_now = max(self.base_win, self.idle_win - max(self._reserved_for_replay, self.active_replay_len))
        self._evict_local_to_limit(max_loc_now, q_energy_hint=q2_mean)
        if is_decode:
            self._decode_steps += 1
            self._maybe_record_peak_live(force=(self._decode_steps == 1))
        else:
            self._maybe_record_peak_live(force=True)

        out_full = torch.cat(out_chunks, dim=2)
        return out_full.reshape(H_q, q_len, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)


# ==============================================================================
# Context Folding 2.0 Cycle 2 Engines:
#   - CF2Cycle2ElasticLayerState  ("cf2_c2a_elastic")
#   - CF2Cycle2UnifiedLayerState  ("cf2_c2b_unified", "cf2_c2c_calibrated", "cf2_c2c_surp")
# ==============================================================================


class CF2Cycle2ElasticLayerState(BaseLayerKVState):
    """
    Cycle 2 Rung 1 (`cf2_c2a_elastic` — Elastic Core):
      - Tier 0: n_sink=48, window=128 (4K) / 256 (16K/32K), page_reserve=0, alpha=1.0 exact!
      - Tier 1: Elastic RHT-Q4 atoms (~1,209 idle at 4K 15%, Layer-0 BF16) scored by
        Value-Weighted 3-Token-Cohesive H2O (zero lm_head hook!), score-first topk before RHT pack.
      - Tier 2: All-Active FP16 Additive Coherent-RoPE + Radial + Value Joint Ward (zero frozen cold bank!),
        exact un-halved kappa_bessel = 1.0 readout.
      - Replay: 1:1 RHT-Q4 swap on L1..L-1 (BF16 on L0) with atoms-win deduplication & exact integer
        mass conservation (sinks + local + Tier1 + sum(proto_n) == committed_pos).
      - Speed: Single-shot chunk eviction, decode 64-token hysteresis, zero .item()/any() syncs,
        hoisted rht_forward(q) once per layer.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spec = self.budget["v2_layer0_spec"] if self.layer_idx == 0 else self.budget["v2_std_spec"]
        self.use_q4 = bool(self.spec["use_q4"])
        self.n_sink = int(self.budget["effective_n_sink"])
        self.base_win = int(self.spec["base_win"])
        self.page_reserve = 0
        self.hysteresis = int(self.spec.get("hysteresis", min(64, max(16, self.base_win // 2))))
        self.atom_cap = int(self.spec["atom_cap"])
        self.m_proto = int(self.spec["m_proto"])
        self.replay_max_tokens = int(self.budget.get("cf2_replay_max_tokens", 0))
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        # Tier 0 BF16 working set
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_score: Optional[torch.Tensor] = None   # [H_kv, L_loc] FP32
        self.local_exp: Optional[torch.Tensor] = None     # [H_kv, L_loc] int16

        # Tier 1 exact atoms (pinned replay atoms use negative atom_exp = -1 - exp, 0 extra bytes!)
        self.atom_k_q4: Optional[torch.Tensor] = None     # [H_kv, N_a, d_h // 2] uint8
        self.atom_k_scale: Optional[torch.Tensor] = None  # [H_kv, N_a] float16
        self.atom_v_q4: Optional[torch.Tensor] = None     # [H_kv, N_a, d_h // 2] uint8
        self.atom_v_scale: Optional[torch.Tensor] = None  # [H_kv, N_a] float16
        self.atom_k_bf16: Optional[torch.Tensor] = None   # [1, H_kv, N_a, d_h] kv_dtype
        self.atom_v_bf16: Optional[torch.Tensor] = None   # [1, H_kv, N_a, d_h] kv_dtype
        self.atom_score: Optional[torch.Tensor] = None    # [H_kv, N_a] float32
        self.atom_exp: Optional[torch.Tensor] = None      # [H_kv, N_a] int16 (< 0 => pinned)
        self.atom_pos_tag: Optional[torch.Tensor] = None  # [H_kv, N_a] int16

        # Tier 2 All-Active FP16 Joint Ward prototypes
        self.bulk_state: Optional[C2FoldedWardState] = None

        # Transient runtime fields (underscore-prefixed -> 0 retained bytes)
        self.fold_watermark: int = 0
        self._last_inv_freq: Optional[torch.Tensor] = None
        self._last_shape_sig: Optional[tuple[int, int, int, bool]] = None
        self._decode_steps: int = 0
        self._decode_evictions: int = 0
        self._n_pinned_replay: int = 0
        self._last_atoms_kept: int = 0
        self._diag_fold_hook: Optional[Callable[[torch.Tensor, torch.Tensor, list], None]] = None
        self._doc_ended: bool = False
        self._cal_steps: int = 0

    def on_doc_end(self) -> None:
        """Freeze document-only online kappa_h calibration once document ingestion completes."""
        self._doc_ended = True

    def reset(self) -> None:
        super().reset()
        self._doc_ended = False
        self._cal_steps = 0
        self.sink_k = self.sink_v = self.local_k = self.local_v = None
        self.local_score = self.local_exp = None
        self.atom_k_q4 = self.atom_k_scale = self.atom_v_q4 = self.atom_v_scale = None
        self.atom_k_bf16 = self.atom_v_bf16 = None
        self.atom_score = self.atom_exp = self.atom_pos_tag = None
        self.bulk_state = None
        self.fold_watermark = 0
        self._last_inv_freq = None
        self._last_shape_sig = None
        self._decode_steps = 0
        self._decode_evictions = 0
        self._n_pinned_replay = 0
        self._last_atoms_kept = 0

    @staticmethod
    def _pos_to_tag16(pos: torch.Tensor) -> torch.Tensor:
        return ((pos.to(torch.int64) & 0xFFFF) - 32768).to(torch.int16)

    @staticmethod
    def _tag16_to_abs_pos(tag16: torch.Tensor, ref_pos: int) -> torch.Tensor:
        u16 = tag16.to(torch.int64) + 32768
        base = int(ref_pos) - (int(ref_pos) & 0xFFFF)
        cand = base + u16
        return torch.where(cand > int(ref_pos), cand - 65536, cand)

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_atom_len(self) -> int:
        if self.use_q4:
            return 0 if self.atom_k_q4 is None else int(self.atom_k_q4.shape[1])
        return 0 if self.atom_k_bf16 is None else int(self.atom_k_bf16.shape[2])

    @property
    def active_replay_len(self) -> int:
        return int(self._n_pinned_replay)

    def mass_conservation_per_head(self) -> tuple[torch.Tensor, int]:
        """Exact per-KV-head mass sum: sinks + local + Tier1_atoms + sum(proto_n) == committed_pos."""
        base = float(self.active_sink_len + self.active_local_len + self.active_atom_len)
        if self.bulk_state is not None and self.bulk_state.filled > 0:
            proto_m = self.bulk_state.proto_n[:, : self.bulk_state.filled].sum(dim=-1).to(torch.float64)
            return proto_m + base, int(self.committed_pos)
        dev = self.sink_k.device if self.sink_k is not None else torch.device("cpu")
        return torch.full((self.num_kv_heads,), base, device=dev, dtype=torch.float64), int(self.committed_pos)

    def live_retained_bytes(self) -> int:
        total = (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_score)
            + _obj_bytes(self.local_exp)
            + _obj_bytes(self.atom_k_q4)
            + _obj_bytes(self.atom_k_scale)
            + _obj_bytes(self.atom_v_q4)
            + _obj_bytes(self.atom_v_scale)
            + _obj_bytes(self.atom_k_bf16)
            + _obj_bytes(self.atom_v_bf16)
            + _obj_bytes(self.atom_score)
            + _obj_bytes(self.atom_exp)
            + _obj_bytes(self.atom_pos_tag)
        )
        if self.bulk_state is not None:
            total += self.bulk_state.live_bytes()
        return total

    def _maybe_record_peak_live(self, force: bool = False) -> None:
        sig = (
            self.active_sink_len,
            self.active_local_len,
            self.active_atom_len,
            self.bulk_state is not None,
        )
        if force or sig != self._last_shape_sig:
            self._last_shape_sig = sig
            cur = self.live_retained_bytes()
            if cur > self.peak_live_bytes:
                self.peak_live_bytes = cur
            self.last_active_read_bytes = cur

    def _ensure_bulk_state(self, device: torch.device, q_energy_hint: Optional[torch.Tensor] = None) -> Optional[C2FoldedWardState]:
        if self.m_proto <= 0:
            return None
        if self.bulk_state is None:
            self.bulk_state = C2FoldedWardState.create(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                device=device,
                m_proto=self.m_proto,
            )
            if q_energy_hint is not None:
                self.bulk_state.q_energy.copy_(q_energy_hint.to(device=device, dtype=torch.float32).clamp(min=1e-8))
        return self.bulk_state

    def _current_n_coh(self) -> int:
        span = max(64, int(self.fold_watermark) - int(self.n_sink))
        return compute_dynamic_n_coh(self.head_dim // 2, span, inv_freq=self._last_inv_freq)

    def _update_ward_kappa_oos(
        self,
        bulk: C2FoldedWardState,
        K_in: torch.Tensor,          # [H_kv, M, d_h] FP32
        V_in: torch.Tensor,          # [H_kv, M, d_h] FP32
        n_coh: int,
        q_cal_tilde: torch.Tensor,   # [H_kv, G, Q_cal, d_h] FP32 (scaled by 1/sqrt(d_h))
    ) -> None:
        """
        Zero-leakage out-of-sample pre-fold Gauss-Newton calibration of per-head `bulk.kappa_h` in [0.0, 1.5].
        Runs strictly BEFORE `c2_ward_fold_tokens` merges `K_in` into `bulk`, avoiding in-sample centroid
        overfitting, and freezes permanently at `on_doc_end()`. Zero CPU->GPU syncs!
        """
        if self._doc_ended or bulk.filled <= 0 or not bulk.has_mass():
            return
        M = int(K_in.shape[1])
        Q_cal = int(q_cal_tilde.shape[2])
        if M <= 0 or Q_cal <= 0:
            return
        if bulk._cache_dirty:
            bulk.refresh_cumulant_cache(self.cfg)

        H_kv, G, _, d_h = q_cal_tilde.shape
        f = bulk.filled
        pk = bulk.proto_k[:, :f, :].to(torch.float32)
        pv = bulk.proto_v[:, :f, :].to(torch.float32)
        vs2 = bulk.head_scalars[:, 1].clamp(min=1e-6)
        U_in = c2_build_joint_features(K_in, V_in, bulk.q_energy, vs2, n_coh, alpha_v=0.75, lambda_r=0.25)
        U_c = c2_build_joint_features(pk, pv, bulk.q_energy, vs2, n_coh, alpha_v=0.75, lambda_r=0.25)
        dist = (
            (U_in * U_in).sum(dim=-1, keepdim=True)
            + (U_c * U_c).sum(dim=-1).unsqueeze(1)
            - 2.0 * torch.bmm(U_in, U_c.transpose(1, 2))
        ).clamp(min=0.0)
        asgn = dist.argmin(dim=-1)  # [H_kv, M]

        r_band = bulk.cached_r_band[:, :f, :].to(torch.float32)
        pk_m = torch.gather(pk, 1, asgn.unsqueeze(-1).expand(H_kv, M, d_h))
        rb_m = torch.gather(r_band, 1, asgn.unsqueeze(-1).expand(H_kv, M, 4))

        q_flat = q_cal_tilde.reshape(H_kv, G * Q_cal, d_h)
        L_true = torch.logsumexp(torch.bmm(q_flat, K_in.transpose(1, 2)).view(H_kv, G, Q_cal, M), dim=-1)
        base_logits = torch.bmm(q_flat, pk_m.transpose(1, 2)).view(H_kv, G, Q_cal, M)
        psi_raw, hoeff = c2_bessel_psi_4band(q_cal_tilde, rb_m, bulk.plane_shape, r_is_r2=False)
        tau_cap_f = float(self.cfg.tau_cap)

        k_cur = bulk.kappa_h.clone()
        for _ in range(3):
            psi_k = torch.minimum(psi_raw * k_cur[:, None, None, None], hoeff).clamp(min=0.0, max=tau_cap_f)
            pred_l = base_logits + psi_k
            L_pred = torch.logsumexp(pred_l, dim=-1)
            probs = torch.softmax(pred_l, dim=-1)
            active = (psi_raw * k_cur[:, None, None, None] < hoeff) & (psi_k < tau_cap_f)
            gk = (probs * torch.where(active, psi_raw, torch.zeros_like(psi_raw))).sum(dim=-1)
            err = L_true - L_pred
            dk = ((gk * err).sum(dim=(1, 2)) / ((gk * gk).sum(dim=(1, 2)) + 1e-2)).clamp(min=-0.4, max=0.4)
            k_cur = (k_cur + dk).clamp(min=0.0, max=1.5)

        self._cal_steps += 1
        w_ema = max(0.35, 1.0 / float(self._cal_steps))
        bulk.kappa_h.copy_(((1.0 - w_ema) * bulk.kappa_h + w_ema * k_cur).clamp(min=0.0, max=1.5))

    def _evict_local_single_shot(
        self,
        target_local: int,
        q_energy_hint: Optional[torch.Tensor] = None,
        q_cal_tilde: Optional[torch.Tensor] = None,
    ) -> None:
        """Single-shot chunk eviction: Value-Weighted 3-tok-Cohesive H2O, score-first topk before RHT pack, alpha=1.0."""
        if self.local_k is None or self.local_v is None or self.local_score is None or self.local_exp is None:
            return
        loc_len = int(self.local_k.shape[2])
        if loc_len <= target_local:
            return

        n_move = loc_len - target_local
        device = self.local_k.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2

        next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
        next_end = next_start + n_move

        mk_bf = self.local_k[:, :, :n_move, :]
        mv_bf = self.local_v[:, :, :n_move, :]
        mk_f32 = mk_bf[0].to(torch.float32)
        mv_f32 = mv_bf[0].to(torch.float32)
        ms = self.local_score[:, :n_move]
        me = self.local_exp[:, :n_move]
        mpos_abs = torch.arange(next_start, next_end, device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, n_move)
        mpos_tag = self._pos_to_tag16(mpos_abs).contiguous()

        rem_loc = loc_len - n_move
        if rem_loc > 0:
            self.local_k = _compact(self.local_k[:, :, n_move:, :])
            self.local_v = _compact(self.local_v[:, :, n_move:, :])
            self.local_score = _compact(self.local_score[:, n_move:])
            self.local_exp = _compact(self.local_exp[:, n_move:])
        else:
            self.local_k = self.local_v = self.local_score = self.local_exp = None

        # Value-Weighted 3-Token-Cohesive H2O salience (zero lm_head hook!)
        v_norm = torch.linalg.vector_norm(mv_f32, dim=-1)  # [H_kv, n_move]
        rms_v = torch.sqrt((v_norm * v_norm).mean(dim=-1, keepdim=True).clamp(min=1e-12))
        me_f = me.to(torch.float32).clamp(min=1.0)
        raw_r = (ms / me_f) * (v_norm / rms_v)
        if n_move >= 3:
            r_coh = 0.75 * raw_r + 0.25 * F.max_pool1d(raw_r.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        else:
            r_coh = raw_r
        ms_eff = (r_coh * me_f).contiguous()

        drop_k: Optional[torch.Tensor] = None
        drop_v: Optional[torch.Tensor] = None
        drop_p: Optional[torch.Tensor] = None

        if self.atom_cap > 0:
            old_len = self.active_atom_len
            tot_cand = old_len + n_move
            keep_k = min(self.atom_cap, tot_cand)

            if keep_k == tot_cand:
                # Everything fits in Tier 1 without folding
                if self.use_q4:
                    nk_q4, nk_sc = quantize_rht4(mk_f32, layer_id=self.layer_idx, stream=0)
                    nv_q4, nv_sc = quantize_rht4(mv_f32, layer_id=self.layer_idx, stream=1)
                    if old_len == 0:
                        self.atom_k_q4, self.atom_k_scale = nk_q4, nk_sc
                        self.atom_v_q4, self.atom_v_scale = nv_q4, nv_sc
                        self.atom_score, self.atom_exp, self.atom_pos_tag = ms_eff, _compact(me), mpos_tag
                    else:
                        assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                        assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                        assert self.atom_score is not None and self.atom_exp is not None and self.atom_pos_tag is not None
                        self.atom_k_q4 = torch.cat([self.atom_k_q4, nk_q4], dim=1).contiguous()
                        self.atom_k_scale = torch.cat([self.atom_k_scale, nk_sc], dim=1).contiguous()
                        self.atom_v_q4 = torch.cat([self.atom_v_q4, nv_q4], dim=1).contiguous()
                        self.atom_v_scale = torch.cat([self.atom_v_scale, nv_sc], dim=1).contiguous()
                        self.atom_score = torch.cat([self.atom_score, ms_eff], dim=1).contiguous()
                        self.atom_exp = torch.cat([self.atom_exp, me], dim=1).contiguous()
                        self.atom_pos_tag = torch.cat([self.atom_pos_tag, mpos_tag], dim=1).contiguous()
                else:
                    if old_len == 0:
                        self.atom_k_bf16, self.atom_v_bf16 = _compact(mk_bf), _compact(mv_bf)
                        self.atom_score, self.atom_exp, self.atom_pos_tag = ms_eff, _compact(me), mpos_tag
                    else:
                        assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                        assert self.atom_score is not None and self.atom_exp is not None and self.atom_pos_tag is not None
                        self.atom_k_bf16 = torch.cat([self.atom_k_bf16, mk_bf], dim=2).contiguous()
                        self.atom_v_bf16 = torch.cat([self.atom_v_bf16, mv_bf], dim=2).contiguous()
                        self.atom_score = torch.cat([self.atom_score, ms_eff], dim=1).contiguous()
                        self.atom_exp = torch.cat([self.atom_exp, me], dim=1).contiguous()
                        self.atom_pos_tag = torch.cat([self.atom_pos_tag, mpos_tag], dim=1).contiguous()
            else:
                # Score-first topk BEFORE RHT quantization!
                n_drop = tot_cand - keep_k
                if old_len > 0:
                    assert self.atom_score is not None and self.atom_exp is not None and self.atom_pos_tag is not None
                    is_pinned = self.atom_exp < 0
                    exp_abs = torch.where(is_pinned, (-1 - self.atom_exp), self.atom_exp).to(torch.float32).clamp(min=1.0)
                    old_rates = (self.atom_score / exp_abs).masked_fill(is_pinned, float("inf"))
                    all_rates = torch.cat([old_rates, r_coh], dim=1)
                    cand_s = torch.cat([self.atom_score, ms_eff], dim=1)
                    cand_e = torch.cat([self.atom_exp, me], dim=1)
                    cand_p = torch.cat([self.atom_pos_tag, mpos_tag], dim=1)
                    old_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos)
                    cand_abs = torch.cat([old_abs, mpos_abs], dim=1)
                else:
                    all_rates = r_coh
                    cand_s, cand_e, cand_p, cand_abs = ms_eff, me, mpos_tag, mpos_abs

                # Single topk for dropped indices (smallest n_drop) & kept indices (complement via mask!)
                drop_i = torch.topk(all_rates, k=n_drop, dim=-1, largest=False, sorted=False).indices  # [H_kv, n_drop]
                keep_mask = torch.ones((H_kv, tot_cand), device=device, dtype=torch.bool)
                keep_mask.scatter_(1, drop_i, False)
                top_i = torch.topk(keep_mask.to(torch.int8), k=keep_k, dim=-1, largest=True, sorted=False).indices
                drop_p = torch.gather(cand_abs, 1, drop_i)

                if self.use_q4:
                    if old_len == 0:
                        gd = drop_i.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                        drop_k = torch.gather(mk_f32, 1, gd)
                        drop_v = torch.gather(mv_f32, 1, gd)
                        gk = top_i.unsqueeze(-1).expand(H_kv, keep_k, d_h)
                        self.atom_k_q4, self.atom_k_scale = quantize_rht4(torch.gather(mk_f32, 1, gk), layer_id=self.layer_idx, stream=0)
                        self.atom_v_q4, self.atom_v_scale = quantize_rht4(torch.gather(mv_f32, 1, gk), layer_id=self.layer_idx, stream=1)
                    else:
                        assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                        assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                        # Unpack ONLY displaced old Q4 subset; pass rejected new tokens directly from FP32!
                        from_new_d = drop_i >= old_len
                        old_idx_d = drop_i.clamp(max=old_len - 1)
                        new_idx_d = (drop_i - old_len).clamp(min=0)
                        g_old_q = old_idx_d.unsqueeze(-1).expand(H_kv, n_drop, half)
                        old_k_sel = dequantize_rht4_unrotated(
                            torch.gather(self.atom_k_q4, 1, g_old_q),
                            torch.gather(self.atom_k_scale, 1, old_idx_d),
                            layer_id=self.layer_idx,
                            stream=0,
                        )
                        old_v_sel = dequantize_rht4_unrotated(
                            torch.gather(self.atom_v_q4, 1, g_old_q),
                            torch.gather(self.atom_v_scale, 1, old_idx_d),
                            layer_id=self.layer_idx,
                            stream=1,
                        )
                        g_new_d = new_idx_d.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                        drop_k = torch.where(from_new_d.unsqueeze(-1), torch.gather(mk_f32, 1, g_new_d), old_k_sel)
                        drop_v = torch.where(from_new_d.unsqueeze(-1), torch.gather(mv_f32, 1, g_new_d), old_v_sel)

                        # Quantize ONLY newly admitted subset (or batch-quantize new_keep_k <= n_move)
                        # Build kept Q4 slots cleanly without re-quantizing old survivors
                        nk_q4, nk_sc = quantize_rht4(mk_f32, layer_id=self.layer_idx, stream=0)
                        nv_q4, nv_sc = quantize_rht4(mv_f32, layer_id=self.layer_idx, stream=1)
                        cand_kq = torch.cat([self.atom_k_q4, nk_q4], dim=1)
                        cand_ks = torch.cat([self.atom_k_scale, nk_sc], dim=1)
                        cand_vq = torch.cat([self.atom_v_q4, nv_q4], dim=1)
                        cand_vs = torch.cat([self.atom_v_scale, nv_sc], dim=1)
                        gq = top_i.unsqueeze(-1).expand(H_kv, keep_k, half)
                        self.atom_k_q4 = torch.gather(cand_kq, 1, gq).contiguous()
                        self.atom_k_scale = torch.gather(cand_ks, 1, top_i).contiguous()
                        self.atom_v_q4 = torch.gather(cand_vq, 1, gq).contiguous()
                        self.atom_v_scale = torch.gather(cand_vs, 1, top_i).contiguous()
                else:
                    if old_len == 0:
                        cand_k = mk_bf
                        cand_v = mv_bf
                    else:
                        assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                        cand_k = torch.cat([self.atom_k_bf16, mk_bf], dim=2)
                        cand_v = torch.cat([self.atom_v_bf16, mv_bf], dim=2)
                    gd = drop_i.unsqueeze(-1).expand(H_kv, n_drop, d_h)
                    drop_k = torch.gather(cand_k[0], 1, gd).to(torch.float32)
                    drop_v = torch.gather(cand_v[0], 1, gd).to(torch.float32)
                    gb = top_i.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, keep_k, d_h)
                    self.atom_k_bf16 = torch.gather(cand_k, 2, gb).contiguous()
                    self.atom_v_bf16 = torch.gather(cand_v, 2, gb).contiguous()

                self.atom_score = torch.gather(cand_s, 1, top_i).contiguous()
                self.atom_exp = torch.gather(cand_e, 1, top_i).contiguous()
                self.atom_pos_tag = torch.gather(cand_p, 1, top_i).contiguous()
                self.compactions += 1
        else:
            drop_k, drop_v, drop_p = mk_f32, mv_f32, mpos_abs

        self.fold_watermark = next_end
        if drop_k is not None and drop_v is not None and self.m_proto > 0:
            bulk = self._ensure_bulk_state(device, q_energy_hint=q_energy_hint)
            assert bulk is not None
            n_coh = self._current_n_coh()
            if q_cal_tilde is not None and not self._doc_ended and bulk.filled > 0 and bulk.has_mass():
                self._update_ward_kappa_oos(bulk, drop_k, drop_v, n_coh, q_cal_tilde)
            w_ones = torch.ones((H_kv, drop_k.shape[1]), device=device, dtype=torch.float32)
            assign_rec: Optional[list[torch.Tensor]] = [] if self._diag_fold_hook is not None else None
            lineage_rec: Optional[list] = [] if self._diag_fold_hook is not None else None
            c2_ward_fold_tokens(
                bulk,
                drop_k,
                drop_v,
                w_ones,
                n_coh,
                self.cfg,
                alpha_v=0.75,
                lambda_r=0.25,
                refresh_cache=True,
                assign_out=assign_rec,
                lineage_out=lineage_rec,
            )
            if self._diag_fold_hook is not None and assign_rec and drop_p is not None:
                self._diag_fold_hook(drop_p, assign_rec[0], lineage_rec or [])
        self.pages_folded += 1

    def check_replay_needed(self, cand_positions: list[int]) -> tuple[list[int], bool]:
        """Filter replay positions to [n_sink, local_start), enforce replay_max_tokens, check atoms-win."""
        local_start = self.committed_pos - self.active_local_len
        cap_r = min(self.replay_max_tokens, self.atom_cap) if self.replay_max_tokens > 0 else 0
        cand: list[int] = []
        seen_c: set[int] = set()
        for p_raw in cand_positions:
            pi = int(p_raw)
            if self.n_sink <= pi < local_start and pi not in seen_c:
                seen_c.add(pi)
                cand.append(pi)
                if len(cand) >= cap_r:
                    break
        if not cand:
            return [], False
        if self.atom_pos_tag is None or self.active_atom_len == 0:
            return cand, True
        atom_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos).detach().cpu().tolist()
        for h in range(self.num_kv_heads):
            h_set = set(int(x) for x in atom_abs[h])
            if any(p not in h_set for p in cand):
                return cand, True
        # All requested positions are ALREADY exact Tier-1 atoms in EVERY head -> atoms-win!
        # Pin them in place without running any replay forward!
        cand_t = self._pos_to_tag16(torch.tensor(cand, device=self.atom_pos_tag.device, dtype=torch.int64))
        is_hit = torch.isin(self.atom_pos_tag, cand_t)
        assert self.atom_exp is not None
        self.atom_exp = torch.where(is_hit & (self.atom_exp >= 0), (-1 - self.atom_exp).to(torch.int16), self.atom_exp)
        self._n_pinned_replay = len(cand)
        self._last_atoms_kept = len(cand)
        return cand, False

    def apply_replay_kv(
        self,
        k_rec: torch.Tensor,         # [1, H_kv, R, d_h]
        v_rec: torch.Tensor,         # [1, H_kv, R, d_h]
        rec_pos_ids: torch.Tensor,   # [R] int64
        *,
        priority_map: Optional[dict[int, int]] = None,
    ) -> None:
        """
        1:1 RHT-Q4 (L1..L-1) / BF16 (L0) replay swap with:
          - Atoms-Win deduplication: existing exact Tier-1 atoms keep their full-context KV!
          - Exact integer mass conservation: displaced atoms fold (+k_h) and replayed folded tokens
            subtract exact 1.0 each (-k_h) from nearest proto_n >= 1.0 prototypes!
        """
        R = int(k_rec.shape[2])
        if R <= 0 or self.atom_cap <= 0:
            return
        device = k_rec.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        pos_list = [int(p) for p in rec_pos_ids.detach().to("cpu").tolist()]
        if len(pos_list) != R:
            return
        if priority_map is not None:
            default_base = len(priority_map)
            req_order = sorted(range(R), key=lambda i: (priority_map.get(pos_list[i], default_base + i), i))
        else:
            req_order = list(range(R))

        k_rec_f32 = k_rec[0].to(torch.float32)  # [H_kv, R, d_h]
        v_rec_f32 = v_rec[0].to(torch.float32)

        if self.use_q4:
            rep_kq, rep_ks = quantize_rht4(k_rec_f32, layer_id=self.layer_idx, stream=0)
            rep_vq, rep_vs = quantize_rht4(v_rec_f32, layer_id=self.layer_idx, stream=1)
        else:
            rep_kq = rep_ks = rep_vq = rep_vs = None

        cur_a = self.active_atom_len
        if cur_a == 0:
            # Edge case: atom_cap > 0, no atoms yet
            take = min(R, self.atom_cap)
            if self.use_q4:
                assert rep_kq is not None and rep_ks is not None and rep_vq is not None and rep_vs is not None
                self.atom_k_q4 = _compact(rep_kq[:, :take, :])
                self.atom_k_scale = _compact(rep_ks[:, :take])
                self.atom_v_q4 = _compact(rep_vq[:, :take, :])
                self.atom_v_scale = _compact(rep_vs[:, :take])
            else:
                self.atom_k_bf16 = _compact(k_rec[:, :, :take, :].to(self.kv_dtype))
                self.atom_v_bf16 = _compact(v_rec[:, :, :take, :].to(self.kv_dtype))
            self.atom_score = torch.zeros((H_kv, take), device=device, dtype=torch.float32)
            self.atom_exp = torch.full((H_kv, take), -1, device=device, dtype=torch.int16)
            self.atom_pos_tag = self._pos_to_tag16(rec_pos_ids[:take]).unsqueeze(0).expand(H_kv, take).contiguous()
            self._n_pinned_replay = take
            self._maybe_record_peak_live(force=True)
            return

        assert self.atom_pos_tag is not None and self.atom_score is not None and self.atom_exp is not None
        atom_abs = self._tag16_to_abs_pos(self.atom_pos_tag, self.committed_pos).detach().cpu().tolist()
        n_coh = self._current_n_coh()

        total_kept = 0
        # Collect displaced atoms per head to fold into Tier-2 Ward, then subtract exact 1.0 per replayed folded token
        for h in range(H_kv):
            pos_to_slot: dict[int, int] = {int(p): idx for idx, p in enumerate(atom_abs[h])}
            missing_r_idx: list[int] = []
            for r_i in req_order:
                p = pos_list[r_i]
                sl = pos_to_slot.get(p)
                if sl is not None:
                    # Atoms-Win: preserve original full-context KV and pin slot!
                    ev = int(self.atom_exp[h, sl].item())
                    if ev >= 0:
                        self.atom_exp[h, sl] = -1 - ev
                    total_kept += 1
                else:
                    missing_r_idx.append(r_i)

            k_h = len(missing_r_idx)
            if k_h == 0:
                continue

            # Pick k_h lowest-priority unpinned Tier-1 slots in head h to swap out (strictly from explicit unpinned set)
            is_pin = self.atom_exp[h] < 0
            unpinned_idx = torch.nonzero(~is_pin, as_tuple=False).squeeze(-1)
            avail = int(unpinned_idx.numel())
            k_swap = min(k_h, avail)
            if k_swap <= 0:
                continue
            exp_elig = self.atom_exp[h, unpinned_idx].to(torch.float64).clamp(min=1.0)
            rates_elig = self.atom_score[h, unpinned_idx].to(torch.float64) / exp_elig
            if not bool(torch.isfinite(rates_elig).all().item()):
                continue
            missing_r_idx = missing_r_idx[:k_swap]
            victim_slots = unpinned_idx[torch.argsort(rates_elig, dim=-1, descending=False, stable=True)[:k_swap]]  # [k_swap]

            # 1. Extract displaced atoms in FP32 BEFORE overwriting them
            if self.use_q4:
                assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                disp_k = dequantize_rht4_unrotated(
                    self.atom_k_q4[h : h + 1, victim_slots, :],
                    self.atom_k_scale[h : h + 1, victim_slots],
                    layer_id=self.layer_idx,
                    stream=0,
                )  # [1, k_swap, d_h]
                disp_v = dequantize_rht4_unrotated(
                    self.atom_v_q4[h : h + 1, victim_slots, :],
                    self.atom_v_scale[h : h + 1, victim_slots],
                    layer_id=self.layer_idx,
                    stream=1,
                )
            else:
                assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                disp_k = self.atom_k_bf16[0, h : h + 1, victim_slots, :].to(torch.float32)
                disp_v = self.atom_v_bf16[0, h : h + 1, victim_slots, :].to(torch.float32)

            # 2. Fold displaced atoms into head h's prototypes (+k_swap exact mass!)
            if self.bulk_state is not None and self.bulk_state.filled > 0:
                f = self.bulk_state.filled
                pk_h = self.bulk_state.proto_k[h : h + 1, :f, :].to(torch.float32)
                pv_h = self.bulk_state.proto_v[h : h + 1, :f, :].to(torch.float32)
                qe_h = self.bulk_state.q_energy[h : h + 1, :]
                vs2_h = self.bulk_state.head_scalars[h : h + 1, 1].clamp(min=1e-6)
                U_d = c2_build_joint_features(disp_k, disp_v, qe_h, vs2_h, n_coh, alpha_v=0.75, lambda_r=0.25)
                U_c = c2_build_joint_features(pk_h, pv_h, qe_h, vs2_h, n_coh, alpha_v=0.75, lambda_r=0.25)
                d_mat = ((U_d * U_d).sum(-1, keepdim=True) + (U_c * U_c).sum(-1).unsqueeze(1) - 2.0 * torch.bmm(U_d, U_c.transpose(1, 2))).clamp(min=0.0)
                asgn = d_mat.argmin(dim=-1)[0]  # [k_swap]
                kb2_d = _v2_band_k2(disp_k, 4)[0]  # [k_swap, 4]
                w_add = torch.zeros((f,), device=device, dtype=torch.float32)
                w_add.scatter_add_(0, asgn, torch.ones((k_swap,), device=device, dtype=torch.float32))
                k_add = torch.zeros((f, d_h), device=device, dtype=torch.float32)
                k_add.scatter_add_(0, asgn.unsqueeze(-1).expand(k_swap, d_h), disp_k[0])
                v_add = torch.zeros((f, d_h), device=device, dtype=torch.float32)
                v_add.scatter_add_(0, asgn.unsqueeze(-1).expand(k_swap, d_h), disp_v[0])
                b_add = torch.zeros((f, 4), device=device, dtype=torch.float32)
                b_add.scatter_add_(0, asgn.unsqueeze(-1).expand(k_swap, 4), kb2_d)

                old_n = self.bulk_state.proto_n[h, :f]
                new_n = old_n + w_add
                inv_n = torch.where(new_n > 0.0, 1.0 / new_n.clamp(min=1e-30), torch.zeros_like(new_n))
                self.bulk_state.proto_k[h, :f, :] = ((old_n.unsqueeze(-1) * pk_h[0] + k_add) * inv_n.unsqueeze(-1)).to(torch.float16)
                self.bulk_state.proto_v[h, :f, :] = ((old_n.unsqueeze(-1) * pv_h[0] + v_add) * inv_n.unsqueeze(-1)).to(torch.float16)
                self.bulk_state.proto_k2_band[h, :f, :] = (old_n.unsqueeze(-1) * self.bulk_state.proto_k2_band[h, :f, :] + b_add) * inv_n.unsqueeze(-1)
                self.bulk_state.proto_n[h, :f] = new_n

                # 3. Subtract exact 1.0 for each replayed folded token from nearest proto with proto_n >= 1.0!
                r_idx_t = torch.tensor(missing_r_idx, device=device, dtype=torch.long)
                rk_h = k_rec_f32[h : h + 1, r_idx_t, :]
                rv_h = v_rec_f32[h : h + 1, r_idx_t, :]
                pk_h2 = self.bulk_state.proto_k[h : h + 1, :f, :].to(torch.float32)
                pv_h2 = self.bulk_state.proto_v[h : h + 1, :f, :].to(torch.float32)
                U_r = c2_build_joint_features(rk_h, rv_h, qe_h, vs2_h, n_coh, alpha_v=0.75, lambda_r=0.25)
                U_c2 = c2_build_joint_features(pk_h2, pv_h2, qe_h, vs2_h, n_coh, alpha_v=0.75, lambda_r=0.25)
                d_rc = ((U_r * U_r).sum(-1, keepdim=True) + (U_c2 * U_c2).sum(-1).unsqueeze(1) - 2.0 * torch.bmm(U_r, U_c2.transpose(1, 2))).clamp(min=0.0)[0]  # [k_swap, f]

                pn_cur = self.bulk_state.proto_n[h, :f]
                for ri in range(k_swap):
                    eligible = pn_cur >= 1.0 - 1e-5
                    if not bool(eligible.any()):
                        break
                    best_c = int(d_rc[ri].masked_fill(~eligible, float("inf")).argmin().item())
                    pn_cur[best_c] = (pn_cur[best_c] - 1.0).clamp(min=0.0)
                self.bulk_state.head_scalars[h, 0] = pn_cur.sum()

            # 4. Write the k_swap replayed tokens into victim_slots as pinned atoms
            r_idx_t = torch.tensor(missing_r_idx, device=device, dtype=torch.long)
            if self.use_q4:
                assert self.atom_k_q4 is not None and self.atom_k_scale is not None
                assert self.atom_v_q4 is not None and self.atom_v_scale is not None
                assert rep_kq is not None and rep_ks is not None and rep_vq is not None and rep_vs is not None
                self.atom_k_q4[h, victim_slots, :] = rep_kq[h, r_idx_t, :]
                self.atom_k_scale[h, victim_slots] = rep_ks[h, r_idx_t]
                self.atom_v_q4[h, victim_slots, :] = rep_vq[h, r_idx_t, :]
                self.atom_v_scale[h, victim_slots] = rep_vs[h, r_idx_t]
            else:
                assert self.atom_k_bf16 is not None and self.atom_v_bf16 is not None
                self.atom_k_bf16[0, h, victim_slots, :] = k_rec[0, h, r_idx_t, :].to(self.kv_dtype)
                self.atom_v_bf16[0, h, victim_slots, :] = v_rec[0, h, r_idx_t, :].to(self.kv_dtype)
            self.atom_score[h, victim_slots] = 0.0
            self.atom_exp[h, victim_slots] = -1  # pinned!
            self.atom_pos_tag[h, victim_slots] = self._pos_to_tag16(rec_pos_ids[r_idx_t])

        if self.bulk_state is not None:
            self.bulk_state._has_mass_flag = bool((self.bulk_state.proto_n > 0.0).any().item())
            self.bulk_state.refresh_cumulant_cache(self.cfg)
        self._n_pinned_replay = R
        self._last_atoms_kept = total_kept // max(1, H_kv)
        self._maybe_record_peak_live(force=True)

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        pos_ids: Optional[torch.Tensor] = None,
        valid_rec_mask: Optional[torch.Tensor] = None,
        priority_map: Optional[dict[int, int]] = None,
    ) -> torch.Tensor:
        """Supports both single-span [1, H, L, d] and batched multi-span [B, H, L, d] causal replay forward!"""
        _ = priority_map
        B_sp, _, q_len, d_h = q_rope.shape
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            sk = self.sink_k.expand(B_sp, -1, -1, -1) if B_sp > 1 else self.sink_k
            sv = self.sink_v.expand(B_sp, -1, -1, -1) if B_sp > 1 else self.sink_v
            k_ctx = torch.cat([sk, k_rope], dim=2)
            v_ctx = torch.cat([sv, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        if valid_rec_mask is not None and pos_ids is not None:
            # Batched [B_sp, L] extraction into flat [1, H_kv, R_tot, d_h]
            k_flat = k_rope.detach().permute(0, 2, 1, 3)[valid_rec_mask]  # [R_tot, H_kv, d_h]
            v_flat = v.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            p_flat = pos_ids[valid_rec_mask]
            k_rec = k_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            v_rec = v_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            self.apply_replay_kv(k_rec, v_rec, p_flat)
        else:
            k_rec = _compact(k_rope[:1, :, warm_len:, :].detach())
            v_rec = _compact(v[:1, :, warm_len:, :].detach())
            if pos_ids is not None:
                p_1d = pos_ids[0, warm_len:] if pos_ids.ndim == 2 else pos_ids[warm_len:]
                self.apply_replay_kv(k_rec, v_rec, p_1d)
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = int(q_rope.shape[2])
        device = q_rope.device
        H_kv, H_q, d_h = self.num_kv_heads, self.num_q_heads, self.head_dim
        G = H_q // H_kv
        orig_dtype = q_rope.dtype
        if inv_freq is not None:
            self._last_inv_freq = inv_freq

        sink_cur = self.active_sink_len
        loc_cur = self.active_local_len
        atom_cur = self.active_atom_len

        take_sink = min(q_len, max(0, self.n_sink - sink_cur))
        if take_sink > 0:
            sk, sv = _compact(k_rope[:, :, :take_sink, :]), _compact(v[:, :, :take_sink, :])
            if self.sink_k is None:
                self.sink_k, self.sink_v = sk, sv
            else:
                assert self.sink_v is not None
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)
        if take_sink < q_len:
            loc_add = q_len - take_sink
            lk, lv = _compact(k_rope[:, :, take_sink:, :]), _compact(v[:, :, take_sink:, :])
            zs = torch.zeros((H_kv, loc_add), device=device, dtype=torch.float32)
            ze = torch.zeros((H_kv, loc_add), device=device, dtype=torch.int16)
            if self.local_k is None:
                self.local_k, self.local_v, self.local_score, self.local_exp = lk, lv, zs, ze
            else:
                assert self.local_v is not None and self.local_score is not None and self.local_exp is not None
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)
                self.local_score = torch.cat([self.local_score, zs], dim=1)
                self.local_exp = torch.cat([self.local_exp, ze], dim=1)

        sink_now = self.active_sink_len
        loc_now = self.active_local_len
        self.committed_pos += q_len
        tot_exact = sink_now + atom_cur + loc_now
        if tot_exact > self.peak_kv_tokens:
            self.peak_kv_tokens = tot_exact

        bf_k_parts: list[torch.Tensor] = []
        bf_v_parts: list[torch.Tensor] = []
        off_bf = 0
        if self.sink_k is not None and sink_now > 0:
            assert self.sink_v is not None
            bf_k_parts.append(self.sink_k)
            bf_v_parts.append(self.sink_v)
            off_bf += sink_now
        bf_atom_off = off_bf
        if not self.use_q4 and atom_cur > 0 and self.atom_k_bf16 is not None and self.atom_v_bf16 is not None:
            bf_k_parts.append(self.atom_k_bf16)
            bf_v_parts.append(self.atom_v_bf16)
            off_bf += atom_cur
        loc_off = off_bf
        if self.local_k is not None and loc_now > 0:
            assert self.local_v is not None
            bf_k_parts.append(self.local_k)
            bf_v_parts.append(self.local_v)
            off_bf += loc_now

        k_bf = (bf_k_parts[0] if len(bf_k_parts) == 1 else torch.cat(bf_k_parts, dim=2))[0].to(torch.float32)
        v_bf = (bf_v_parts[0] if len(bf_v_parts) == 1 else torch.cat(bf_v_parts, dim=2))[0].to(torch.float32)
        C_bf = int(k_bf.shape[1])
        past_bf = C_bf - q_len
        k_bf_t = k_bf.transpose(1, 2)

        q_g = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32)
        q2_mean: Optional[torch.Tensor] = None
        if not is_decode:
            q2_mean = (q_g * q_g).mean(dim=(1, 2)).clamp(min=1e-8)
            if self.bulk_state is not None:
                self.bulk_state.q_energy.mul_(0.90).add_(0.10 * q2_mean)

        has_q4 = self.use_q4 and atom_cur > 0 and self.atom_k_q4 is not None and self.atom_v_q4 is not None
        if has_q4:
            assert self.atom_k_q4 is not None and self.atom_k_scale is not None
            assert self.atom_v_q4 is not None and self.atom_v_scale is not None
            k_q4_rht = unpack_lloyd4(self.atom_k_q4, self.atom_k_scale, dtype=torch.float32)
            v_q4_rht = unpack_lloyd4(self.atom_v_q4, self.atom_v_scale, dtype=torch.float32)
            k_q4_t = k_q4_rht.transpose(1, 2)
            # Hoist rht_forward(q) ONCE per layer outside any tile loop!
            q_rht_all = rht_forward(q_g, layer_id=self.layer_idx, stream=0)
        else:
            k_q4_t = v_q4_rht = q_rht_all = None

        proto_k = proto_v = proto_bias = None
        proto_active = False
        if self.bulk_state is not None and self.cfg.gamma_fold > 0.0 and self.bulk_state.has_mass():
            proto_k, proto_v, proto_bias, proto_active = c2_ward_bessel_readout(
                self.bulk_state,
                q_g * float(scaling),
                self.cfg,
                kappa_bessel=self.bulk_state.kappa_h,
                q_subtile=64,
            )
        proto_kt = proto_k.transpose(1, 2) if (proto_active and proto_k is not None) else None

        mass_bf = torch.zeros((H_kv, C_bf), device=device, dtype=torch.float32)
        mass_q4 = torch.zeros((H_kv, atom_cur), device=device, dtype=torch.float32) if has_q4 else None
        out_chunks = []
        fold_share_acc_t: Optional[torch.Tensor] = None
        q_tile = 512
        inv_g = 1.0 / float(G)
        k_idx_all = torch.arange(C_bf, device=device) if q_len > 1 else None

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)

            logits_bf = torch.bmm(q_blk, k_bf_t).view(H_kv, G, qt, C_bf)
            logits_bf.mul_(float(scaling))
            if q_len > 1 and k_idx_all is not None:
                q_idx = torch.arange(q0, q1, device=device) + past_bf
                logits_bf.masked_fill_((k_idx_all[None, :] > q_idx[:, None])[None, None, :, :], float("-inf"))
            mx_bf = logits_bf.max(dim=-1).values
            logits_bf.sub_(mx_bf.unsqueeze(-1)).exp_()
            exp_bf = logits_bf
            den_bf = exp_bf.sum(dim=-1)
            acc_bf = torch.bmm(exp_bf.reshape(H_kv, G * qt, C_bf), v_bf).view(H_kv, G, qt, d_h)

            if has_q4 and k_q4_t is not None and v_q4_rht is not None and q_rht_all is not None:
                q_rht_blk = q_rht_all[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
                logits_q4 = torch.bmm(q_rht_blk, k_q4_t).view(H_kv, G, qt, atom_cur)
                logits_q4.mul_(float(scaling))
                mx_q4 = logits_q4.max(dim=-1).values
                logits_q4.sub_(mx_q4.unsqueeze(-1)).exp_()
                exp_q4 = logits_q4
                den_q4 = exp_q4.sum(dim=-1)
                acc_q4_rht = torch.bmm(exp_q4.reshape(H_kv, G * qt, atom_cur), v_q4_rht)
                acc_q4 = rht_inverse(acc_q4_rht, layer_id=self.layer_idx, stream=1).view(H_kv, G, qt, d_h)

                mx_ex = torch.maximum(mx_bf, mx_q4)
                w0 = torch.exp(mx_bf - mx_ex)
                w1 = torch.exp(mx_q4 - mx_ex)
                den_ex = w0 * den_bf + w1 * den_q4
                acc_ex = w0.unsqueeze(-1) * acc_bf + w1.unsqueeze(-1) * acc_q4
            else:
                mx_ex = mx_bf
                w0 = torch.ones_like(mx_bf)
                w1 = None
                exp_q4 = None
                den_ex = den_bf
                acc_ex = acc_bf

            if proto_active and proto_kt is not None and proto_v is not None and proto_bias is not None:
                M_eff = proto_v.shape[1]
                p_logits = torch.bmm(q_blk, proto_kt).view(H_kv, G, qt, M_eff)
                p_logits.mul_(float(scaling)).add_(proto_bias[:, :, q0:q1, :])

                mx_p = p_logits.max(dim=-1).values
                valid_p = torch.isfinite(mx_p)
                safe_mx_p = torch.where(valid_p, mx_p, torch.zeros_like(mx_p))
                p_logits.sub_(safe_mx_p.unsqueeze(-1)).clamp_(max=0.0).exp_()
                p_logits.masked_fill_(~valid_p.unsqueeze(-1), 0.0)
                exp_p = p_logits
                den_p = exp_p.sum(dim=-1)
                acc_p = torch.bmm(exp_p.reshape(H_kv, G * qt, M_eff), proto_v).view(H_kv, G, qt, d_h)

                m_star = torch.where(valid_p, torch.maximum(mx_ex, mx_p), mx_ex)
                w_ex = torch.exp(mx_ex - m_star)
                w_p = torch.where(valid_p, torch.exp((mx_p - m_star).clamp(max=0.0)), torch.zeros_like(mx_ex))
                denom = (w_ex * den_ex + w_p * den_p).clamp(min=1e-30)
                out_blk = (w_ex.unsqueeze(-1) * acc_ex + w_p.unsqueeze(-1) * acc_p) / denom.unsqueeze(-1)
                f_term = ((w_p * den_p) / denom).mean() * float(qt)
                fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)
            else:
                w_ex = torch.ones_like(mx_ex)
                denom = den_ex.clamp(min=1e-30)
                out_blk = acc_ex / denom.unsqueeze(-1)

            exp_bf.mul_((w_ex * w0 / denom).unsqueeze(-1))
            mass_bf.add_(exp_bf.sum(dim=(1, 2)), alpha=inv_g)
            if has_q4 and mass_q4 is not None and w1 is not None and exp_q4 is not None:
                exp_q4.mul_((w_ex * w1 / denom).unsqueeze(-1))
                mass_q4.add_(exp_q4.sum(dim=(1, 2)), alpha=inv_g)

            out_chunks.append(out_blk)

        if proto_active and fold_share_acc_t is not None:
            if self.fold_weight_sum_t is None:
                self.fold_weight_sum_t = fold_share_acc_t
            else:
                self.fold_weight_sum_t = self.fold_weight_sum_t + fold_share_acc_t
            self.fold_weight_steps += q_len

        # Update Tier-1 atom scores (Value-Weighted via free atom_v_scale!) & exposures (preserving pinned sign bit!)
        if has_q4 and mass_q4 is not None and self.atom_score is not None and self.atom_exp is not None and self.atom_v_scale is not None:
            v_sc = self.atom_v_scale.to(torch.float32)
            v_rms = torch.sqrt((v_sc * v_sc).mean(dim=-1, keepdim=True).clamp(min=1e-12))
            self.atom_score.add_(mass_q4 * (v_sc / v_rms))
            is_pin = self.atom_exp < 0
            e_abs = torch.where(is_pin, (-1 - self.atom_exp), self.atom_exp).to(torch.int32)
            e_next = (e_abs + q_len).clamp(max=32766).to(torch.int16)
            self.atom_exp.copy_(torch.where(is_pin, (-1 - e_next).to(torch.int16), e_next))
        elif not self.use_q4 and atom_cur > 0 and self.atom_score is not None and self.atom_exp is not None:
            self.atom_score.add_(mass_bf[:, bf_atom_off : bf_atom_off + atom_cur])
            is_pin = self.atom_exp < 0
            e_abs = torch.where(is_pin, (-1 - self.atom_exp), self.atom_exp).to(torch.int32)
            e_next = (e_abs + q_len).clamp(max=32766).to(torch.int16)
            self.atom_exp.copy_(torch.where(is_pin, (-1 - e_next).to(torch.int16), e_next))

        if loc_now > 0 and self.local_score is not None and self.local_exp is not None:
            self.local_score.add_(mass_bf[:, loc_off : loc_off + loc_now])
            if loc_cur > 0:
                self.local_exp[:, :loc_cur] = (
                    (self.local_exp[:, :loc_cur].to(torch.int32) + q_len).clamp(max=32766).to(torch.int16)
                )
            if loc_now > loc_cur:
                loc_new = loc_now - loc_cur
                exp_add = (
                    torch.arange(loc_new, 0, -1, device=device, dtype=torch.int32)
                    .clamp(max=32766)
                    .to(torch.int16)
                    .unsqueeze(0)
                )
                self.local_exp[:, loc_cur:] = (
                    (self.local_exp[:, loc_cur:].to(torch.int32) + exp_add.to(torch.int32))
                    .clamp(max=32766)
                    .to(torch.int16)
                )

        # Single-shot eviction with 64-token decode hysteresis (63/64 decode steps do ZERO maintenance!)
        if is_decode:
            self._decode_steps += 1
            if self.active_local_len > self.base_win:
                self._evict_local_single_shot(max(0, self.base_win - self.hysteresis), q_energy_hint=q2_mean)
                self._decode_evictions += 1
            self._maybe_record_peak_live(force=(self._decode_steps == 1))
        else:
            if self.active_local_len > self.base_win:
                q_cal: Optional[torch.Tensor] = None
                if not self._doc_ended:
                    cal_n = min(16, q_len)
                    q_cal = q_g[:, :, -cal_n:, :] * float(scaling)
                self._evict_local_single_shot(self.base_win, q_energy_hint=q2_mean, q_cal_tilde=q_cal)
            self._maybe_record_peak_live(force=True)

        out_full = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
        return out_full.reshape(H_q, q_len, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)


def _ordered_band_scatter_sum(
    tgt: torch.Tensor,         # [H_kv, n_disp] int64
    disp_idx: torch.Tensor,    # [H_kv, n_disp] int64
    disp_sum_e: torch.Tensor,  # [H_kv, n_disp, 4] float32
    n_keep: int,
    tot_cand: int,
) -> torch.Tensor:
    """Bitwise-deterministic per-head band energy sum sorted by composite key (tgt * tot_cand + disp_idx)."""
    H_kv, n_disp, C = disp_sum_e.shape
    device = disp_sum_e.device
    if n_disp == 0:
        return torch.zeros((H_kv, n_keep, C), device=device, dtype=disp_sum_e.dtype)
    key = tgt * int(tot_cand) + disp_idx
    order = torch.argsort(key, dim=1)
    tgt_s = torch.gather(tgt, 1, order)
    val_s = torch.gather(disp_sum_e, 1, order.unsqueeze(-1).expand(H_kv, n_disp, C))
    bounds = torch.arange(n_keep + 1, device=device, dtype=tgt_s.dtype).unsqueeze(0).repeat(H_kv, 1)
    offsets = torch.searchsorted(tgt_s, bounds, right=False)
    return torch.segment_reduce(val_s, "sum", offsets=offsets, axis=1, initial=0.0, unsafe=True)


class CF2Cycle2UnifiedLayerState(BaseLayerKVState):
    """
    Cycle 2 Rung 2 & 3 (`cf2_c2b_unified`, `cf2_c2c_calibrated`, `cf2_c2c_surp`):
      - Collapses Tier-1 atoms + active prototypes + cold prototypes into ONE Unified RHT-Q4 Slot Store
        (BF16 on protected Layer 0) with frozen real-token leaders (zero re-quantization drift!).
      - Exact integer mass n >= 1 (`int32`), exact integer conservation (sinks + local + sum(slot_n) == committed_pos).
      - Rate-distortion price `price_i = (rho_i + mean_rho) * n_i * d(i, nearest_other)` (boosted by saturated
        Proxy-B2 `tanh(I/2.5)` in `cf2_c2c_surp`) with single `topk` + `scatter_add_` folding.
      - Single rotated-domain GEMM readout (`q_rht @ K_all_rht`) + One-Plus-Ghosts bias
        `q_coh.k_coh + log[exp(q_inc.k_inc) + (n_c - 1) * exp(kappa * psi_inc)]` (exact identity at n=1!).
      - Online zero-leakage per-head self-calibrated `kappa_h` EMA (`4 B/head`) in `cf2_c2c_calibrated` / `cf2_c2c_surp`.
      - Decode 64-token hysteresis + 1:1 pinned slot replay swap with atoms-win deduplication.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spec = self.budget["v2_layer0_spec"] if self.layer_idx == 0 else self.budget["v2_std_spec"]
        self.use_q4 = bool(self.spec["use_q4"])
        self.is_calibrated = bool(self.spec.get("is_calibrated", False))
        self.is_logn_only = bool(self.spec.get("is_logn_only", False))
        self.is_countonly = bool(self.spec.get("is_countonly", False))
        self.drop_phase_meta = bool(self.spec.get("drop_phase_meta", False))
        self.drop_unused_count_stats = bool(self.spec.get("drop_unused_count_stats", False))
        self.uses_witness_cert = bool(self.spec.get("uses_witness_cert", False))
        self.uses_value_res = bool(self.spec.get("uses_value_res", False))
        self.v_res_cap = int(self.spec.get("v_res_cap", 0))
        self.v_res_bytes_per_head = int(self.spec.get("v_res_bytes_per_head", 0))
        self.v_res_gate_tau: float = 0.05
        self._strict_byte_mode = self.cfg.method in STRICT_PHYSICAL_BYTE_METHODS
        self.uses_surp = bool(self.spec.get("uses_surp", False))
        self.n_sink = int(self.budget["effective_n_sink"])
        self.base_win = int(self.spec["base_win"])
        self.page_reserve = 0
        self.hysteresis = int(self.spec.get("hysteresis", min(64, max(16, self.base_win // 2))))
        self.slot_cap = int(self.spec["slot_cap"])
        self.replay_max_tokens = int(self.budget.get("cf2_replay_max_tokens", 0))
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        # Tier 0 BF16 working set (stored in rotated RHT domain on use_q4 layers for 1-GEMM readout!)
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.local_score: Optional[torch.Tensor] = None     # [H_kv, L_loc] FP32
        self.local_exp: Optional[torch.Tensor] = None       # [H_kv, L_loc] int16

        # Unified Slot Store (n == 1 => exact atom, n > 1 => leader + n-1 counted ghosts)
        self.slot_k_q4: Optional[torch.Tensor] = None       # [H_kv, N, d_h // 2] uint8
        self.slot_k_scale: Optional[torch.Tensor] = None    # [H_kv, N] float16
        self.slot_v_q4: Optional[torch.Tensor] = None       # [H_kv, N, d_h // 2] uint8
        self.slot_v_scale: Optional[torch.Tensor] = None    # [H_kv, N] float16
        self.slot_k_bf16: Optional[torch.Tensor] = None     # [1, H_kv, N, d_h] kv_dtype (Layer 0)
        self.slot_v_bf16: Optional[torch.Tensor] = None     # [1, H_kv, N, d_h] kv_dtype (Layer 0)
        self.slot_n: Optional[torch.Tensor] = None          # [H_kv, N] int32 (exact integer mass!)
        self.slot_pos_tag: Optional[torch.Tensor] = None    # [H_kv, N] int16
        self.slot_pos_spread: Optional[torch.Tensor] = None # [H_kv, N] int16
        self.slot_r2_band: Optional[torch.Tensor] = None    # [H_kv, N, 4] float16
        self.slot_score: Optional[torch.Tensor] = None      # [H_kv, N] float32
        self.slot_exp: Optional[torch.Tensor] = None        # [H_kv, N] int16 (< 0 => pinned)
        # CFv3 optional 18-B (d=128) RHT sign-packed gated value residual prefix [0..J-1]
        self.slot_v_res_bits: Optional[torch.Tensor] = None   # [H_kv, J, d_h // 8] uint8
        self.slot_v_res_scale: Optional[torch.Tensor] = None  # [H_kv, J] float16

        # Fixed per-layer statistics (honestly budgeted in spec["fixed_stat_bytes"]!)
        self.q_energy: Optional[torch.Tensor] = None        # [H_kv, d_h] FP32
        self.plane_shape: Optional[torch.Tensor] = None     # [H_kv, d_h // 2] FP32 (None if drop_unused_count_stats)
        self.v_rms2: Optional[torch.Tensor] = None          # [H_kv] FP32
        self.kappa_h: Optional[torch.Tensor] = None         # [H_kv] FP32 (None if drop_unused_count_stats)
        self.beta_h: Optional[torch.Tensor] = None          # [H_kv] FP32 (ONLY if is_calibrated!)

        # Transient runtime fields (underscore-prefixed -> 0 retained bytes)
        self.fold_watermark: int = 0
        self._last_inv_freq: Optional[torch.Tensor] = None
        self._last_shape_sig: Optional[tuple[int, int, int, int, bool]] = None
        self._decode_steps: int = 0
        self._decode_evictions: int = 0
        self._n_pinned_replay: int = 0
        self._last_atoms_kept: int = 0
        self._max_multi_slots: int = 0
        self._total_merges: int = 0
        self._cached_omega_ref: Optional[tuple[int, int, float]] = None
        self._defer_evict: bool = False
        self._pending_q_cal: Optional[torch.Tensor] = None
        self._pending_scaling: float = 1.0
        self._surp_tape_reader: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self._diag_merge_hook: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = None
        self._doc_ended: bool = False

        # Transactional replay invariants & optional post-commit oracle lineage audit (0 retained tensor bytes!)
        self._replay_shortlist_k: int = 16
        self._replay_swaps_committed: int = 0
        self._replay_truncated: int = 0
        self._replay_aborts: int = 0
        self._replay_exhaustive_fallbacks: int = 0
        self._replay_splits_committed: int = 0
        self._replay_absent_committed: int = 0
        self._replay_singleton_pins: int = 0
        self._cf3_cert_victims: int = 0
        self._cf3_fallback_victims: int = 0
        self._cf3_fallback_heads: int = 0
        self._cf3_impossibility_overflow_pairs: int = 0
        self._cf3_res_invalidations: int = 0
        self._cf3_diag_t: Optional[torch.Tensor] = None
        self._inv_freq_host: Optional[tuple[float, ...]] = None
        self.track_lineage_audit: bool = False
        self._oracle_slot_members: Optional[list[list[set[int]]]] = None
        self._lineage_audit_events: list[dict[str, Any]] = []

    def enable_lineage_audit(self, enabled: bool = True) -> None:
        """Enable or disable exact post-commit oracle cluster-membership tracking (0 tensor bytes)."""
        self.track_lineage_audit = bool(enabled)
        if not self.track_lineage_audit:
            self._oracle_slot_members = None
            self._lineage_audit_events = []

    def get_replay_invariant_stats(self) -> dict[str, int]:
        return {
            "replay_swaps_committed": int(self._replay_swaps_committed),
            "replay_truncated": int(self._replay_truncated),
            "replay_aborts": int(self._replay_aborts),
            "replay_exhaustive_fallbacks": int(self._replay_exhaustive_fallbacks),
            "replay_splits_committed": int(self._replay_splits_committed),
            "replay_absent_committed": int(self._replay_absent_committed),
            "replay_singleton_pins": int(self._replay_singleton_pins),
        }

    def get_lineage_audit_summary(self) -> dict[str, Any]:
        events = list(self._lineage_audit_events)
        n_total = len(events)
        n_splits = sum(1 for e in events if e["mode"] == "split")
        n_absent = sum(1 for e in events if e["mode"] == "absent")
        n_matches = sum(1 for e in events if e["donor_match"])
        n_mismatches = n_total - n_matches
        n_absent_matches = sum(1 for e in events if e["mode"] == "absent" and e["donor_match"])
        n_absent_mismatches = n_absent - n_absent_matches
        return {
            "layer_idx": int(self.layer_idx),
            "total_committed_swaps": int(n_total),
            "splits": int(n_splits),
            "absent_insertions": int(n_absent),
            "donor_matches": int(n_matches),
            "donor_mismatches": int(n_mismatches),
            "mismatch_rate": float(n_mismatches / n_total) if n_total > 0 else 0.0,
            "absent_donor_matches": int(n_absent_matches),
            "absent_donor_mismatches": int(n_absent_mismatches),
            "absent_mismatch_rate": float(n_absent_mismatches / n_absent) if n_absent > 0 else 0.0,
            "events": events,
        }

    def on_doc_end(self) -> None:
        """Freeze document-only online kappa_h calibration once document ingestion completes."""
        self._doc_ended = True

    def flush_diagnostic_accumulators(self) -> None:
        """Flush deferred on-device fold-weight and CFv3 certificate counters to host Python scalars."""
        self.flush_fold_weight_accumulator()
        if self._cf3_diag_t is not None:
            vals = self._cf3_diag_t.detach().cpu().tolist()
            self._cf3_cert_victims += int(vals[0])
            self._cf3_fallback_victims += int(vals[1])
            self._cf3_fallback_heads += int(vals[2])
            self._cf3_impossibility_overflow_pairs += int(vals[3])
            self._cf3_diag_t = None

    def snapshot_post_doc(self) -> dict[str, Any]:
        """Capture an immutable, bit-exact copy of all post-document layer state with exact byte accounting."""
        self.flush_diagnostic_accumulators()
        def _c(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.detach().clone()

        tensors: dict[str, Optional[torch.Tensor]] = {
            "sink_k": _c(self.sink_k),
            "sink_v": _c(self.sink_v),
            "local_k": _c(self.local_k),
            "local_v": _c(self.local_v),
            "local_score": _c(self.local_score),
            "local_exp": _c(self.local_exp),
            "slot_k_q4": _c(self.slot_k_q4),
            "slot_k_scale": _c(self.slot_k_scale),
            "slot_v_q4": _c(self.slot_v_q4),
            "slot_v_scale": _c(self.slot_v_scale),
            "slot_k_bf16": _c(self.slot_k_bf16),
            "slot_v_bf16": _c(self.slot_v_bf16),
            "slot_n": _c(self.slot_n),
            "slot_pos_tag": _c(self.slot_pos_tag),
            "slot_pos_spread": _c(self.slot_pos_spread),
            "slot_r2_band": _c(self.slot_r2_band),
            "slot_score": _c(self.slot_score),
            "slot_exp": _c(self.slot_exp),
            "slot_v_res_bits": _c(self.slot_v_res_bits),
            "slot_v_res_scale": _c(self.slot_v_res_scale),
            "q_energy": _c(self.q_energy),
            "plane_shape": _c(self.plane_shape),
            "v_rms2": _c(self.v_rms2),
            "kappa_h": _c(self.kappa_h),
            "beta_h": _c(self.beta_h),
            "fold_weight_sum_t": _c(self.fold_weight_sum_t),
            "_pending_q_cal": _c(self._pending_q_cal),
        }
        inv_freq_backup = None if self._last_inv_freq is None else self._last_inv_freq.detach().clone()
        snap_objs = [t for t in tensors.values() if t is not None]
        if inv_freq_backup is not None:
            snap_objs.append(inv_freq_backup)
        snap_bytes = unique_storage_bytes(snap_objs)
        oracle_copy = (
            [[set(s) for s in head_m] for head_m in self._oracle_slot_members]
            if self._oracle_slot_members is not None
            else None
        )
        return {
            "layer_idx": int(self.layer_idx),
            "tensors": tensors,
            "snapshot_bytes": int(snap_bytes),
            "scalars": {
                "committed_pos": int(self.committed_pos),
                "peak_kv_tokens": int(self.peak_kv_tokens),
                "peak_live_bytes": int(self.peak_live_bytes),
                "last_active_read_bytes": int(self.last_active_read_bytes),
                "pages_folded": int(self.pages_folded),
                "compactions": int(self.compactions),
                "fold_weight_sum": float(self.fold_weight_sum),
                "fold_weight_steps": int(self.fold_weight_steps),
                "fold_watermark": int(self.fold_watermark),
                "_last_shape_sig": self._last_shape_sig,
                "_decode_steps": int(self._decode_steps),
                "_decode_evictions": int(self._decode_evictions),
                "_n_pinned_replay": int(self._n_pinned_replay),
                "_last_atoms_kept": int(self._last_atoms_kept),
                "_max_multi_slots": int(self._max_multi_slots),
                "_total_merges": int(self._total_merges),
                "_cached_omega_ref": self._cached_omega_ref,
                "_defer_evict": bool(self._defer_evict),
                "_pending_scaling": float(self._pending_scaling),
                "_doc_ended": bool(self._doc_ended),
                "_replay_swaps_committed": int(self._replay_swaps_committed),
                "_replay_truncated": int(self._replay_truncated),
                "_replay_aborts": int(self._replay_aborts),
                "_replay_exhaustive_fallbacks": int(self._replay_exhaustive_fallbacks),
                "_replay_splits_committed": int(self._replay_splits_committed),
                "_replay_absent_committed": int(self._replay_absent_committed),
                "_replay_singleton_pins": int(self._replay_singleton_pins),
                "_cf3_cert_victims": int(self._cf3_cert_victims),
                "_cf3_fallback_victims": int(self._cf3_fallback_victims),
                "_cf3_fallback_heads": int(self._cf3_fallback_heads),
                "_cf3_impossibility_overflow_pairs": int(self._cf3_impossibility_overflow_pairs),
                "_cf3_res_invalidations": int(self._cf3_res_invalidations),
            },
            "oracle_slot_members": oracle_copy,
            "lineage_audit_events": [dict(e) for e in self._lineage_audit_events],
            "inv_freq_backup": inv_freq_backup,
        }

    def restore_post_doc(
        self,
        snapshot: dict[str, Any],
        *,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> None:
        """Restore bit-exact post-document layer state from a snapshot without mutating the snapshot.

        Rebinds the model-owned RoPE `inv_freq` reference BEFORE any query replay can execute so
        `_current_n_coh()` and replay joint-feature geometry remain bit-identical after `reset_cache()`.
        """
        if int(snapshot.get("layer_idx", -1)) != int(self.layer_idx):
            raise ValueError(
                f"Snapshot layer_idx={snapshot.get('layer_idx')} does not match layer_idx={self.layer_idx}"
            )
        tensors = snapshot["tensors"]
        for name, val in tensors.items():
            setattr(self, name, None if val is None else val.detach().clone())
        for name, val in snapshot["scalars"].items():
            setattr(self, name, val)
        if inv_freq is not None:
            self._last_inv_freq = inv_freq
        else:
            inv_backup = snapshot.get("inv_freq_backup")
            self._last_inv_freq = None if inv_backup is None else inv_backup.detach().clone()
        oracle_src = snapshot.get("oracle_slot_members")
        self._oracle_slot_members = (
            [[set(s) for s in head_m] for head_m in oracle_src] if oracle_src is not None else None
        )
        self._lineage_audit_events = [dict(e) for e in snapshot.get("lineage_audit_events", [])]

    def reset(self) -> None:
        super().reset()
        self._doc_ended = False
        self.sink_k = self.sink_v = self.local_k = self.local_v = None
        self.local_score = self.local_exp = None
        self.slot_k_q4 = self.slot_k_scale = self.slot_v_q4 = self.slot_v_scale = None
        self.slot_k_bf16 = self.slot_v_bf16 = None
        self.slot_n = self.slot_pos_tag = self.slot_pos_spread = None
        self.slot_r2_band = self.slot_score = self.slot_exp = None
        self.slot_v_res_bits = self.slot_v_res_scale = None
        self.q_energy = self.plane_shape = self.v_rms2 = self.kappa_h = self.beta_h = None
        self.fold_watermark = 0
        self._last_inv_freq = None
        self._last_shape_sig = None
        self._decode_steps = 0
        self._decode_evictions = 0
        self._n_pinned_replay = 0
        self._last_atoms_kept = 0
        self._max_multi_slots = 0
        self._total_merges = 0
        self._cached_omega_ref = None
        self._pending_q_cal = None
        self._replay_swaps_committed = 0
        self._replay_truncated = 0
        self._replay_aborts = 0
        self._replay_exhaustive_fallbacks = 0
        self._replay_splits_committed = 0
        self._replay_absent_committed = 0
        self._replay_singleton_pins = 0
        self._cf3_cert_victims = 0
        self._cf3_fallback_victims = 0
        self._cf3_fallback_heads = 0
        self._cf3_impossibility_overflow_pairs = 0
        self._cf3_res_invalidations = 0
        self._cf3_diag_t = None
        self._oracle_slot_members = None
        self._lineage_audit_events = []

    @staticmethod
    def _pos_to_tag16(pos: torch.Tensor) -> torch.Tensor:
        return ((pos.to(torch.int64) & 0xFFFF) - 32768).to(torch.int16)

    @staticmethod
    def _tag16_to_abs_pos(tag16: torch.Tensor, ref_pos: int) -> torch.Tensor:
        u16 = tag16.to(torch.int64) + 32768
        base = int(ref_pos) - (int(ref_pos) & 0xFFFF)
        cand = base + u16
        return torch.where(cand > int(ref_pos), cand - 65536, cand)

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_slot_len(self) -> int:
        return 0 if self.slot_n is None else int(self.slot_n.shape[1])

    @property
    def active_atom_len(self) -> int:
        return self.active_slot_len

    @property
    def active_replay_len(self) -> int:
        return int(self._n_pinned_replay)

    @property
    def active_v_res_len(self) -> int:
        return 0 if self.slot_v_res_scale is None else int(self.slot_v_res_scale.shape[1])

    def mass_conservation_per_head(self) -> tuple[torch.Tensor, int]:
        """Exact integer mass conservation: sinks + local + sum(slot_n) == committed_pos."""
        base = int(self.active_sink_len + self.active_local_len)
        if self.slot_n is not None and self.slot_n.numel() > 0:
            return self.slot_n.to(torch.int64).sum(dim=-1) + base, int(self.committed_pos)
        dev = self.sink_k.device if self.sink_k is not None else torch.device("cpu")
        return torch.full((self.num_kv_heads,), base, device=dev, dtype=torch.int64), int(self.committed_pos)

    def expected_live_bytes(self) -> int:
        """Exact occupancy-based physical byte formula for strict-byte verification (`live == unique == expected`)."""
        bytes_per_kv = int(self.budget["bytes_per_kv_token"])
        sink_b = self.active_sink_len * bytes_per_kv
        loc_b = self.active_local_len * (bytes_per_kv + 6 * self.num_kv_heads)
        slot_b = self.active_slot_len * (int(self.spec["slot_kv_bytes"]) + int(self.spec["slot_meta_bytes"]))
        res_b = (
            self.active_v_res_len
            * self.num_kv_heads
            * (self.v_res_bytes_per_head if self.v_res_bytes_per_head > 0 else rht_val_res_bytes_per_slot_head(self.head_dim))
        ) if self.active_v_res_len > 0 else 0
        fixed_b = int(self.spec["fixed_stat_bytes"]) if self.q_energy is not None else 0
        return sink_b + loc_b + slot_b + res_b + fixed_b

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.local_score)
            + _obj_bytes(self.local_exp)
            + _obj_bytes(self.slot_k_q4)
            + _obj_bytes(self.slot_k_scale)
            + _obj_bytes(self.slot_v_q4)
            + _obj_bytes(self.slot_v_scale)
            + _obj_bytes(self.slot_k_bf16)
            + _obj_bytes(self.slot_v_bf16)
            + _obj_bytes(self.slot_n)
            + _obj_bytes(self.slot_pos_tag)
            + _obj_bytes(self.slot_pos_spread)
            + _obj_bytes(self.slot_r2_band)
            + _obj_bytes(self.slot_score)
            + _obj_bytes(self.slot_exp)
            + _obj_bytes(self.slot_v_res_bits)
            + _obj_bytes(self.slot_v_res_scale)
            + _obj_bytes(self.q_energy)
            + _obj_bytes(self.plane_shape)
            + _obj_bytes(self.v_rms2)
            + _obj_bytes(self.kappa_h)
            + _obj_bytes(self.beta_h)
        )

    def _maybe_record_peak_live(self, force: bool = False) -> None:
        sig = (
            self.active_sink_len,
            self.active_local_len,
            self.active_slot_len,
            self.active_v_res_len,
            self.q_energy is not None,
        )
        if force or sig != self._last_shape_sig:
            self._last_shape_sig = sig
            cur = self.live_retained_bytes()
            if cur > self.peak_live_bytes:
                self.peak_live_bytes = cur
            self.last_active_read_bytes = cur

    def _ensure_stats(self, device: torch.device) -> None:
        if self.slot_cap <= 0:
            return
        if self.q_energy is None:
            half = self.head_dim // 2
            b_sz = max(1, half // 4)
            self.q_energy = torch.ones((self.num_kv_heads, self.head_dim), device=device, dtype=torch.float32)
            if self.drop_unused_count_stats:
                self.plane_shape = None
            else:
                self.plane_shape = torch.full((self.num_kv_heads, half), 1.0 / float(b_sz), device=device, dtype=torch.float32)
            self.v_rms2 = torch.ones((self.num_kv_heads,), device=device, dtype=torch.float32)
            if self.is_calibrated:
                self.kappa_h = (
                    None
                    if self.drop_unused_count_stats
                    else torch.ones((self.num_kv_heads,), device=device, dtype=torch.float32)
                )
                self.beta_h = torch.zeros((self.num_kv_heads,), device=device, dtype=torch.float32)

    def _current_n_coh(self) -> int:
        span = max(64, int(self.fold_watermark) - int(self.n_sink))
        return compute_dynamic_n_coh(
            self.head_dim // 2,
            span,
            inv_freq=self._last_inv_freq,
            inv_freq_host=self._inv_freq_host,
        )

    def _omega_hi_ref(self, n_coh: int) -> float:
        """Cached median RoPE angular frequency of incoherent high-freq planes (zero hot-path syncs!)."""
        inv_id = id(self._last_inv_freq) if self._last_inv_freq is not None else 0
        if self._cached_omega_ref is not None and self._cached_omega_ref[0] == n_coh and self._cached_omega_ref[1] == inv_id:
            return self._cached_omega_ref[2]
        half = self.head_dim // 2
        split = max(1, half - n_coh)
        if self._inv_freq_host is not None and len(self._inv_freq_host) == half:
            val = float(self._inv_freq_host[split // 2])
        elif self._last_inv_freq is not None and int(self._last_inv_freq.numel()) == half:
            val = float(self._last_inv_freq[split // 2].item())
        else:
            val = float(1_000_000.0 ** (-2.0 * float(split // 2) / float(self.head_dim)))
        self._cached_omega_ref = (n_coh, inv_id, val)
        return val

    def _pairwise_nearest_other(
        self,
        U: torch.Tensor,
        *,
        return_indices: bool = False,
    ) -> Any:
        """Compute d(i, nearest other j != i) (and optionally argmin f(i)) via bmm (tiled when M > 2048!)."""
        H_kv, M, _ = U.shape
        if M <= 1:
            d_one = torch.ones((H_kv, M), device=U.device, dtype=torch.float32)
            if return_indices:
                return d_one, torch.zeros((H_kv, M), device=U.device, dtype=torch.long)
            return d_one
        U2 = (U * U).sum(dim=-1)  # [H_kv, M]
        if M <= 2048:
            D = (U2[:, :, None] + U2[:, None, :] - 2.0 * torch.bmm(U, U.transpose(1, 2))).clamp(min=0.0)
            D.diagonal(dim1=1, dim2=2).fill_(float("inf"))
            mn = D.min(dim=-1)
            if return_indices:
                return mn.values, mn.indices.to(torch.long)
            return mn.values
        # Tiled 512-row blocks: O(512 * M) transient buffer even at 32K!
        d_min = torch.empty((H_kv, M), device=U.device, dtype=torch.float32)
        nn_idx = torch.empty((H_kv, M), device=U.device, dtype=torch.long) if return_indices else None
        Ut = U.transpose(1, 2)
        tile = 512
        for i0 in range(0, M, tile):
            i1 = min(M, i0 + tile)
            Db = (U2[:, i0:i1, None] + U2[:, None, :] - 2.0 * torch.bmm(U[:, i0:i1, :], Ut)).clamp(min=0.0)
            row_idx = torch.arange(i1 - i0, device=U.device)
            Db[:, row_idx, row_idx + i0] = float("inf")
            mn = Db.min(dim=-1)
            d_min[:, i0:i1] = mn.values
            if nn_idx is not None:
                nn_idx[:, i0:i1] = mn.indices.to(torch.long)
        if return_indices:
            return d_min, nn_idx
        return d_min

    def _update_slot_calib_online(
        self,
        q_cal_tilde: torch.Tensor,     # [H_kv, G, Q_cal, d_h] FP32 (scaled by 1/sqrt(d_h))
        surv_k: torch.Tensor,          # [H_kv, n_keep, d_h] FP32
        disp_k: torch.Tensor,          # [H_kv, n_disp, d_h] FP32
        surv_n: torch.Tensor,          # [H_kv, n_keep] int32 (pre-merge mass)
        disp_n: torch.Tensor,          # [H_kv, n_disp] int32
        surv_n_new: torch.Tensor,      # [H_kv, n_keep] int32 (post-merge mass)
        tgt: torch.Tensor,             # [H_kv, n_disp] int64
        new_r2: torch.Tensor,          # [H_kv, n_keep, 4] FP32 (post-merge band energy)
        disp_e_band: torch.Tensor,     # [H_kv, n_disp, 4] FP32
        surv_spr_new: torch.Tensor,    # [H_kv, n_keep] int32 (post-merge spread)
        n_coh: int,
    ) -> None:
        """
        Zero-leakage exact pre/post-compaction softplus+FW-matched 2x2 Gauss-Newton calibration of
        per-head (kappa_h, beta_h) in [0.0, 1.5] x [-1.5, 1.0]:
          - Compares exact pre-compaction log-partition of newly-merged fresh (leader + disp) tokens
            against the exact post-compaction forward_attention softplus+Fenton-Wilkinson readout on
            those same survivors (with fresh-ghost fallback on later chunks).
          - Strictly document-only (frozen permanently at `on_doc_end()`), zero CPU->GPU syncs!
        """
        if not self.is_calibrated or self._doc_ended or self.beta_h is None:
            return
        if not self.is_countonly and (self.kappa_h is None or self.plane_shape is None):
            return
        H_kv, G, Q_cal, d_h = q_cal_tilde.shape
        n_keep = int(surv_k.shape[1])
        n_disp = int(disp_k.shape[1])
        if Q_cal <= 0 or n_keep <= 0 or n_disp <= 0:
            return

        device = q_cal_tilde.device
        half = d_h // 2
        split = max(0, half - n_coh)
        q_flat = q_cal_tilde.reshape(H_kv, G * Q_cal, d_h)

        # Clean newly-merged slots: surv_n == 1 absorbing ONLY fresh disp_n == 1 tokens (100% exact ground truth!)
        disp_is_multi = (disp_n > 1).to(torch.int32)
        recv_multi = torch.zeros((H_kv, n_keep), device=device, dtype=torch.int32)
        recv_multi.scatter_add_(1, tgt, disp_is_multi)
        clean_surv = (surv_n == 1) & (surv_n_new > 1) & (recv_multi == 0)
        clean_disp = torch.gather(clean_surv, 1, tgt) & (disp_n == 1)
        use_clean = clean_surv.sum(dim=-1) >= 8  # [H_kv]

        surv_logits = torch.bmm(q_flat, surv_k.transpose(1, 2)).view(H_kv, G, Q_cal, n_keep)
        disp_logits = torch.bmm(q_flat, disp_k.transpose(1, 2)).view(H_kv, G, Q_cal, n_disp)

        m_s_clean = clean_surv[:, None, None, :]
        m_d_clean = clean_disp[:, None, None, :]
        L_true_clean = torch.logsumexp(
            torch.cat(
                [
                    surv_logits.masked_fill(~m_s_clean, -1e9),
                    disp_logits.masked_fill(~m_d_clean, -1e9),
                ],
                dim=-1,
            ),
            dim=-1,
        )

        # Calibrated count-only control (`cf2_c2c_countonly`): 1D Gauss-Newton on beta_h ONLY
        # over clean newly-merged clusters (exact same L_true_clean; zero psi/kappa/q_inc; skip when ~use_clean).
        if self.is_countonly:
            m_g_s = (surv_n_new - 1).clamp(min=1).to(torch.float32)[:, None, None, :]
            log_m_s = torch.log(m_g_s)
            b_cur = self.beta_h.clone()
            for _ in range(4):
                b_4d = b_cur[:, None, None, None]
                g_arg_s = (log_m_s + b_4d).clamp(min=-40.0, max=40.0)
                pred_s = (surv_logits + F.softplus(g_arg_s)).masked_fill(~m_s_clean, -1e9)
                L_pred_clean = torch.logsumexp(pred_s, dim=-1)
                p_s = torch.softmax(pred_s, dim=-1)
                sig_s = torch.sigmoid(g_arg_s)
                gb_clean = (p_s * sig_s).sum(dim=-1)
                err_q = L_true_clean - L_pred_clean
                h22 = (gb_clean * gb_clean).sum(dim=(1, 2)) + 1e-2
                r2 = (gb_clean * err_q).sum(dim=(1, 2))
                db = (r2 / h22).clamp(min=-0.4, max=0.4)
                b_cur = torch.where(use_clean, (b_cur + db).clamp(min=-1.5, max=1.0), b_cur)
            w_ema = max(0.35, 1.0 / float(self.compactions + 1))
            b_new = ((1.0 - w_ema) * self.beta_h + w_ema * b_cur).clamp(min=-1.5, max=1.0)
            self.beta_h.copy_(torch.where(use_clean, b_new, self.beta_h))
            return

        # Strict incoherent query masking (zero coherent-band double-counting!)
        q_inc_c = torch.zeros_like(q_cal_tilde)
        if split > 0:
            q_inc_c[..., :split] = q_cal_tilde[..., :split]
            q_inc_c[..., half : half + split] = q_cal_tilde[..., half : half + split]
        q_inc_dot_s = torch.bmm(q_inc_c.reshape(H_kv, G * Q_cal, d_h), surv_k.transpose(1, 2)).view(H_kv, G, Q_cal, n_keep)

        omega_ref = self._omega_hi_ref(n_coh)
        g_s = (1.0 - torch.exp(-0.5 * ((omega_ref * surv_spr_new.to(torch.float32)) ** 2).clamp(max=80.0)))[:, None, None, :]
        m_g_s = (surv_n_new - 1).clamp(min=1).to(torch.float32)[:, None, None, :]
        log_m_s = torch.log(m_g_s)
        psi_raw_s, hoeff_s = c2_bessel_psi_4band(q_inc_c, new_r2, self.plane_shape, r_is_r2=True)
        psi_unit_s = psi_raw_s * g_s

        # Fallback for later chunks with < 8 fresh-only merges: match fresh displaced ghosts directly
        fresh_d = disp_n == 1
        has_fr = fresh_d.any(dim=-1)
        use_fr = torch.where(has_fr.unsqueeze(-1), fresh_d, torch.ones_like(fresh_d))[:, None, None, :]
        L_true_fb = torch.logsumexp(disp_logits.masked_fill(~use_fr, -1e9), dim=-1)
        tgt_4d = tgt[:, None, None, :].expand(H_kv, G, Q_cal, n_disp)
        tgt_l_fb = torch.gather(surv_logits, 3, tgt_4d)
        tgt_qinc_fb = torch.gather(q_inc_dot_s, 3, tgt_4d)
        g_fb = torch.gather(g_s, 3, tgt[:, None, None, :])
        base_fb = tgt_l_fb - g_fb * tgt_qinc_fb
        psi_raw_fb, hoeff_fb = c2_bessel_psi_4band(q_inc_c, disp_e_band, self.plane_shape, r_is_r2=True)
        psi_unit_fb = psi_raw_fb * g_fb
        m_fb = torch.gather(m_g_s, 3, tgt[:, None, None, :])

        tau_cap_f = float(self.cfg.tau_cap)
        k_cur = self.kappa_h.clone()
        b_cur = self.beta_h.clone()
        uc3 = use_clean[:, None, None]

        for _ in range(4):
            k_4d = k_cur[:, None, None, None]
            b_4d = b_cur[:, None, None, None]

            # Exact clean-slot softplus + FW readout & analytical derivatives
            psi_k_s = torch.minimum(psi_unit_s * k_4d, hoeff_s).clamp(min=0.0, max=tau_cap_f)
            psi_eff_s = c2_quenched_fw_cumulant(psi_k_s, m_g_s)
            g_arg_s = (psi_eff_s + log_m_s + b_4d - q_inc_dot_s * g_s).clamp(min=-40.0, max=40.0)
            pred_s = (surv_logits + F.softplus(g_arg_s)).masked_fill(~m_s_clean, -1e9)
            L_pred_clean = torch.logsumexp(pred_s, dim=-1)
            p_s = torch.softmax(pred_s, dim=-1)
            sig_s = torch.sigmoid(g_arg_s)
            e2s = torch.exp((-2.0 * psi_k_s).clamp(min=-40.0, max=0.0))
            dpe_s = (1.0 - 1.0 / (1.0 + (m_g_s - 1.0) * e2s)).clamp(min=0.0)
            act_s = (psi_unit_s * k_4d < hoeff_s) & (psi_k_s < tau_cap_f)
            gk_clean = (p_s * sig_s * torch.where(act_s, psi_unit_s * dpe_s, torch.zeros_like(psi_unit_s))).sum(dim=-1)
            gb_clean = (p_s * sig_s).sum(dim=-1)

            # Fallback fresh-ghost readout & analytical derivatives
            psi_k_f = torch.minimum(psi_unit_fb * k_4d, hoeff_fb).clamp(min=0.0, max=tau_cap_f)
            psi_eff_f = c2_quenched_fw_cumulant(psi_k_f, m_fb)
            pred_f = (base_fb + psi_eff_f + b_4d).masked_fill(~use_fr, -1e9)
            L_pred_fb = torch.logsumexp(pred_f, dim=-1)
            p_f = torch.softmax(pred_f, dim=-1)
            e2f = torch.exp((-2.0 * psi_k_f).clamp(min=-40.0, max=0.0))
            dpe_f = (1.0 - 1.0 / (1.0 + (m_fb - 1.0) * e2f)).clamp(min=0.0)
            act_f = (psi_unit_fb * k_4d < hoeff_fb) & (psi_k_f < tau_cap_f)
            gk_fb = (p_f * torch.where(act_f, psi_unit_fb * dpe_f, torch.zeros_like(psi_unit_fb))).sum(dim=-1)
            gb_fb = torch.ones_like(gk_fb)

            err_q = torch.where(uc3, L_true_clean - L_pred_clean, L_true_fb - L_pred_fb)
            gk_q = torch.where(uc3, gk_clean, gk_fb)
            gb_q = torch.where(uc3, gb_clean, gb_fb)

            # Regularized 2x2 Gauss-Newton step for (dk, db)
            h11 = (gk_q * gk_q).sum(dim=(1, 2)) + 1e-2
            h12 = (gk_q * gb_q).sum(dim=(1, 2))
            h22 = (gb_q * gb_q).sum(dim=(1, 2)) + 1e-2
            r1 = (gk_q * err_q).sum(dim=(1, 2))
            r2 = (gb_q * err_q).sum(dim=(1, 2))
            det = (h11 * h22 - h12 * h12).clamp(min=1e-4)
            dk = ((h22 * r1 - h12 * r2) / det).clamp(min=-0.4, max=0.4)
            db = ((-h12 * r1 + h11 * r2) / det).clamp(min=-0.4, max=0.4)
            k_cur = (k_cur + dk).clamp(min=0.0, max=1.5)
            b_cur = (b_cur + db).clamp(min=-1.5, max=1.0)

        # Unbiased fast warmup on early compactions, smooth 0.35 EMA on long 16K/32K streams
        w_ema = max(0.35, 1.0 / float(self.compactions + 1))
        self.kappa_h.copy_(((1.0 - w_ema) * self.kappa_h + w_ema * k_cur).clamp(min=0.0, max=1.5))
        self.beta_h.copy_(((1.0 - w_ema) * self.beta_h + w_ema * b_cur).clamp(min=-1.5, max=1.0))

    def _evict_local_unified(
        self,
        target_local: int,
        q_cal_tilde: Optional[torch.Tensor] = None,
        scaling: float = 1.0,
    ) -> None:
        """Single-shot Unified Mass Store update (frozen leaders, exact int32 mass, 0 CPU syncs!)."""
        if self.local_k is None or self.local_v is None or self.local_score is None or self.local_exp is None:
            return
        loc_len = int(self.local_k.shape[2])
        if loc_len <= target_local:
            return

        n_move = loc_len - target_local
        device = self.local_k.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        half = d_h // 2
        self._ensure_stats(device)

        next_start = self.n_sink if self.fold_watermark == 0 else self.fold_watermark
        next_end = next_start + n_move

        mk_stored = self.local_k[:, :, :n_move, :]
        mv_stored = self.local_v[:, :, :n_move, :]
        ms = self.local_score[:, :n_move]
        me = self.local_exp[:, :n_move]
        mpos_abs = torch.arange(next_start, next_end, device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, n_move)
        mpos_tag = self._pos_to_tag16(mpos_abs).contiguous()

        rem_loc = loc_len - n_move
        if rem_loc > 0:
            self.local_k = _compact(self.local_k[:, :, n_move:, :])
            self.local_v = _compact(self.local_v[:, :, n_move:, :])
            self.local_score = _compact(self.local_score[:, n_move:])
            self.local_exp = _compact(self.local_exp[:, n_move:])
        else:
            self.local_k = self.local_v = self.local_score = self.local_exp = None

        self.fold_watermark = next_end
        if self.slot_cap <= 0:
            self.pages_folded += 1
            return

        # Unrotate incoming tokens once for feature/stats computation (they are already RHT-rotated if use_q4!)
        if self.use_q4:
            mk_rht = mk_stored[0].to(torch.float32)
            mv_rht = mv_stored[0].to(torch.float32)
            mk_unrot = rht_inverse(mk_rht, layer_id=self.layer_idx, stream=0)
            mv_unrot = rht_inverse(mv_rht, layer_id=self.layer_idx, stream=1)
        else:
            mk_rht = mv_rht = None
            mk_unrot = mk_stored[0].to(torch.float32)
            mv_unrot = mv_stored[0].to(torch.float32)

        # Update running v_rms2 and (when retained) 4-band plane_shape from departing tokens
        assert self.v_rms2 is not None and self.q_energy is not None
        v2_batch = (mv_unrot * mv_unrot).mean(dim=(1, 2)).clamp(min=1e-6)
        self.v_rms2.mul_(0.85).add_(0.15 * v2_batch)

        if self.plane_shape is not None:
            b_sz = max(1, half // 4)
            n_bands = half // b_sz
            k_var = mk_unrot.var(dim=1, unbiased=False).clamp(min=1e-6)
            p_var = (k_var[:, : n_bands * b_sz] + k_var[:, half : half + n_bands * b_sz]).view(H_kv, n_bands, b_sz)
            p_shape_b = (p_var / p_var.sum(dim=-1, keepdim=True).clamp(min=1e-12)).reshape(H_kv, n_bands * b_sz)
            self.plane_shape[:, : n_bands * b_sz].mul_(0.85).add_(0.15 * p_shape_b)

        old_len = self.active_slot_len
        tot_cand = old_len + n_move

        # Case 1: Everything fits into slot_cap without folding!
        if tot_cand <= self.slot_cap:
            n_ones = torch.ones((H_kv, n_move), device=device, dtype=torch.int32)
            z_sp = None if self.drop_phase_meta else torch.zeros((H_kv, n_move), device=device, dtype=torch.int16)
            z_r2 = None if self.drop_phase_meta else torch.zeros((H_kv, n_move, 4), device=device, dtype=torch.float16)
            if self.use_q4:
                assert mk_rht is not None and mv_rht is not None
                nk_q4, nk_sc = pack_lloyd4(mk_rht)
                nv_q4, nv_sc = pack_lloyd4(mv_rht)
                if old_len == 0:
                    self.slot_k_q4, self.slot_k_scale = nk_q4, nk_sc
                    self.slot_v_q4, self.slot_v_scale = nv_q4, nv_sc
                    self.slot_n, self.slot_pos_tag = n_ones, mpos_tag
                    self.slot_pos_spread, self.slot_r2_band = z_sp, z_r2
                    self.slot_score, self.slot_exp = _compact(ms), _compact(me)
                else:
                    assert self.slot_k_q4 is not None and self.slot_k_scale is not None
                    assert self.slot_v_q4 is not None and self.slot_v_scale is not None
                    assert self.slot_n is not None and self.slot_pos_tag is not None
                    assert self.slot_score is not None and self.slot_exp is not None
                    self.slot_k_q4 = torch.cat([self.slot_k_q4, nk_q4], dim=1).contiguous()
                    self.slot_k_scale = torch.cat([self.slot_k_scale, nk_sc], dim=1).contiguous()
                    self.slot_v_q4 = torch.cat([self.slot_v_q4, nv_q4], dim=1).contiguous()
                    self.slot_v_scale = torch.cat([self.slot_v_scale, nv_sc], dim=1).contiguous()
                    self.slot_n = torch.cat([self.slot_n, n_ones], dim=1).contiguous()
                    self.slot_pos_tag = torch.cat([self.slot_pos_tag, mpos_tag], dim=1).contiguous()
                    if not self.drop_phase_meta:
                        assert self.slot_pos_spread is not None and self.slot_r2_band is not None
                        assert z_sp is not None and z_r2 is not None
                        self.slot_pos_spread = torch.cat([self.slot_pos_spread, z_sp], dim=1).contiguous()
                        self.slot_r2_band = torch.cat([self.slot_r2_band, z_r2], dim=1).contiguous()
                    self.slot_score = torch.cat([self.slot_score, ms], dim=1).contiguous()
                    self.slot_exp = torch.cat([self.slot_exp, me], dim=1).contiguous()
            else:
                if old_len == 0:
                    self.slot_k_bf16, self.slot_v_bf16 = _compact(mk_stored), _compact(mv_stored)
                    self.slot_n, self.slot_pos_tag = n_ones, mpos_tag
                    self.slot_pos_spread, self.slot_r2_band = z_sp, z_r2
                    self.slot_score, self.slot_exp = _compact(ms), _compact(me)
                else:
                    assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
                    assert self.slot_n is not None and self.slot_pos_tag is not None
                    assert self.slot_score is not None and self.slot_exp is not None
                    self.slot_k_bf16 = torch.cat([self.slot_k_bf16, mk_stored], dim=2).contiguous()
                    self.slot_v_bf16 = torch.cat([self.slot_v_bf16, mv_stored], dim=2).contiguous()
                    self.slot_n = torch.cat([self.slot_n, n_ones], dim=1).contiguous()
                    self.slot_pos_tag = torch.cat([self.slot_pos_tag, mpos_tag], dim=1).contiguous()
                    if not self.drop_phase_meta:
                        assert self.slot_pos_spread is not None and self.slot_r2_band is not None
                        assert z_sp is not None and z_r2 is not None
                        self.slot_pos_spread = torch.cat([self.slot_pos_spread, z_sp], dim=1).contiguous()
                        self.slot_r2_band = torch.cat([self.slot_r2_band, z_r2], dim=1).contiguous()
                    self.slot_score = torch.cat([self.slot_score, ms], dim=1).contiguous()
                    self.slot_exp = torch.cat([self.slot_exp, me], dim=1).contiguous()
            if self.track_lineage_audit:
                if self._oracle_slot_members is None:
                    self._oracle_slot_members = [[] for _ in range(H_kv)]
                new_pos_seq = list(range(int(next_start), int(next_end)))
                for h in range(H_kv):
                    self._oracle_slot_members[h].extend([{p} for p in new_pos_seq])
            self.pages_folded += 1
            return

        # Case 2: Unified Rate-Distortion Eviction & Folding (tot_cand > slot_cap)
        n_coh = self._current_n_coh()
        n_keep = self.slot_cap
        n_disp = tot_cand - n_keep

        # Build unrotated FP32 K/V for existing slots + incoming tokens
        if old_len > 0:
            assert self.slot_n is not None and self.slot_pos_tag is not None
            assert self.slot_score is not None and self.slot_exp is not None
            if self.use_q4:
                assert self.slot_k_q4 is not None and self.slot_k_scale is not None
                assert self.slot_v_q4 is not None and self.slot_v_scale is not None
                ok_unrot = dequantize_rht4_unrotated(self.slot_k_q4, self.slot_k_scale, layer_id=self.layer_idx, stream=0)
                ov_unrot = dequantize_rht4_unrotated(self.slot_v_q4, self.slot_v_scale, layer_id=self.layer_idx, stream=1)
            else:
                assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
                ok_unrot = self.slot_k_bf16[0].to(torch.float32)
                ov_unrot = self.slot_v_bf16[0].to(torch.float32)

            K_all = torch.cat([ok_unrot, mk_unrot], dim=1)
            V_all = torch.cat([ov_unrot, mv_unrot], dim=1)
            n_all = torch.cat([self.slot_n, torch.ones((H_kv, n_move), device=device, dtype=torch.int32)], dim=1)
            tag_all = torch.cat([self.slot_pos_tag, mpos_tag], dim=1)
            old_abs = self._tag16_to_abs_pos(self.slot_pos_tag, self.committed_pos)
            abs_all = torch.cat([old_abs, mpos_abs], dim=1)
            if not self.drop_phase_meta:
                assert self.slot_pos_spread is not None and self.slot_r2_band is not None
                spr_all: Optional[torch.Tensor] = torch.cat(
                    [self.slot_pos_spread, torch.zeros((H_kv, n_move), device=device, dtype=torch.int16)], dim=1
                )
                r2_all: Optional[torch.Tensor] = torch.cat(
                    [self.slot_r2_band.to(torch.float32), torch.zeros((H_kv, n_move, 4), device=device, dtype=torch.float32)],
                    dim=1,
                )
            else:
                spr_all = None
                r2_all = None
            sc_all = torch.cat([self.slot_score, ms], dim=1)
            exp_all = torch.cat([self.slot_exp, me], dim=1)
        else:
            ok_unrot = None
            K_all, V_all = mk_unrot, mv_unrot
            n_all = torch.ones((H_kv, n_move), device=device, dtype=torch.int32)
            tag_all, abs_all = mpos_tag, mpos_abs
            spr_all = None if self.drop_phase_meta else torch.zeros((H_kv, n_move), device=device, dtype=torch.int16)
            r2_all = None if self.drop_phase_meta else torch.zeros((H_kv, n_move, 4), device=device, dtype=torch.float32)
            sc_all, exp_all = ms, me

        U_all = c2_build_joint_features(K_all, V_all, self.q_energy, self.v_rms2, n_coh, alpha_v=1.0, lambda_r=0.5)

        # Rate-distortion price: price_i = a_i * n_i * d(i, nearest_other) in FP64 (overflow-free!)
        if self.uses_witness_cert:
            d_min, nn_idx = self._pairwise_nearest_other(U_all, return_indices=True)
        else:
            d_min = self._pairwise_nearest_other(U_all)  # [H_kv, tot_cand]
            nn_idx = None
        is_pin = exp_all < 0
        exp_abs = torch.where(is_pin, (-1 - exp_all), exp_all).to(torch.float64).clamp(min=1.0)
        rho = sc_all.to(torch.float64) / exp_abs
        mean_rho = rho.mean(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.uses_surp and self._surp_tape_reader is not None:
            phi_s = self._surp_tape_reader(abs_all).to(device=device, dtype=torch.float64)
            a_prior = rho + mean_rho * (0.25 + 1.50 * phi_s)
        else:
            a_prior = rho + mean_rho
        w_f64 = a_prior * n_all.to(torch.float64)
        price_f64 = w_f64 * d_min.to(torch.float64)
        if self.uses_witness_cert and nn_idx is not None:
            disp_idx, cert_diag_t = c3_select_certified_victims(
                nn_idx, w_f64, price_f64, is_pin, n_disp, return_host_diag=False
            )
            if self._cf3_diag_t is None:
                self._cf3_diag_t = cert_diag_t
            else:
                self._cf3_diag_t = self._cf3_diag_t + cert_diag_t
        elif self._n_pinned_replay > 0:
            # Zero-sync, collision-proof lexicographic sort: all unpinned slots get key in [0, tot_cand),
            # all pinned slots get key in [tot_cand, 2*tot_cand), so no +inf/nan price can ever collide with a pin!
            p_ord = torch.argsort(price_f64, dim=-1, descending=False, stable=True)
            rank = torch.empty_like(p_ord)
            rank.scatter_(1, p_ord, torch.arange(tot_cand, device=device, dtype=p_ord.dtype).unsqueeze(0).expand(H_kv, tot_cand))
            lex_key = rank + is_pin.to(p_ord.dtype) * tot_cand
            disp_idx = torch.topk(lex_key, k=n_disp, dim=-1, largest=False, sorted=False).indices
        else:
            disp_idx = torch.topk(price_f64, k=n_disp, dim=-1, largest=False, sorted=False).indices  # [H_kv, n_disp]
        keep_mask = torch.ones((H_kv, tot_cand), device=device, dtype=torch.bool)
        keep_mask.scatter_(1, disp_idx, False)
        surv_idx = torch.topk(keep_mask.to(torch.int8), k=n_keep, dim=-1, largest=True, sorted=False).indices  # [H_kv, n_keep]

        # Find each displaced slot's nearest survivor via ONE bmm(U_disp, U_surv.T)
        d_feat = int(U_all.shape[-1])
        U_disp = torch.gather(U_all, 1, disp_idx.unsqueeze(-1).expand(H_kv, n_disp, d_feat))
        U_surv = torch.gather(U_all, 1, surv_idx.unsqueeze(-1).expand(H_kv, n_keep, d_feat))
        Ud2 = (U_disp * U_disp).sum(dim=-1, keepdim=True)
        Us2 = (U_surv * U_surv).sum(dim=-1).unsqueeze(1)
        D_ds = (Ud2 + Us2 - 2.0 * torch.bmm(U_disp, U_surv.transpose(1, 2))).clamp(min=0.0)
        tgt = D_ds.argmin(dim=-1)  # [H_kv, n_disp] in [0..n_keep-1]

        # Gather survivor metadata
        surv_n = torch.gather(n_all, 1, surv_idx).contiguous()
        surv_tag = torch.gather(tag_all, 1, surv_idx).contiguous()
        surv_abs = torch.gather(abs_all, 1, surv_idx)
        surv_sc = torch.gather(sc_all, 1, surv_idx).contiguous()
        surv_exp = torch.gather(exp_all, 1, surv_idx).contiguous()

        # Gather displaced state & fold into nearest survivor via scatter_add_
        disp_n = torch.gather(n_all, 1, disp_idx)  # [H_kv, n_disp] int32
        disp_abs = torch.gather(abs_all, 1, disp_idx)
        disp_k = torch.gather(K_all, 1, disp_idx.unsqueeze(-1).expand(H_kv, n_disp, d_h))

        if self._diag_merge_hook is not None:
            self._diag_merge_hook(disp_abs, torch.gather(surv_abs, 1, tgt), disp_n)

        # Exact integer mass conservation: surv_n += sum(disp_n)
        surv_n_new = surv_n.clone()
        surv_n_new.scatter_add_(1, tgt, disp_n)

        if not self.drop_phase_meta:
            assert spr_all is not None and r2_all is not None
            surv_spr = torch.gather(spr_all, 1, surv_idx).to(torch.int32)
            surv_r2 = torch.gather(r2_all, 1, surv_idx.unsqueeze(-1).expand(H_kv, n_keep, 4))
            disp_spr = torch.gather(spr_all, 1, disp_idx).to(torch.int32)
            disp_r2 = torch.gather(r2_all, 1, disp_idx.unsqueeze(-1).expand(H_kv, n_disp, 4))
            disp_e_band = _v2_band_k2(disp_k, 4)  # [H_kv, n_disp, 4]
            old_ghosts = (surv_n - 1).clamp(min=0).to(torch.float32)
            new_ghosts = (surv_n_new - 1).clamp(min=0).to(torch.float32)
            disp_sum_e = disp_e_band + (disp_n - 1).clamp(min=0).to(torch.float32).unsqueeze(-1) * disp_r2
            add_r2 = _ordered_band_scatter_sum(tgt, disp_idx, disp_sum_e, n_keep, tot_cand)
            tot_r2_sum = old_ghosts.unsqueeze(-1) * surv_r2 + add_r2
            new_r2: Optional[torch.Tensor] = torch.where(
                (new_ghosts > 0.0).unsqueeze(-1),
                tot_r2_sum / new_ghosts.clamp(min=1.0).unsqueeze(-1),
                torch.zeros_like(surv_r2),
            )
            tgt_abs = torch.gather(surv_abs, 1, tgt)
            gap = (disp_abs - tgt_abs).abs().to(torch.int32) + disp_spr
            surv_spr_new: Optional[torch.Tensor] = surv_spr.clone()
            surv_spr_new.scatter_reduce_(1, tgt, gap, reduce="amax", include_self=True)
        else:
            disp_e_band = torch.empty((H_kv, n_disp, 4), device=device, dtype=torch.float32)
            new_r2 = None
            surv_spr_new = None

        # Exact pre/post-compaction softplus+FW-matched online calibration of (kappa_h, beta_h) — strictly document-only!
        if self.is_calibrated and not self._doc_ended and q_cal_tilde is not None:
            surv_k = torch.gather(K_all, 1, surv_idx.unsqueeze(-1).expand(H_kv, n_keep, d_h))
            self._update_slot_calib_online(
                q_cal_tilde,
                surv_k,
                disp_k,
                surv_n,
                disp_n,
                surv_n_new,
                tgt,
                new_r2 if new_r2 is not None else torch.empty((H_kv, n_keep, 4), device=device, dtype=torch.float32),
                disp_e_band,
                surv_spr_new if surv_spr_new is not None else torch.empty((H_kv, n_keep), device=device, dtype=torch.int32),
                n_coh,
            )

        # Online count-weighted barycenter displacement recursion for CFv3 gated value residual (Blueprint §4.2):
        #   x_s = (n_s * r_s + sum_{j -> s} n_j * (v_j + r_j - v_s)) / n_s'
        x_s_val_res: Optional[torch.Tensor] = None
        if self.uses_value_res and self.v_res_cap > 0:
            R_all = torch.zeros((H_kv, tot_cand, d_h), device=device, dtype=torch.float32)
            if old_len > 0 and self.slot_v_res_bits is not None and self.slot_v_res_scale is not None:
                old_j = min(old_len, int(self.slot_v_res_scale.shape[1]))
                if old_j > 0:
                    r_dec = dequantize_sign1_rht(
                        self.slot_v_res_bits[:, :old_j, :],
                        self.slot_v_res_scale[:, :old_j],
                        layer_id=self.layer_idx,
                        stream=1,
                    )
                    valid_old_r = (n_all[:, :old_j] > 1) & (exp_all[:, :old_j] >= 0)
                    R_all[:, :old_j, :] = r_dec.masked_fill(~valid_old_r.unsqueeze(-1), 0.0)
            surv_v = torch.gather(V_all, 1, surv_idx.unsqueeze(-1).expand(H_kv, n_keep, d_h))
            surv_r = torch.gather(R_all, 1, surv_idx.unsqueeze(-1).expand(H_kv, n_keep, d_h))
            disp_v = torch.gather(V_all, 1, disp_idx.unsqueeze(-1).expand(H_kv, n_disp, d_h))
            disp_r = torch.gather(R_all, 1, disp_idx.unsqueeze(-1).expand(H_kv, n_disp, d_h))
            tgt_v = torch.gather(surv_v, 1, tgt.unsqueeze(-1).expand(H_kv, n_disp, d_h))
            num_r = surv_n.to(torch.float32).unsqueeze(-1) * surv_r
            disp_contrib = disp_n.to(torch.float32).unsqueeze(-1) * (disp_v + disp_r - tgt_v)
            num_r.scatter_add_(1, tgt.unsqueeze(-1).expand(H_kv, n_disp, d_h), disp_contrib)
            x_s_val_res = num_r / surv_n_new.clamp(min=1).to(torch.float32).unsqueeze(-1)
            valid_new_r = (surv_n_new > 1) & (surv_exp >= 0)
            x_s_val_res = x_s_val_res.masked_fill(~valid_new_r.unsqueeze(-1), 0.0)

        # Pack multi-member slots (n > 1) at the front [:_max_multi_slots] with ZERO CPU-GPU syncs!
        # When value residual bank is active, sort by descending slot_n (stable) so the highest-count
        # clusters occupy the residual-bearing prefix [:v_res_cap] without a pointer array (Blueprint §4.4).
        if self.uses_value_res and self.v_res_cap > 0:
            m_order = torch.argsort(surv_n_new, dim=-1, descending=True, stable=True)
        else:
            m_order = torch.argsort((surv_n_new > 1).to(torch.int8), dim=-1, descending=True)
        surv_idx_ordered = torch.gather(surv_idx, 1, m_order)
        surv_n_new = torch.gather(surv_n_new, 1, m_order)
        surv_tag = torch.gather(surv_tag, 1, m_order)
        if not self.drop_phase_meta and surv_spr_new is not None and new_r2 is not None:
            surv_spr_new = torch.gather(surv_spr_new, 1, m_order)
            new_r2 = torch.gather(new_r2, 1, m_order.unsqueeze(-1).expand(H_kv, n_keep, 4))
        surv_sc = torch.gather(surv_sc, 1, m_order)
        surv_exp = torch.gather(surv_exp, 1, m_order)
        if x_s_val_res is not None:
            j_act = min(n_keep, self.v_res_cap)
            if j_act > 0:
                x_ord = torch.gather(x_s_val_res, 1, m_order.unsqueeze(-1).expand(H_kv, n_keep, d_h))
                x_pref = x_ord[:, :j_act, :]
                self.slot_v_res_bits, self.slot_v_res_scale = quantize_sign1_rht(
                    x_pref, layer_id=self.layer_idx, stream=1
                )
            else:
                self.slot_v_res_bits = None
                self.slot_v_res_scale = None
        self._total_merges += int(n_disp)
        self._max_multi_slots = min(n_keep, self._total_merges)

        # Frozen real-token leaders: keep already-packed Q4 for old survivors, pack incoming once!
        if self.use_q4:
            assert mk_rht is not None and mv_rht is not None
            nk_q4, nk_sc = pack_lloyd4(mk_rht)
            nv_q4, nv_sc = pack_lloyd4(mv_rht)
            if old_len > 0:
                assert self.slot_k_q4 is not None and self.slot_k_scale is not None
                assert self.slot_v_q4 is not None and self.slot_v_scale is not None
                cand_kq = torch.cat([self.slot_k_q4, nk_q4], dim=1)
                cand_ks = torch.cat([self.slot_k_scale, nk_sc], dim=1)
                cand_vq = torch.cat([self.slot_v_q4, nv_q4], dim=1)
                cand_vs = torch.cat([self.slot_v_scale, nv_sc], dim=1)
            else:
                cand_kq, cand_ks, cand_vq, cand_vs = nk_q4, nk_sc, nv_q4, nv_sc
            gq = surv_idx_ordered.unsqueeze(-1).expand(H_kv, n_keep, half)
            self.slot_k_q4 = torch.gather(cand_kq, 1, gq).contiguous()
            self.slot_k_scale = torch.gather(cand_ks, 1, surv_idx_ordered).contiguous()
            self.slot_v_q4 = torch.gather(cand_vq, 1, gq).contiguous()
            self.slot_v_scale = torch.gather(cand_vs, 1, surv_idx_ordered).contiguous()
        else:
            if old_len > 0:
                assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
                cand_k = torch.cat([self.slot_k_bf16, mk_stored], dim=2)
                cand_v = torch.cat([self.slot_v_bf16, mv_stored], dim=2)
            else:
                cand_k, cand_v = mk_stored, mv_stored
            gb = surv_idx_ordered.unsqueeze(0).unsqueeze(-1).expand(1, H_kv, n_keep, d_h)
            self.slot_k_bf16 = torch.gather(cand_k, 2, gb).contiguous()
            self.slot_v_bf16 = torch.gather(cand_v, 2, gb).contiguous()

        self.slot_n = surv_n_new.contiguous()
        self.slot_pos_tag = surv_tag
        if not self.drop_phase_meta and surv_spr_new is not None and new_r2 is not None:
            self.slot_pos_spread = surv_spr_new.clamp(min=0, max=32767).to(torch.int16).contiguous()
            self.slot_r2_band = new_r2.clamp(min=0.0, max=65000.0).to(torch.float16).contiguous()
        else:
            self.slot_pos_spread = None
            self.slot_r2_band = None
        self.slot_score = surv_sc
        self.slot_exp = surv_exp
        if self.track_lineage_audit:
            if self._oracle_slot_members is None:
                if old_len > 0:
                    old_abs_l = old_abs.detach().cpu().tolist()
                    self._oracle_slot_members = [[{int(p)} for p in old_abs_l[h]] for h in range(H_kv)]
                else:
                    self._oracle_slot_members = [[] for _ in range(H_kv)]
            new_pos_seq = list(range(int(next_start), int(next_end)))
            surv_idx_l = surv_idx.detach().cpu().tolist()
            disp_idx_l = disp_idx.detach().cpu().tolist()
            tgt_l = tgt.detach().cpu().tolist()
            m_order_l = m_order.detach().cpu().tolist()
            for h in range(H_kv):
                cand_m: list[set[int]] = [set(s) for s in self._oracle_slot_members[h]] + [{p} for p in new_pos_seq]
                surv_m: list[set[int]] = [set(cand_m[int(idx)]) for idx in surv_idx_l[h]]
                for d_i, t_i in zip(disp_idx_l[h], tgt_l[h]):
                    surv_m[int(t_i)].update(cand_m[int(d_i)])
                self._oracle_slot_members[h] = [surv_m[int(ord_i)] for ord_i in m_order_l[h]]
        self.compactions += 1
        self.pages_folded += 1

    def flush_deferred_evict(self) -> None:
        """Called by ContextFoldingRunner right after Proxy-B2 surprisal updates _tape_surp_u8."""
        if self.active_local_len > self.base_win:
            self._evict_local_unified(self.base_win, q_cal_tilde=self._pending_q_cal, scaling=self._pending_scaling)
        self._pending_q_cal = None
        self._maybe_record_peak_live(force=True)

    def check_replay_needed(self, cand_positions: list[int]) -> tuple[list[int], bool]:
        """Filter replay positions preserving router priority order, enforce replay_max_tokens, and check atoms-win (n == 1 leaders!)."""
        local_start = self.committed_pos - self.active_local_len
        cap_r = min(self.replay_max_tokens, self.slot_cap) if self.replay_max_tokens > 0 else 0
        cand: list[int] = []
        seen_c: set[int] = set()
        for p_raw in cand_positions:
            pi = int(p_raw)
            if self.n_sink <= pi < local_start and pi not in seen_c:
                seen_c.add(pi)
                cand.append(pi)
                if len(cand) >= cap_r:
                    break
        if not cand:
            return [], False
        if self.slot_pos_tag is None or self.slot_n is None or self.active_slot_len == 0:
            return cand, True
        slot_abs = self._tag16_to_abs_pos(self.slot_pos_tag, self.committed_pos).detach().cpu().tolist()
        slot_n_l = self.slot_n.detach().cpu().tolist()
        for h in range(self.num_kv_heads):
            exact_h = {int(p) for p, n_v in zip(slot_abs[h], slot_n_l[h]) if int(n_v) == 1}
            if any(p not in exact_h for p in cand):
                return cand, True
        # Every requested position is ALREADY an exact n == 1 leader in EVERY head -> atoms-win!
        cand_t = self._pos_to_tag16(torch.tensor(cand, device=self.slot_pos_tag.device, dtype=torch.int64))
        is_hit = torch.isin(self.slot_pos_tag, cand_t) & (self.slot_n == 1)
        assert self.slot_exp is not None
        self.slot_exp = torch.where(is_hit & (self.slot_exp >= 0), (-1 - self.slot_exp).to(torch.int16), self.slot_exp)
        self._n_pinned_replay = len(cand)
        self._last_atoms_kept = len(cand)
        return cand, False

    @staticmethod
    def _plan_feasible_replay_candidates(
        raw_candidates: list[tuple[int, Optional[int]]],
        pinned_mask: list[bool],
        cur_n: int,
    ) -> tuple[list[tuple[int, Optional[int]]], set[int], int]:
        """Enforce exact pre-mutation victim feasibility (`A + P + 2S <= M_slot` and `k_swap <= cur_n - 1`).

        Walks `raw_candidates` in strict router priority order, accepting a prefix while enough
        unprotected non-victim slots exist to protect every accepted resident split source `l_sl`
        AND supply one distinct unprotected victim slot per accepted candidate (leaving >= 1
        non-victim survivor). Truncates excess lowest-priority candidates cleanly before mutation.
        """
        avail_unpinned = sum(1 for pr in pinned_mask if not pr)
        accepted: list[tuple[int, Optional[int]]] = []
        protected_sources: set[int] = set()
        n_truncated = 0

        for idx, (r_i, l_sl) in enumerate(raw_candidates):
            need_victims = len(accepted) + 1
            adds_prot = (l_sl is not None) and (not pinned_mask[l_sl]) and (l_sl not in protected_sources)
            next_prot = len(protected_sources) + (1 if adds_prot else 0)
            free_victims = avail_unpinned - next_prot
            if need_victims <= free_victims and need_victims <= (cur_n - 1):
                accepted.append((r_i, l_sl))
                if adds_prot and l_sl is not None:
                    protected_sources.add(l_sl)
            else:
                n_truncated = len(raw_candidates) - idx
                break

        return accepted, protected_sources, n_truncated

    @staticmethod
    def _find_exhaustive_replay_donor(
        d_entries: Sequence[Any],
        work_n: list[int],
        reserved_split: dict[int, int],
        victim_set: set[int],
    ) -> Optional[int]:
        """Exhaustive fallback over ALL non-victim slots with unreserved count >= 2 (ascending finite distance, lowest index tie-break)."""
        best_slot: Optional[int] = None
        best_dist = float("inf")
        if d_entries and isinstance(d_entries[0], tuple):
            pairs = d_entries
        else:
            pairs = list(enumerate(d_entries))
        for s_idx_raw, dist_raw in pairs:
            s_idx = int(s_idx_raw)
            dist_val = float(dist_raw)
            if not math.isfinite(dist_val):
                continue
            if s_idx in victim_set:
                continue
            if int(work_n[s_idx]) - int(reserved_split.get(s_idx, 0)) < 2:
                continue
            if dist_val < best_dist or (dist_val == best_dist and (best_slot is None or s_idx < best_slot)):
                best_dist = dist_val
                best_slot = s_idx
        return best_slot

    def apply_replay_kv(
        self,
        k_rec: torch.Tensor,         # [1, H_kv, R, d_h] UNROTATED native KV from replay forward
        v_rec: torch.Tensor,         # [1, H_kv, R, d_h] UNROTATED native KV from replay forward
        rec_pos_ids: torch.Tensor,   # [R] int64
        *,
        rec_priority: Optional[torch.Tensor] = None,
        priority_map: Optional[dict[int, int]] = None,
    ) -> None:
        """
        Transactional 1:1 pinned slot swap into the Unified Mass Store with:
          - Atoms-Win: never overwrite an already-resident n == 1 leader (full-context KV preserved!).
          - Router-priority ordering: carries explicit router rank (`rec_priority` or `priority_map`)
            separately from chronological capture order so feasibility truncation (`A + P + 2S <= M_slot`)
            always drops the LOWEST-priority routed spans first.
          - Explicit eligible-set victim & fold-target selection: victims are chosen strictly from
            unprotected indices (`eligible_idx`), fold targets and donors strictly from non-victim
            survivor indices (`surv_idx`), and non-finite price/distance plans abort cleanly before writing
            (zero `+inf` sentinel collision possible!).
          - Explicit per-head transaction abort boundary:
              * Pure singleton-hit batch (`len(raw_candidates) == 0`): commits Atoms-Win singleton pins.
              * Swap batch (`len(raw_candidates) > 0`): singleton pins (`slot_exp`) are staged inside the
                transaction and commit ONLY when >= 1 swap commits; if all swaps are infeasible/aborted
                (0 swaps committed), head state including `slot_exp` remains 100% bit-identical.
          - Exact donor reservation + exhaustive non-victim `n >= 2` fallback + unconditional post-commit
            count conservation assertion (`sum(slot_n) == expected`, `all(slot_n >= 1)`).
        """
        R = int(k_rec.shape[2])
        if R <= 0 or self.slot_cap <= 0:
            return
        device = k_rec.device
        H_kv, d_h = self.num_kv_heads, self.head_dim
        pos_list = [int(p) for p in rec_pos_ids.detach().to("cpu").tolist()]
        if len(pos_list) != R:
            return
        self._ensure_stats(device)

        k_rec_f32 = k_rec[0].to(torch.float32)
        v_rec_f32 = v_rec[0].to(torch.float32)
        if self.use_q4:
            rep_kq, rep_ks = quantize_rht4(k_rec_f32, layer_id=self.layer_idx, stream=0)
            rep_vq, rep_vs = quantize_rht4(v_rec_f32, layer_id=self.layer_idx, stream=1)
        else:
            rep_kq = rep_ks = rep_vq = rep_vs = None

        cur_n = self.active_slot_len
        if cur_n == 0 or self.slot_n is None or self.slot_pos_tag is None:
            return

        assert self.slot_score is not None and self.slot_exp is not None
        assert self.q_energy is not None and self.v_rms2 is not None
        has_phase_meta = (self.slot_pos_spread is not None) and (self.slot_r2_band is not None)

        # Pre-mutation ground-truth totals for unconditional conservation check!
        expected_sums_t = self.slot_n.to(torch.int64).sum(dim=-1).clone()
        assert bool((self.slot_n >= 1).all().item()), (
            f"Pre-replay invariant violated on layer {self.layer_idx}: found slot_n < 1"
        )

        slot_abs_l = self._tag16_to_abs_pos(self.slot_pos_tag, self.committed_pos).detach().cpu().tolist()
        slot_n_l = self.slot_n.detach().cpu().tolist()
        slot_exp_l = self.slot_exp.detach().cpu().tolist()
        slot_tag_l = self.slot_pos_tag.detach().cpu().tolist()
        slot_spr_l = self.slot_pos_spread.detach().cpu().tolist() if has_phase_meta and self.slot_pos_spread is not None else None
        slot_r2_cpu = (
            self.slot_r2_band.detach().to(torch.float32).cpu().clone()
            if has_phase_meta and self.slot_r2_band is not None
            else None
        )
        rec_tags_l = self._pos_to_tag16(rec_pos_ids).detach().cpu().tolist()
        n_coh = self._current_n_coh()

        if self.use_q4:
            assert self.slot_k_q4 is not None and self.slot_k_scale is not None
            assert self.slot_v_q4 is not None and self.slot_v_scale is not None
            K_slots_unrot = dequantize_rht4_unrotated(self.slot_k_q4, self.slot_k_scale, layer_id=self.layer_idx, stream=0)
            V_slots_unrot = dequantize_rht4_unrotated(self.slot_v_q4, self.slot_v_scale, layer_id=self.layer_idx, stream=1)
        else:
            assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
            K_slots_unrot = self.slot_k_bf16[0].to(torch.float32)
            V_slots_unrot = self.slot_v_bf16[0].to(torch.float32)

        U_slots = c2_build_joint_features(K_slots_unrot, V_slots_unrot, self.q_energy, self.v_rms2, n_coh, alpha_v=1.0, lambda_r=0.5)
        U_rep = c2_build_joint_features(k_rec_f32, v_rec_f32, self.q_energy, self.v_rms2, n_coh, alpha_v=1.0, lambda_r=0.5)
        d_self = self._pairwise_nearest_other(U_slots)
        v_e_all_cpu = _v2_band_k2(K_slots_unrot, 4).detach().cpu() if has_phase_meta else None

        # Precompute per-head base price in FP64 (overflow-free for all finite FP32 slot scores!)
        is_pin_all = self.slot_exp < 0
        exp_abs_all = torch.where(is_pin_all, (-1 - self.slot_exp), self.slot_exp).to(torch.float64).clamp(min=1.0)
        rho_all = self.slot_score.to(torch.float64) / exp_abs_all
        mean_r_all = rho_all.mean(dim=-1, keepdim=True).clamp(min=1e-6)
        base_price_all = (rho_all + mean_r_all) * self.slot_n.to(torch.float64) * d_self.to(torch.float64)

        # Order & deduplicate requested positions in strict router priority order (separate from capture order!)
        if rec_priority is not None:
            prio_vals = [float(x) for x in rec_priority.detach().to("cpu").tolist()]
            raw_order = sorted(range(R), key=lambda i: (prio_vals[i], i))
        elif priority_map is not None:
            default_base = len(priority_map)
            raw_order = sorted(range(R), key=lambda i: (priority_map.get(pos_list[i], default_base + i), i))
        else:
            raw_order = list(range(R))

        dedup_reqs: list[tuple[int, int]] = []
        seen_req_pos: set[int] = set()
        for r_i in raw_order:
            p = pos_list[r_i]
            if p not in seen_req_pos:
                seen_req_pos.add(p)
                dedup_reqs.append((r_i, p))

        shortlist_k = max(1, int(self._replay_shortlist_k))
        total_kept = 0
        pinned_counts_per_head: list[int] = []

        # Collect validated per-head commit plans BEFORE mutating any KV tensor!
        head_plans: list[dict[str, Any]] = []

        for h in range(H_kv):
            orig_sn = list(slot_n_l[h])
            orig_exp = list(slot_exp_l[h])
            orig_tag = list(slot_tag_l[h])
            orig_abs = list(slot_abs_l[h])
            orig_spr = list(slot_spr_l[h]) if slot_spr_l is not None else None
            orig_r2 = slot_r2_cpu[h].clone() if slot_r2_cpu is not None else None
            ve_h = v_e_all_cpu[h] if v_e_all_cpu is not None else None
            expected_total_h = sum(int(x) for x in orig_sn)

            # Prefer singleton (n == 1) over multi-member (n > 1) when duplicate tags exist after splitting!
            pos_to_single: dict[int, int] = {}
            pos_to_multi: dict[int, int] = {}
            for idx, p in enumerate(orig_abs):
                pi = int(p)
                if int(orig_sn[idx]) == 1:
                    if pi not in pos_to_single:
                        pos_to_single[pi] = idx
                else:
                    if pi not in pos_to_multi:
                        pos_to_multi[pi] = idx

            # Stage singleton pins inside transaction; commit only if pure singleton-hit batch OR >= 1 swap commits!
            staged_exp = list(orig_exp)
            raw_candidates: list[tuple[int, Optional[int]]] = []
            singleton_pins_h = 0
            for r_i, p in dedup_reqs:
                if p in pos_to_single:
                    sl = pos_to_single[p]
                    ev = int(staged_exp[sl])
                    if ev >= 0:
                        staged_exp[sl] = -1 - ev
                    singleton_pins_h += 1
                elif p in pos_to_multi:
                    raw_candidates.append((r_i, pos_to_multi[p]))
                else:
                    raw_candidates.append((r_i, None))

            # Explicit abort boundary Case 1: Pure singleton-hit batch (zero swap candidates requested)
            if not raw_candidates:
                if singleton_pins_h > 0:
                    slot_exp_l[h] = staged_exp
                    self._replay_singleton_pins += int(singleton_pins_h)
                    total_kept += int(singleton_pins_h)
                pinned_counts_per_head.append(singleton_pins_h)
                head_plans.append({"committed": False})
                continue

            pinned_mask = [e < 0 for e in staged_exp]
            accepted, protected_sources, n_trunc_h = self._plan_feasible_replay_candidates(
                raw_candidates, pinned_mask, cur_n
            )
            self._replay_truncated += int(n_trunc_h)

            # Explicit abort boundary Case 2: Every requested swap was infeasible (0 swaps can commit) ->
            # roll back staged singleton pins so `slot_exp` stays 100% bit-identical to `orig_exp`!
            if not accepted:
                slot_exp_l[h] = orig_exp
                pinned_counts_per_head.append(0)
                head_plans.append({"committed": False})
                continue

            # Dry-run transactional planning loop (retries cleanly if a candidate aborts on zero eligible donors)
            active_candidates = list(accepted)
            active_protected = set(protected_sources)
            aborts_h = 0
            committed_plan: Optional[dict[str, Any]] = None

            while active_candidates:
                k_swap = len(active_candidates)
                protected_l = [pinned_mask[i] or (i in active_protected) for i in range(cur_n)]
                eligible_idx = [i for i, pr in enumerate(protected_l) if not pr]
                avail_now = len(eligible_idx)
                assert avail_now >= k_swap and k_swap <= (cur_n - 1), (
                    f"Replay victim feasibility violated on layer {self.layer_idx} head {h}: "
                    f"k_swap={k_swap}, avail={avail_now}, cur_n={cur_n}"
                )

                # Select victims STRICTLY from explicit eligible index set (zero +inf sentinel collision!)
                eligible_t = torch.tensor(eligible_idx, device=device, dtype=torch.long)
                elig_prices = base_price_all[h, eligible_t]
                if not bool(torch.isfinite(elig_prices).all().item()):
                    aborts_h += len(active_candidates)
                    active_candidates = []
                    break
                elig_order = torch.argsort(elig_prices, dim=-1, descending=False, stable=True)
                victims = eligible_t[elig_order[:k_swap]]
                victims_l = [int(x) for x in victims.detach().cpu().tolist()]
                assert all(not protected_l[v] for v in victims_l), (
                    f"Protected slot selected as replay victim on layer {self.layer_idx} head {h}: {victims_l}"
                )
                victim_set = set(victims_l)

                # Select fold targets STRICTLY from explicit non-victim survivor index set!
                surv_idx = [i for i in range(cur_n) if i not in victim_set]
                assert len(surv_idx) >= 1, (
                    f"No non-victim survivor available on layer {self.layer_idx} head {h}"
                )
                surv_t = torch.tensor(surv_idx, device=device, dtype=torch.long)
                U_h = U_slots[h]  # [cur_n, d_feat]
                U_surv = U_h[surv_t]  # [n_surv, d_feat]
                U_surv2 = (U_surv * U_surv).sum(dim=-1)
                v_U = U_h[victims]
                D_vs_surv = (
                    (v_U * v_U).sum(dim=-1, keepdim=True) + U_surv2.unsqueeze(0) - 2.0 * (v_U @ U_surv.T)
                ).clamp(min=0.0)
                if not bool(torch.isfinite(D_vs_surv).all().item()):
                    aborts_h += len(active_candidates)
                    active_candidates = []
                    break
                v_tgts_rel = D_vs_surv.argmin(dim=-1).detach().cpu().tolist()
                v_tgts_l = [surv_idx[int(r)] for r in v_tgts_rel]
                assert all(t not in victim_set for t in v_tgts_l), (
                    f"Victim selected as fold target on layer {self.layer_idx} head {h}: {v_tgts_l}"
                )

                # Snapshot fresh scratch copies for dry-run
                work_n = list(orig_sn)
                work_exp = list(staged_exp)
                work_tag = list(orig_tag)
                work_spr = list(orig_spr) if orig_spr is not None else None
                work_r2 = orig_r2.clone() if orig_r2 is not None else None

                # 1. Dry-run victim folds into nearest non-victim survivors
                victim_folds: list[tuple[int, int]] = []
                for vi in range(k_swap):
                    vs = victims_l[vi]
                    ts = v_tgts_l[vi]
                    vn = int(work_n[vs])
                    if vn <= 0:
                        continue
                    tn_old = int(work_n[ts])
                    tn_new = tn_old + vn
                    if work_r2 is not None and ve_h is not None and work_spr is not None:
                        old_g = float(max(0, tn_old - 1))
                        new_g = float(max(1, tn_new - 1))
                        v_sum_e = ve_h[vs] + float(max(0, vn - 1)) * work_r2[vs]
                        work_r2[ts] = (
                            ((old_g * work_r2[ts] + v_sum_e) / new_g).clamp(min=0.0, max=65000.0).to(torch.float16).to(torch.float32)
                        )
                        gap = abs(int(orig_abs[vs]) - int(orig_abs[ts])) + int(work_spr[vs])
                        work_spr[ts] = min(32767, max(int(work_spr[ts]), gap))
                    work_n[ts] = tn_new
                    work_n[vs] = 0
                    victim_folds.append((vs, ts))

                # 2. Reserve 1 count on every accepted resident split source so earlier absent targets cannot starve it
                reserved_split: dict[int, int] = {}
                for _, l_sl in active_candidates:
                    if l_sl is not None:
                        reserved_split[l_sl] = reserved_split.get(l_sl, 0) + 1

                # Compute exact distances from all absent candidates STRICTLY to non-victim survivors (`surv_t`)!
                nl_positions: list[tuple[int, int]] = [
                    (vi, r_i) for vi, (r_i, l_sl) in enumerate(active_candidates) if l_sl is None
                ]
                nl_shortlist: dict[int, list[int]] = {}
                nl_all_dists: dict[int, list[tuple[int, float]]] = {}
                nonfinite_nl = False
                if nl_positions:
                    nl_ri_t = torch.tensor([ri for _, ri in nl_positions], device=device, dtype=torch.long)
                    U_rh = U_rep[h, nl_ri_t]  # [n_nl, d_feat]
                    U_rh2 = (U_rh * U_rh).sum(dim=-1, keepdim=True)
                    D_nl_surv = (U_rh2 + U_surv2.unsqueeze(0) - 2.0 * (U_rh @ U_surv.T)).clamp(min=0.0)
                    if not bool(torch.isfinite(D_nl_surv).all().item()):
                        nonfinite_nl = True
                    else:
                        k_short = min(shortlist_k, len(surv_idx))
                        short_rel = torch.argsort(D_nl_surv, dim=-1, descending=False, stable=True)[:, :k_short].detach().cpu().tolist()
                        d_nl_cpu = D_nl_surv.detach().cpu().tolist()
                        for (vi, _), s_rel_row, d_row in zip(nl_positions, short_rel, d_nl_cpu):
                            nl_shortlist[vi] = [surv_idx[int(x)] for x in s_rel_row]
                            nl_all_dists[vi] = [(surv_idx[j], float(dv)) for j, dv in enumerate(d_row)]

                if nonfinite_nl:
                    aborts_h += len(active_candidates)
                    active_candidates = []
                    break

                dst_leader_vs: list[int] = []
                src_leader_sl: list[int] = []
                dst_rep_vs: list[int] = []
                src_rep_ri: list[int] = []
                swap_records: list[dict[str, Any]] = []
                exhaustive_fb_h = 0
                aborted_indices: set[int] = set()

                for vi, (r_i, leader_sl) in enumerate(active_candidates):
                    vs = victims_l[vi]
                    target_pos = int(pos_list[r_i])
                    if leader_sl is not None:
                        reserved_split[leader_sl] = max(0, reserved_split.get(leader_sl, 0) - 1)
                        if int(work_n[leader_sl]) >= 2:
                            r2_before = work_r2[leader_sl].tolist() if work_r2 is not None else None
                            work_n[leader_sl] -= 1
                            r2_after = work_r2[leader_sl].tolist() if work_r2 is not None else None
                            dst_leader_vs.append(vs)
                            src_leader_sl.append(leader_sl)
                            swap_records.append(
                                {
                                    "mode": "split",
                                    "target_pos": target_pos,
                                    "victim_slot": vs,
                                    "donor_slot": leader_sl,
                                    "donor_n_after": int(work_n[leader_sl]),
                                    "used_exhaustive_fallback": False,
                                    "donor_r2_before": r2_before,
                                    "donor_r2_after": r2_after,
                                }
                            )
                        else:
                            aborted_indices.add(vi)
                            continue
                    else:
                        chosen_donor: Optional[int] = None
                        used_fb = False
                        for cand_s in nl_shortlist.get(vi, ()):
                            if cand_s not in victim_set and (int(work_n[cand_s]) - int(reserved_split.get(cand_s, 0)) >= 2):
                                chosen_donor = cand_s
                                break
                        if chosen_donor is None:
                            chosen_donor = self._find_exhaustive_replay_donor(
                                nl_all_dists.get(vi, []), work_n, reserved_split, victim_set
                            )
                            if chosen_donor is not None:
                                used_fb = True
                                exhaustive_fb_h += 1
                        if chosen_donor is None:
                            aborted_indices.add(vi)
                            continue

                        r2_before = work_r2[chosen_donor].tolist() if work_r2 is not None else None
                        work_n[chosen_donor] -= 1
                        r2_after = work_r2[chosen_donor].tolist() if work_r2 is not None else None
                        dst_rep_vs.append(vs)
                        src_rep_ri.append(r_i)
                        swap_records.append(
                            {
                                "mode": "absent",
                                "target_pos": target_pos,
                                "victim_slot": vs,
                                "donor_slot": chosen_donor,
                                "donor_n_after": int(work_n[chosen_donor]),
                                "used_exhaustive_fallback": used_fb,
                                "donor_r2_before": r2_before,
                                "donor_r2_after": r2_after,
                            }
                        )

                    work_n[vs] = 1
                    work_tag[vs] = int(rec_tags_l[r_i])
                    if work_spr is not None and work_r2 is not None:
                        work_spr[vs] = 0
                        work_r2[vs].zero_()
                    work_exp[vs] = -1  # pinned!

                if aborted_indices:
                    aborts_h += len(aborted_indices)
                    active_candidates = [c for idx_c, c in enumerate(active_candidates) if idx_c not in aborted_indices]
                    active_protected = {
                        l_sl for _, l_sl in active_candidates if l_sl is not None and not pinned_mask[l_sl]
                    }
                    continue

                # Unconditional pre-commit count conservation assertion on dry-run!
                assert all(int(x) >= 1 for x in work_n), (
                    f"Replay invariant violated on layer {self.layer_idx} head {h}: non-positive slot_n in dry-run"
                )
                assert sum(int(x) for x in work_n) == expected_total_h, (
                    f"Replay count conservation violated on layer {self.layer_idx} head {h}: "
                    f"expected={expected_total_h}, actual={sum(int(x) for x in work_n)}"
                )

                committed_plan = {
                    "committed": True,
                    "work_n": work_n,
                    "work_exp": work_exp,
                    "work_tag": work_tag,
                    "work_spr": work_spr,
                    "work_r2": work_r2,
                    "victims": victims,
                    "victim_folds": victim_folds,
                    "dst_leader_vs": dst_leader_vs,
                    "src_leader_sl": src_leader_sl,
                    "dst_rep_vs": dst_rep_vs,
                    "src_rep_ri": src_rep_ri,
                    "swap_records": swap_records,
                    "exhaustive_fb": exhaustive_fb_h,
                }
                break

            self._replay_aborts += int(aborts_h)
            if committed_plan is None:
                # Explicit abort boundary Case 3: Every swap aborted (0 swaps committed) ->
                # roll back ALL staged pin mutations so `slot_exp` remains 100% bit-identical to `orig_exp`!
                slot_exp_l[h] = orig_exp
                pinned_counts_per_head.append(0)
                head_plans.append({"committed": False})
                continue

            slot_n_l[h] = committed_plan["work_n"]
            slot_exp_l[h] = committed_plan["work_exp"]
            slot_tag_l[h] = committed_plan["work_tag"]
            if slot_spr_l is not None and committed_plan["work_spr"] is not None:
                slot_spr_l[h] = committed_plan["work_spr"]
            if slot_r2_cpu is not None and committed_plan["work_r2"] is not None:
                slot_r2_cpu[h].copy_(committed_plan["work_r2"])

            n_splits_h = len(committed_plan["dst_leader_vs"])
            n_absent_h = len(committed_plan["dst_rep_vs"])
            self._replay_singleton_pins += int(singleton_pins_h)
            total_kept += int(singleton_pins_h) + n_splits_h
            self._replay_swaps_committed += n_splits_h + n_absent_h
            self._replay_splits_committed += n_splits_h
            self._replay_absent_committed += n_absent_h
            self._replay_exhaustive_fallbacks += int(committed_plan["exhaustive_fb"])
            pinned_counts_per_head.append(singleton_pins_h + n_splits_h + n_absent_h)
            head_plans.append(committed_plan)

        # Atomic commit of all validated KV scatters and metadata uploads!
        for h, plan in enumerate(head_plans):
            if not plan.get("committed", False):
                continue
            dst_leader_vs = plan["dst_leader_vs"]
            src_leader_sl = plan["src_leader_sl"]
            dst_rep_vs = plan["dst_rep_vs"]
            src_rep_ri = plan["src_rep_ri"]

            if dst_leader_vs:
                dst_lt = torch.tensor(dst_leader_vs, device=device, dtype=torch.long)
                src_lt = torch.tensor(src_leader_sl, device=device, dtype=torch.long)
                if self.use_q4:
                    assert self.slot_k_q4 is not None and self.slot_k_scale is not None
                    assert self.slot_v_q4 is not None and self.slot_v_scale is not None
                    self.slot_k_q4[h, dst_lt] = self.slot_k_q4[h, src_lt]
                    self.slot_k_scale[h, dst_lt] = self.slot_k_scale[h, src_lt]
                    self.slot_v_q4[h, dst_lt] = self.slot_v_q4[h, src_lt]
                    self.slot_v_scale[h, dst_lt] = self.slot_v_scale[h, src_lt]
                else:
                    assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
                    self.slot_k_bf16[0, h, dst_lt] = self.slot_k_bf16[0, h, src_lt]
                    self.slot_v_bf16[0, h, dst_lt] = self.slot_v_bf16[0, h, src_lt]

            if dst_rep_vs:
                dst_rt = torch.tensor(dst_rep_vs, device=device, dtype=torch.long)
                src_rt = torch.tensor(src_rep_ri, device=device, dtype=torch.long)
                if self.use_q4:
                    assert self.slot_k_q4 is not None and self.slot_k_scale is not None
                    assert self.slot_v_q4 is not None and self.slot_v_scale is not None
                    assert rep_kq is not None and rep_ks is not None and rep_vq is not None and rep_vs is not None
                    self.slot_k_q4[h, dst_rt] = rep_kq[h, src_rt]
                    self.slot_k_scale[h, dst_rt] = rep_ks[h, src_rt]
                    self.slot_v_q4[h, dst_rt] = rep_vq[h, src_rt]
                    self.slot_v_scale[h, dst_rt] = rep_vs[h, src_rt]
                else:
                    assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
                    self.slot_k_bf16[0, h, dst_rt] = k_rec[0, h, src_rt].to(self.kv_dtype)
                    self.slot_v_bf16[0, h, dst_rt] = v_rec[0, h, src_rt].to(self.kv_dtype)

            self.slot_score[h, plan["victims"]] = 0.0

            # Atomically clear value residuals on EVERY replay-touched slot (inserted singletons,
            # fold targets, split sources, debited donors) within the validated transaction (Blueprint §4.6).
            if self.slot_v_res_bits is not None and self.slot_v_res_scale is not None:
                j_cur = int(self.slot_v_res_scale.shape[1])
                if j_cur > 0:
                    touched_set: set[int] = set(int(x) for x in plan["victims"].detach().cpu().tolist())
                    for _vs, _ts in plan["victim_folds"]:
                        touched_set.add(int(_vs))
                        touched_set.add(int(_ts))
                    for _sl in src_leader_sl:
                        touched_set.add(int(_sl))
                    for _rec in plan["swap_records"]:
                        touched_set.add(int(_rec["victim_slot"]))
                        touched_set.add(int(_rec["donor_slot"]))
                    touched_in_bank = sorted(s for s in touched_set if 0 <= s < j_cur)
                    if touched_in_bank:
                        t_idx = torch.tensor(touched_in_bank, device=device, dtype=torch.long)
                        self.slot_v_res_bits[h, t_idx] = 0
                        self.slot_v_res_scale[h, t_idx] = 0.0
                        self._cf3_res_invalidations += len(touched_in_bank)

            # Post-commit oracle lineage update & true donor-vs-oracle mismatch measurement!
            if self.track_lineage_audit:
                if self._oracle_slot_members is None:
                    self._oracle_slot_members = [[{int(p)} for p in slot_abs_l[hh]] for hh in range(H_kv)]
                members_h = self._oracle_slot_members[h]
                for vs, ts in plan["victim_folds"]:
                    members_h[ts].update(members_h[vs])
                    members_h[vs] = set()
                for rec in plan["swap_records"]:
                    t_pos = int(rec["target_pos"])
                    d_sl = int(rec["donor_slot"])
                    v_sl = int(rec["victim_slot"])
                    oracle_sl: Optional[int] = None
                    for s_i, m_set in enumerate(members_h):
                        if t_pos in m_set:
                            oracle_sl = s_i
                            break
                    donor_match = (oracle_sl == d_sl)
                    if oracle_sl is not None and t_pos in members_h[oracle_sl]:
                        members_h[oracle_sl].discard(t_pos)
                    members_h[v_sl] = {t_pos}
                    self._lineage_audit_events.append(
                        {
                            "layer": int(self.layer_idx),
                            "head": int(h),
                            "mode": rec["mode"],
                            "target_pos": t_pos,
                            "victim_slot": v_sl,
                            "donor_slot": d_sl,
                            "oracle_donor_slot": oracle_sl,
                            "donor_match": bool(donor_match),
                            "donor_n_after": int(rec["donor_n_after"]),
                            "used_exhaustive_fallback": bool(rec["used_exhaustive_fallback"]),
                            "donor_r2_before": rec["donor_r2_before"],
                            "donor_r2_after": rec["donor_r2_after"],
                        }
                    )

        # Single batched metadata upload per layer + unconditional post-commit conservation assertion!
        self.slot_n.copy_(torch.tensor(slot_n_l, device=device, dtype=self.slot_n.dtype))
        self.slot_pos_tag.copy_(torch.tensor(slot_tag_l, device=device, dtype=self.slot_pos_tag.dtype))
        self.slot_exp.copy_(torch.tensor(slot_exp_l, device=device, dtype=self.slot_exp.dtype))
        if has_phase_meta and self.slot_pos_spread is not None and self.slot_r2_band is not None and slot_spr_l is not None and slot_r2_cpu is not None:
            self.slot_pos_spread.copy_(torch.tensor(slot_spr_l, device=device, dtype=self.slot_pos_spread.dtype))
            self.slot_r2_band.copy_(slot_r2_cpu.to(device=device, dtype=self.slot_r2_band.dtype))

        post_sums_t = self.slot_n.to(torch.int64).sum(dim=-1)
        assert torch.equal(post_sums_t, expected_sums_t), (
            f"Post-commit replay count conservation failed on layer {self.layer_idx}: "
            f"before={expected_sums_t.tolist()}, after={post_sums_t.tolist()}"
        )
        assert bool((self.slot_n >= 1).all().item()), (
            f"Post-commit replay non-positive slot_n on layer {self.layer_idx}"
        )

        self._n_pinned_replay = max(pinned_counts_per_head) if pinned_counts_per_head else 0
        self._last_atoms_kept = total_kept // max(1, H_kv)
        # After replay victim swaps, multi-member slots may sit anywhere in [0..cur_n)
        self._max_multi_slots = cur_n
        self._maybe_record_peak_live(force=True)

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        pos_ids: Optional[torch.Tensor] = None,
        valid_rec_mask: Optional[torch.Tensor] = None,
        priority_map: Optional[dict[int, int]] = None,
    ) -> torch.Tensor:
        """Supports both single-span and batched multi-span causal replay forward (unrotating sinks on Q4 layers)."""
        B_sp, _, q_len, _ = q_rope.shape
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            if self.use_q4:
                sk0 = rht_inverse(self.sink_k, layer_id=self.layer_idx, stream=0).to(q_rope.dtype)
                sv0 = rht_inverse(self.sink_v, layer_id=self.layer_idx, stream=1).to(v.dtype)
            else:
                sk0, sv0 = self.sink_k, self.sink_v
            sk = sk0.expand(B_sp, -1, -1, -1) if B_sp > 1 else sk0
            sv = sv0.expand(B_sp, -1, -1, -1) if B_sp > 1 else sv0
            k_ctx = torch.cat([sk, k_rope], dim=2)
            v_ctx = torch.cat([sv, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        if valid_rec_mask is not None and pos_ids is not None:
            k_flat = k_rope.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            v_flat = v.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            p_flat = pos_ids[valid_rec_mask]
            k_rec = k_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            v_rec = v_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            if priority_map is not None:
                self.apply_replay_kv(k_rec, v_rec, p_flat, priority_map=priority_map)
            else:
                self.apply_replay_kv(k_rec, v_rec, p_flat)
        else:
            k_rec = _compact(k_rope[:1, :, warm_len:, :].detach())
            v_rec = _compact(v[:1, :, warm_len:, :].detach())
            if pos_ids is not None:
                p_1d = pos_ids[0, warm_len:] if pos_ids.ndim == 2 else pos_ids[warm_len:]
                if priority_map is not None:
                    self.apply_replay_kv(k_rec, v_rec, p_1d, priority_map=priority_map)
                else:
                    self.apply_replay_kv(k_rec, v_rec, p_1d)
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_len = int(q_rope.shape[2])
        device = q_rope.device
        H_kv, H_q, d_h = self.num_kv_heads, self.num_q_heads, self.head_dim
        G = H_q // H_kv
        orig_dtype = q_rope.dtype
        if inv_freq is not None:
            self._last_inv_freq = inv_freq

        self._ensure_stats(device)
        sink_cur = self.active_sink_len
        loc_cur = self.active_local_len
        slot_cur = self.active_slot_len

        # Store sinks and hot window in rotated RHT domain on use_q4 layers for SINGLE rotated-domain GEMM!
        if self.use_q4:
            k_store = rht_forward(k_rope, layer_id=self.layer_idx, stream=0).to(self.kv_dtype)
            v_store = rht_forward(v, layer_id=self.layer_idx, stream=1).to(self.kv_dtype)
        else:
            k_store = k_rope.to(self.kv_dtype)
            v_store = v.to(self.kv_dtype)

        take_sink = min(q_len, max(0, self.n_sink - sink_cur))
        if take_sink > 0:
            sk, sv = _compact(k_store[:, :, :take_sink, :]), _compact(v_store[:, :, :take_sink, :])
            if self.sink_k is None:
                self.sink_k, self.sink_v = sk, sv
            else:
                assert self.sink_v is not None
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)
        if take_sink < q_len:
            loc_add = q_len - take_sink
            lk, lv = _compact(k_store[:, :, take_sink:, :]), _compact(v_store[:, :, take_sink:, :])
            zs = torch.zeros((H_kv, loc_add), device=device, dtype=torch.float32)
            ze = torch.zeros((H_kv, loc_add), device=device, dtype=torch.int16)
            if self.local_k is None:
                self.local_k, self.local_v, self.local_score, self.local_exp = lk, lv, zs, ze
            else:
                assert self.local_v is not None and self.local_score is not None and self.local_exp is not None
                self.local_k = torch.cat([self.local_k, lk], dim=2)
                self.local_v = torch.cat([self.local_v, lv], dim=2)
                self.local_score = torch.cat([self.local_score, zs], dim=1)
                self.local_exp = torch.cat([self.local_exp, ze], dim=1)

        sink_now = self.active_sink_len
        loc_now = self.active_local_len
        self.committed_pos += q_len
        tot_exact = sink_now + slot_cur + loc_now
        if tot_exact > self.peak_kv_tokens:
            self.peak_kv_tokens = tot_exact

        # Assemble SINGLE rotated-domain (or L0 BF16) KV matrix: [sinks, unified_slots, local]
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        off = 0
        if self.sink_k is not None and sink_now > 0:
            assert self.sink_v is not None
            k_parts.append(self.sink_k[0].to(torch.float32))
            v_parts.append(self.sink_v[0].to(torch.float32))
            off += sink_now
        slot_off = off
        slot_k_f32: Optional[torch.Tensor] = None
        v_res_decoded: Optional[torch.Tensor] = None
        v_res_len = 0
        if slot_cur > 0:
            if self.use_q4:
                assert self.slot_k_q4 is not None and self.slot_k_scale is not None
                assert self.slot_v_q4 is not None and self.slot_v_scale is not None
                slot_k_f32 = unpack_lloyd4(self.slot_k_q4, self.slot_k_scale, dtype=torch.float32)
                slot_v_f32 = unpack_lloyd4(self.slot_v_q4, self.slot_v_scale, dtype=torch.float32)
            else:
                assert self.slot_k_bf16 is not None and self.slot_v_bf16 is not None
                slot_k_f32 = self.slot_k_bf16[0].to(torch.float32)
                slot_v_f32 = self.slot_v_bf16[0].to(torch.float32)
            if (
                self.uses_value_res
                and self.slot_v_res_bits is not None
                and self.slot_v_res_scale is not None
                and self.slot_n is not None
                and self.slot_exp is not None
            ):
                v_res_len = min(slot_cur, int(self.slot_v_res_scale.shape[1]))
                if v_res_len > 0:
                    if self.use_q4:
                        r_dec = unpack_sign1_rht(
                            self.slot_v_res_bits[:, :v_res_len, :],
                            self.slot_v_res_scale[:, :v_res_len],
                            dtype=torch.float32,
                        )
                    else:
                        r_dec = dequantize_sign1_rht(
                            self.slot_v_res_bits[:, :v_res_len, :],
                            self.slot_v_res_scale[:, :v_res_len],
                            layer_id=self.layer_idx,
                            stream=1,
                        )
                    valid_r = (self.slot_n[:, :v_res_len] > 1) & (self.slot_exp[:, :v_res_len] >= 0)
                    v_res_decoded = r_dec.masked_fill(~valid_r.unsqueeze(-1), 0.0)
                    slot_v_f32 = slot_v_f32.clone()
                    slot_v_f32[:, :v_res_len, :].add_(v_res_decoded)
            k_parts.append(slot_k_f32)
            v_parts.append(slot_v_f32)
            off += slot_cur
        loc_off = off
        if self.local_k is not None and loc_now > 0:
            assert self.local_v is not None
            k_parts.append(self.local_k[0].to(torch.float32))
            v_parts.append(self.local_v[0].to(torch.float32))
            off += loc_now

        K_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=1)  # [H_kv, C_all, d_h]
        V_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=1)
        C_all = int(K_all.shape[1])
        past_all = C_all - q_len
        K_all_t = K_all.transpose(1, 2)

        q_g = q_rope[0].view(H_kv, G, q_len, d_h).to(torch.float32)
        if not is_decode and self.q_energy is not None:
            q2_mean = (q_g * q_g).mean(dim=(1, 2)).clamp(min=1e-8)
            self.q_energy.mul_(0.90).add_(0.10 * q2_mean)

        # Hoist query RHT ONCE per layer!
        q_work = rht_forward(q_g, layer_id=self.layer_idx, stream=0) if self.use_q4 else q_g

        # Precompute static per-slot one-plus-ghosts quantities ONLY on multi-member prefix [:m_lim]!
        m_lim = min(slot_cur, self._max_multi_slots) if (slot_cur > 0 and self.compactions > 0) else 0
        has_ghosts = (
            (not self.is_logn_only)
            and m_lim > 0
            and self.slot_n is not None
            and self.slot_r2_band is not None
            and self.slot_pos_spread is not None
            and self.plane_shape is not None
            and slot_k_f32 is not None
        )
        is_multi_mask: Optional[torch.Tensor] = None
        log_n_bias: Optional[torch.Tensor] = None
        q_inc_all: Optional[torch.Tensor] = None
        q_inc_work_all: Optional[torch.Tensor] = None
        slot_k_multi_t: Optional[torch.Tensor] = None
        r2_band_f32: Optional[torch.Tensor] = None
        incoh_gate: Optional[torch.Tensor] = None
        m_ghosts: Optional[torch.Tensor] = None
        log_nm1: Optional[torch.Tensor] = None
        if (self.is_logn_only or self.is_countonly) and m_lim > 0 and self.slot_n is not None:
            is_multi_mask = self.slot_n[:, :m_lim] > 1
            n_clamped = self.slot_n[:, :m_lim].clamp(min=1).to(torch.float32)[:, None, None, :]
            if self.is_countonly:
                beta_val_c = (
                    self.beta_h[:, None, None, None]
                    if (self.is_calibrated and self.beta_h is not None)
                    else torch.zeros((H_kv, 1, 1, 1), device=device, dtype=torch.float32)
                )
                log_nm1_c = torch.log((self.slot_n[:, :m_lim] - 1).clamp(min=1).to(torch.float32))[:, None, None, :]
                sp_bias = F.softplus((log_nm1_c + beta_val_c).clamp(min=-40.0, max=40.0))
                # Mathematically softplus(log(n-1) + 0) == log(n); using torch.where guarantees
                # 0-ULP FP32 bitwise equality with cf2_c2c_logn_only whenever beta_h == 0!
                log_n_bias = torch.where(beta_val_c == 0.0, torch.log(n_clamped), sp_bias)
            else:
                log_n_bias = torch.log(n_clamped)
            log_n_bias = log_n_bias.masked_fill(~is_multi_mask[:, None, None, :], 0.0)
        elif has_ghosts:
            assert self.slot_n is not None and self.slot_r2_band is not None and self.slot_pos_spread is not None
            assert self.plane_shape is not None and slot_k_f32 is not None
            n_coh = self._current_n_coh()
            half = d_h // 2
            split = max(0, half - n_coh)
            if split > 0:
                q_inc_all = torch.zeros_like(q_g)
                q_inc_all[..., :split] = q_g[..., :split]
                q_inc_all[..., half : half + split] = q_g[..., half : half + split]
                q_inc_all.mul_(float(scaling))
                q_inc_work_all = rht_forward(q_inc_all, layer_id=self.layer_idx, stream=0) if self.use_q4 else q_inc_all
                slot_k_multi_t = slot_k_f32[:, :m_lim, :].transpose(1, 2)
            r2_band_f32 = self.slot_r2_band[:, :m_lim, :].to(torch.float32)
            omega_ref = self._omega_hi_ref(n_coh)
            spr_f = self.slot_pos_spread[:, :m_lim].to(torch.float32)
            incoh_gate = (1.0 - torch.exp(-0.5 * ((omega_ref * spr_f) ** 2).clamp(max=80.0)))[:, None, None, :]
            n_f = self.slot_n[:, :m_lim].to(torch.float32)
            is_multi_mask = self.slot_n[:, :m_lim] > 1
            m_ghosts = (n_f - 1.0).clamp(min=1.0)[:, None, None, :]
            log_nm1 = torch.log(m_ghosts)

        # SINGLE rotated-domain GEMM attention over [sinks, unified_slots, local]!
        # Tile q_tile = 128 so intermediate logits/ghosts stay hot in L2/L3 cache!
        mass_all = torch.zeros((H_kv, C_all), device=device, dtype=torch.float32)
        out_chunks = []
        fold_share_acc_t: Optional[torch.Tensor] = None
        q_tile = 128
        inv_g = 1.0 / float(G)
        k_idx_all = torch.arange(C_all, device=device) if q_len > 1 else None
        kappa_val: Any = (self.kappa_h[:, None, None, None] if (self.is_calibrated and self.kappa_h is not None) else 1.0)
        beta_val: Any = (self.beta_h[:, None, None, None] if (self.is_calibrated and self.beta_h is not None) else 0.0)
        tau_cap_f = float(self.cfg.tau_cap)

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_work[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)

            logits = torch.bmm(q_blk, K_all_t).view(H_kv, G, qt, C_all)
            logits.mul_(float(scaling))

            if log_n_bias is not None:
                logits[:, :, :, slot_off : slot_off + m_lim].add_(log_n_bias)
            elif has_ghosts and is_multi_mask is not None and r2_band_f32 is not None and incoh_gate is not None and log_nm1 is not None and m_ghosts is not None and self.plane_shape is not None:
                if q_inc_all is not None:
                    q_inc_unrot_blk = q_inc_all[:, :, q0:q1, :]
                    psi_raw, hoeff = c2_bessel_psi_4band(q_inc_unrot_blk, r2_band_f32, self.plane_shape, r_is_r2=True)
                    psi = torch.minimum(psi_raw.mul_(incoh_gate).mul_(kappa_val), hoeff).clamp_(min=0.0, max=tau_cap_f)
                    psi = c2_quenched_fw_cumulant(psi, m_ghosts)
                else:
                    psi = torch.zeros((H_kv, G, qt, m_lim), device=device, dtype=torch.float32)
                if q_inc_work_all is not None and slot_k_multi_t is not None:
                    q_inc_blk = q_inc_work_all[:, :, q0:q1, :].reshape(H_kv, G * qt, d_h)
                    q_inc_dot = torch.bmm(q_inc_blk, slot_k_multi_t).view(H_kv, G, qt, m_lim)
                    ghost_arg = psi.add_(log_nm1).add_(beta_val).sub_(q_inc_dot.mul_(incoh_gate)).clamp_(min=-40.0, max=40.0)
                else:
                    ghost_arg = psi.add_(log_nm1).add_(beta_val).clamp_(min=-40.0, max=40.0)
                bias_blk = F.softplus(ghost_arg)
                bias_blk.masked_fill_(~is_multi_mask[:, None, None, :], 0.0)
                logits[:, :, :, slot_off : slot_off + m_lim].add_(bias_blk)

            if q_len > 1 and k_idx_all is not None:
                q_idx = torch.arange(q0, q1, device=device) + past_all
                logits.masked_fill_((k_idx_all[None, :] > q_idx[:, None])[None, None, :, :], float("-inf"))

            mx = logits.max(dim=-1).values
            logits.sub_(mx.unsqueeze(-1)).exp_()
            den = logits.sum(dim=-1).clamp_(min=1e-30)
            logits.div_(den.unsqueeze(-1))
            probs = logits
            acc = torch.bmm(probs.reshape(H_kv, G * qt, C_all), V_all).view(H_kv, G, qt, d_h)
            if v_res_decoded is not None and v_res_len > 0:
                # Exact gated readout without [Q, M, d] allocation (Blueprint §4.6):
                #   o_hat = Q(V + R) - sum_{i: Q_i >= tau} Q_i * r_i
                p_res = probs[:, :, :, slot_off : slot_off + v_res_len]
                sharp_p = torch.where(p_res >= self.v_res_gate_tau, p_res, torch.zeros_like(p_res))
                acc = acc - torch.bmm(sharp_p.reshape(H_kv, G * qt, v_res_len), v_res_decoded).view(H_kv, G, qt, d_h)

            mass_all.add_(probs.sum(dim=(1, 2)), alpha=inv_g)
            if is_multi_mask is not None:
                p_slots = probs[:, :, :, slot_off : slot_off + m_lim]
                f_term = (p_slots * is_multi_mask[:, None, None, :].to(torch.float32)).sum(dim=-1).mean() * float(qt)
                fold_share_acc_t = f_term if fold_share_acc_t is None else (fold_share_acc_t + f_term)

            out_chunks.append(acc)

        if fold_share_acc_t is not None:
            # Keep zero hot-path host syncs; flushed by `flush_fold_weight_accumulator()` at strict byte checks!
            if self.fold_weight_sum_t is None:
                self.fold_weight_sum_t = fold_share_acc_t
            else:
                self.fold_weight_sum_t = self.fold_weight_sum_t + fold_share_acc_t
            self.fold_weight_steps += q_len

        if slot_cur > 0 and self.slot_score is not None and self.slot_exp is not None:
            self.slot_score.add_(mass_all[:, slot_off : slot_off + slot_cur])
            is_pin = self.slot_exp < 0
            e_abs = torch.where(is_pin, (-1 - self.slot_exp), self.slot_exp).to(torch.int32)
            e_next = (e_abs + q_len).clamp(max=32766).to(torch.int16)
            self.slot_exp.copy_(torch.where(is_pin, (-1 - e_next).to(torch.int16), e_next))

        if loc_now > 0 and self.local_score is not None and self.local_exp is not None:
            self.local_score.add_(mass_all[:, loc_off : loc_off + loc_now])
            if loc_cur > 0:
                self.local_exp[:, :loc_cur] = (
                    (self.local_exp[:, :loc_cur].to(torch.int32) + q_len).clamp(max=32766).to(torch.int16)
                )
            if loc_now > loc_cur:
                loc_new = loc_now - loc_cur
                exp_add = (
                    torch.arange(loc_new, 0, -1, device=device, dtype=torch.int32)
                    .clamp(max=32766)
                    .to(torch.int16)
                    .unsqueeze(0)
                )
                self.local_exp[:, loc_cur:] = (
                    (self.local_exp[:, loc_cur:].to(torch.int32) + exp_add.to(torch.int32))
                    .clamp(max=32766)
                    .to(torch.int16)
                )

        # Single-shot eviction with decode 64-token hysteresis + document-only online kappa_h calibration
        q_cal: Optional[torch.Tensor] = None
        if self.is_calibrated and not is_decode and not self._doc_ended and self.active_local_len > self.base_win:
            cal_n = min(32, q_len)
            q_cal = q_g[:, :, -cal_n:, :] * float(scaling)

        if is_decode:
            self._decode_steps += 1
            if self.active_local_len > self.base_win:
                self._evict_local_unified(max(0, self.base_win - self.hysteresis))
                self._decode_evictions += 1
            self._maybe_record_peak_live(force=(self._decode_steps == 1))
        else:
            if self._defer_evict and self.uses_surp:
                self._pending_q_cal = q_cal
                self._pending_scaling = float(scaling)
            else:
                if self.active_local_len > self.base_win:
                    self._evict_local_unified(self.base_win, q_cal_tilde=q_cal, scaling=float(scaling))
                self._maybe_record_peak_live(force=True)

        out_full = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
        if self.use_q4:
            out_full = rht_inverse(out_full, layer_id=self.layer_idx, stream=1)
        return out_full.reshape(H_q, q_len, d_h).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)


class CF2ReplayOnlyLayerState(BaseLayerKVState):
    """Strict-byte Raw-Token-Log Replay-Only Control (`cf2_replay_only`, REVIEW.md §8.6 #4).

    Uses CFv2's exact lexical CSR router + 64-token warm-up + uint24 token tape + BF16 sinks
    + BF16 local window + dedicated BF16 replay buffer, with ZERO folded slots:
      - Evicted middle tokens during prefill are discarded (never folded into a compressed bank).
      - Query-time replay writes up to `replay_max_tokens` exact native KV vectors into `replay_k/v`.
      - Attention reads `[sinks, replay_kv, local_kv]` with zero cluster bias and exact byte accounting.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_sink: int = int(self.budget["effective_n_sink"])
        self.base_win: int = int(self.budget["effective_window"])
        self.replay_max_tokens: int = int(self.budget.get("cf2_replay_max_tokens", 0))
        self.bytes_per_kv_token: int = int(self.budget["bytes_per_kv_token"])
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.local_k: Optional[torch.Tensor] = None
        self.local_v: Optional[torch.Tensor] = None
        self.replay_k: Optional[torch.Tensor] = None
        self.replay_v: Optional[torch.Tensor] = None
        self._n_pinned_replay: int = 0
        self._last_atoms_kept: int = 0
        self._doc_ended: bool = False

    def on_doc_end(self) -> None:
        self._doc_ended = True

    def reset(self) -> None:
        super().reset()
        self.sink_k = self.sink_v = None
        self.local_k = self.local_v = None
        self.replay_k = self.replay_v = None
        self._n_pinned_replay = 0
        self._last_atoms_kept = 0
        self._doc_ended = False

    @property
    def active_sink_len(self) -> int:
        return 0 if self.sink_k is None else int(self.sink_k.shape[2])

    @property
    def active_local_len(self) -> int:
        return 0 if self.local_k is None else int(self.local_k.shape[2])

    @property
    def active_replay_len(self) -> int:
        return 0 if self.replay_k is None else int(self.replay_k.shape[2])

    def expected_live_bytes(self) -> int:
        return (self.active_sink_len + self.active_local_len + self.active_replay_len) * self.bytes_per_kv_token

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.sink_k)
            + _obj_bytes(self.sink_v)
            + _obj_bytes(self.local_k)
            + _obj_bytes(self.local_v)
            + _obj_bytes(self.replay_k)
            + _obj_bytes(self.replay_v)
        )

    def check_replay_needed(self, cand_positions: list[int]) -> tuple[list[int], bool]:
        local_start = self.committed_pos - self.active_local_len
        cap_r = max(0, self.replay_max_tokens)
        cand: list[int] = []
        seen_c: set[int] = set()
        for p_raw in cand_positions:
            pi = int(p_raw)
            if self.n_sink <= pi < local_start and pi not in seen_c:
                seen_c.add(pi)
                cand.append(pi)
                if len(cand) >= cap_r:
                    break
        if not cand:
            return [], False
        return cand, True

    def apply_replay_kv(
        self,
        k_rec: torch.Tensor,         # [1, H_kv, R, d_h]
        v_rec: torch.Tensor,         # [1, H_kv, R, d_h]
        rec_pos_ids: torch.Tensor,   # [R] int64
        *,
        priority_map: Optional[dict[int, int]] = None,
    ) -> None:
        R = int(k_rec.shape[2])
        if R <= 0 or self.replay_max_tokens <= 0:
            return
        take = min(R, self.replay_max_tokens)
        if priority_map is not None and R > take:
            pos_list = [int(p) for p in rec_pos_ids.detach().to("cpu").tolist()]
            default_base = len(priority_map)
            sel = sorted(range(R), key=lambda i: (priority_map.get(pos_list[i], default_base + i), i))[:take]
            sel_t = torch.tensor(sel, device=k_rec.device, dtype=torch.long)
            self.replay_k = _compact(k_rec[:, :, sel_t, :].to(self.kv_dtype))
            self.replay_v = _compact(v_rec[:, :, sel_t, :].to(self.kv_dtype))
        else:
            self.replay_k = _compact(k_rec[:, :, :take, :].to(self.kv_dtype))
            self.replay_v = _compact(v_rec[:, :, :take, :].to(self.kv_dtype))
        self._n_pinned_replay = take
        self._last_atoms_kept = 0
        self._record_peak_live()
        self.last_active_read_bytes = self.live_retained_bytes()

    def forward_replay_capture(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        warm_len: int,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        pos_ids: Optional[torch.Tensor] = None,
        valid_rec_mask: Optional[torch.Tensor] = None,
        priority_map: Optional[dict[int, int]] = None,
    ) -> torch.Tensor:
        """Causal replay forward pass against BF16 sinks (single-span or batched multi-span)."""
        _ = priority_map
        B_sp, _, q_len, _ = q_rope.shape
        if self.sink_k is not None and self.sink_k.shape[2] > 0:
            assert self.sink_v is not None
            past_len = int(self.sink_k.shape[2])
            sk = self.sink_k.expand(B_sp, -1, -1, -1) if B_sp > 1 else self.sink_k
            sv = self.sink_v.expand(B_sp, -1, -1, -1) if B_sp > 1 else self.sink_v
            k_ctx = torch.cat([sk, k_rope], dim=2)
            v_ctx = torch.cat([sv, v], dim=2)
            mask = _causal_chunk_mask(q_len, past_len, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_ctx, v_ctx, mask, dropout=0.0, scaling=scaling, is_causal=False
            )
        else:
            mask = _causal_chunk_mask(q_len, 0, q_rope.device, q_rope.dtype)
            attn_out, _ = sdpa_fn(
                attn_module, q_rope, k_rope, v, mask, dropout=0.0, scaling=scaling, is_causal=False
            )

        if valid_rec_mask is not None and pos_ids is not None:
            k_flat = k_rope.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            v_flat = v.detach().permute(0, 2, 1, 3)[valid_rec_mask]
            p_flat = pos_ids[valid_rec_mask]
            k_rec = k_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            v_rec = v_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
            if priority_map is not None:
                self.apply_replay_kv(k_rec, v_rec, p_flat, priority_map=priority_map)
            else:
                self.apply_replay_kv(k_rec, v_rec, p_flat)
        else:
            k_rec = _compact(k_rope[:1, :, warm_len:, :].detach())
            v_rec = _compact(v[:1, :, warm_len:, :].detach())
            if pos_ids is not None:
                p_1d = pos_ids[0, warm_len:] if pos_ids.ndim == 2 else pos_ids[warm_len:]
                if priority_map is not None:
                    self.apply_replay_kv(k_rec, v_rec, p_1d, priority_map=priority_map)
                else:
                    self.apply_replay_kv(k_rec, v_rec, p_1d)
        return attn_out

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = k_rope.device
        q_len = int(q_rope.shape[2])
        k_in = k_rope.to(self.kv_dtype)
        v_in = v.to(self.kv_dtype)

        # Split incoming tokens into sinks (first n_sink tokens) and local window
        sink_cur = self.active_sink_len
        need_sink = max(0, self.n_sink - sink_cur)
        take_sink = min(need_sink, q_len)
        if take_sink > 0:
            sk_add = k_in[:, :, :take_sink, :]
            sv_add = v_in[:, :, :take_sink, :]
            self.sink_k = _compact(sk_add if self.sink_k is None else torch.cat([self.sink_k, sk_add], dim=2))
            self.sink_v = _compact(sv_add if self.sink_v is None else torch.cat([self.sink_v, sv_add], dim=2))
            k_loc_add = k_in[:, :, take_sink:, :]
            v_loc_add = v_in[:, :, take_sink:, :]
        else:
            k_loc_add = k_in
            v_loc_add = v_in

        loc_cur = self.active_local_len
        if k_loc_add.shape[2] > 0:
            loc_k_all = k_loc_add if self.local_k is None else torch.cat([self.local_k, k_loc_add], dim=2)
            loc_v_all = v_loc_add if self.local_v is None else torch.cat([self.local_v, v_loc_add], dim=2)
        else:
            loc_k_all = self.local_k
            loc_v_all = self.local_v

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if self.sink_k is not None and self.sink_v is not None:
            k_parts.append(self.sink_k)
            v_parts.append(self.sink_v)
        if self.replay_k is not None and self.replay_v is not None:
            k_parts.append(self.replay_k)
            v_parts.append(self.replay_v)
        if loc_k_all is not None and loc_v_all is not None:
            k_parts.append(loc_k_all)
            v_parts.append(loc_v_all)

        k_all = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        total_len = int(k_all.shape[2])
        past_len = total_len - q_len

        mask = _causal_chunk_mask(q_len, past_len, device, q_rope.dtype)
        attn_out, _ = sdpa_fn(
            attn_module, q_rope, k_all.to(q_rope.dtype), v_all.to(q_rope.dtype), mask, dropout=0.0, scaling=scaling, is_causal=False
        )

        # Pure FIFO eviction of local window beyond base_win — ZERO folded slots!
        if loc_k_all is not None and loc_v_all is not None:
            loc_len = int(loc_k_all.shape[2])
            if loc_len > self.base_win:
                drop = loc_len - self.base_win
                self.local_k = _compact(loc_k_all[:, :, drop:, :]) if self.base_win > 0 else None
                self.local_v = _compact(loc_v_all[:, :, drop:, :]) if self.base_win > 0 else None
                self.compactions += 1
            else:
                self.local_k = _compact(loc_k_all)
                self.local_v = _compact(loc_v_all)

        self.committed_pos += q_len
        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self.last_active_read_bytes = total_len * self.bytes_per_kv_token
        self._record_peak_live()
        return attn_out


# ==============================================================================
# KeyDiff ("keydiff") & TurboQuant ("turboquant" / "turboquant_fifo")
# ==============================================================================


def _keydiff_keep_indices(k_rope: torch.Tensor, capacity: int) -> torch.Tensor:
    """Select `min(N, capacity)` retained token indices per KV head via KeyDiff §3.2.

    Uses the paper's evaluated efficient variant:
      1) Compute the FP32 arithmetic mean of the raw cached keys per head.
      2) Compute cosine similarity of each key to that mean (zero-norm cosine = 0.0).
      3) Keep the lowest similarities, breaking ties by earliest original position.
      4) Restore chronological order per head.

    Args:
      k_rope: Tensor of shape `[H_kv, N, D]` (or `[1, H_kv, N, D]`).
      capacity: Positive integer per-head retention cap.
    Returns:
      `[H_kv, min(N, capacity)]` int64 indices in ascending chronological order.
    """
    if capacity < 1:
        raise ValueError(f"KeyDiff capacity must be >= 1, got {capacity}")
    if k_rope.ndim == 4:
        if int(k_rope.shape[0]) != 1:
            raise ValueError(f"Expected batch=1 for 4D k_rope, got shape {tuple(k_rope.shape)}")
        k_3d = k_rope[0]
    elif k_rope.ndim == 3:
        k_3d = k_rope
    else:
        raise ValueError(f"Expected 3D [H_kv, N, D] or 4D [1, H_kv, N, D] k_rope, got {tuple(k_rope.shape)}")

    H_kv, N, _ = k_3d.shape
    if N <= capacity:
        return (
            torch.arange(N, device=k_3d.device, dtype=torch.int64)
            .unsqueeze(0)
            .expand(H_kv, N)
            .contiguous()
        )

    k_f = k_3d.to(torch.float32)
    anchor = k_f.mean(dim=1, keepdim=True)  # [H_kv, 1, D] raw arithmetic mean
    k_norm = torch.linalg.vector_norm(k_f, dim=-1)  # [H_kv, N]
    a_norm = torch.linalg.vector_norm(anchor, dim=-1)  # [H_kv, 1]
    denom = k_norm * a_norm  # [H_kv, N]
    dot = (k_f * anchor).sum(dim=-1)  # [H_kv, N]
    cos_sim = torch.where(denom > 0.0, dot / denom.clamp(min=1e-38), torch.zeros_like(dot))

    # Lowest similarity = most distinctive; stable sort breaks ties by earliest original index
    order = torch.argsort(cos_sim, dim=-1, descending=False, stable=True)
    selected = order[:, :capacity]
    keep_idx = torch.sort(selected, dim=-1).values.to(torch.int64).contiguous()
    return keep_idx


class KeyDiffLayerState(BaseLayerKVState):
    """Strict-byte vanilla KeyDiff comparator (arXiv:2504.15364v4 §3.2).

    Retained layout per layer:
      - `k_cache`:   [1, H_kv, t, D] in model dtype (post-RoPE keys)
      - `v_cache`:   [1, H_kv, t, D] in model dtype
      - `pos_cache`: [H_kv, t] int64 absolute positions
      - `next_pos`:  [1] int64 next-position counter (M = 8 bytes)
    No pinned sink or recent window; chunk size acts as eviction block size.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.capacity: int = int(self.budget["keydiff_capacity"])
        self.slot_bytes: int = int(self.budget["keydiff_slot_bytes"])
        self.meta_fixed_bytes: int = int(self.budget.get("keydiff_meta_fixed_bytes", 8))
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.pos_cache: Optional[torch.Tensor] = None
        self.next_pos: torch.Tensor = torch.zeros((1,), dtype=torch.int64)
        self.evicted_tokens: int = 0

    @property
    def occupancy(self) -> int:
        return 0 if self.k_cache is None else int(self.k_cache.shape[2])

    def expected_live_bytes(self) -> int:
        return self.meta_fixed_bytes + self.occupancy * self.slot_bytes

    def reset(self) -> None:
        super().reset()
        self.k_cache = None
        self.v_cache = None
        self.pos_cache = None
        self.next_pos = torch.zeros((1,), dtype=torch.int64, device=self.next_pos.device)
        self.evicted_tokens = 0

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.next_pos)
            + _obj_bytes(self.k_cache)
            + _obj_bytes(self.v_cache)
            + _obj_bytes(self.pos_cache)
        )

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = k_rope.device
        q_len = int(q_rope.shape[2])
        H_kv = self.num_kv_heads
        D = self.head_dim
        past_len = self.occupancy

        k_all = k_rope if self.k_cache is None else torch.cat([self.k_cache, k_rope], dim=2)
        v_all = v if self.v_cache is None else torch.cat([self.v_cache, v], dim=2)
        inc_pos = pos_ids.to(device=device, dtype=torch.int64).unsqueeze(0).expand(H_kv, q_len)
        pos_all = inc_pos if self.pos_cache is None else torch.cat([self.pos_cache, inc_pos], dim=1)
        total_len = int(k_all.shape[2])

        # Exact causal attention composed with any caller-supplied attention_mask
        # (gathering historical columns by per-KV-head absolute positions `pos_all`).
        causal_mask = _causal_chunk_mask(q_len, past_len, device, torch.float32)
        caller_mask = _normalize_caller_attention_mask(
            attention_mask,
            q_len=q_len,
            past_len=past_len,
            total_len=total_len,
            num_kv_heads=H_kv,
            num_q_heads=self.num_q_heads,
            device=device,
            pos_all=pos_all,
        )
        if caller_mask is None:
            mask = causal_mask.to(q_rope.dtype) if causal_mask is not None else None
        else:
            G = self.num_q_heads // H_kv
            # Expand [1|H_kv, 1|G, Q, total_len] -> [1, 1|H_q, Q, total_len] for SDPA compatibility
            if int(caller_mask.shape[0]) == 1 and int(caller_mask.shape[1]) == 1:
                comp = caller_mask.view(1, 1, q_len, total_len)
            else:
                comp = caller_mask.expand(H_kv, G, q_len, total_len).reshape(1, self.num_q_heads, q_len, total_len)
            if causal_mask is not None:
                comp = comp + causal_mask
            mask = comp.to(q_rope.dtype)

        attn_out, _ = sdpa_fn(
            attn_module, q_rope, k_all, v_all, mask, dropout=0.0, scaling=scaling, is_causal=False
        )

        # Vanilla KeyDiff eviction after causal attention
        if total_len > self.capacity:
            keep_idx = _keydiff_keep_indices(k_all[0], self.capacity)  # [H_kv, C]
            gather_kv = keep_idx.unsqueeze(-1).expand(-1, -1, D)
            self.k_cache = _compact(torch.gather(k_all[0], dim=1, index=gather_kv).unsqueeze(0))
            self.v_cache = _compact(torch.gather(v_all[0], dim=1, index=gather_kv).unsqueeze(0))
            self.pos_cache = _compact(torch.gather(pos_all, dim=1, index=keep_idx))
            self.compactions += 1
            self.evicted_tokens += total_len - self.capacity
        else:
            self.k_cache = _compact(k_all)
            self.v_cache = _compact(v_all)
            self.pos_cache = _compact(pos_all)

        self.committed_pos += q_len
        if self.next_pos.device != device:
            self.next_pos = torch.empty((1,), dtype=torch.int64, device=device)
        self.next_pos.fill_(self.committed_pos)

        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self.last_active_read_bytes = self.meta_fixed_bytes + total_len * self.slot_bytes
        self._record_peak_live()
        return attn_out


class TurboQuantLayerState(BaseLayerKVState):
    """Strict-byte TurboQuant KV cache (arXiv:2504.19874v1 Algorithms 1-2).

    Shared FP32 tables (R, S, centroids) are runner-owned and charged once at runner level:
      F = 4 * (2 * D^2 + 2^b).
    Per-layer retained storage:
      - `next_pos`:    [1] int64 (M = 8 bytes)
      - `k_codes`:     [H_kv, t, ceil(D*b/8)] uint8
      - `k_qjl_signs`: [H_kv, t, ceil(D/8)] uint8
      - `k_norm`:      [H_kv, t] float32
      - `k_gamma`:     [H_kv, t] float32
      - `v_codes`:     [H_kv, t, ceil(D*b/8)] uint8
      - `v_norm`:      [H_kv, t] float32
    Total per-layer bytes = M + t * H_kv * (2 * ceil(D*b/8) + ceil(D/8) + 12).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mse_bits: int = int(self.budget["turboquant_mse_bits"])
        self.overflow_policy: str = str(self.budget["turboquant_overflow"])
        self.is_l0_bf16: bool = bool(self.budget.get("turboquant_l0_bf16", False)) and self.layer_idx == 0
        self.capacity: int = int(self.budget["turboquant_capacity"])
        self.slot_bytes: int = int(
            self.budget["turboquant_l0_slot_bytes"] if self.is_l0_bf16 else self.budget["turboquant_slot_bytes"]
        )
        self.meta_fixed_bytes: int = int(self.budget.get("turboquant_meta_fixed_bytes", 8))
        self.kv_dtype = torch.bfloat16 if int(self.budget["kv_dtype_bytes"]) == 2 else torch.float32

        self.next_pos: torch.Tensor = torch.zeros((1,), dtype=torch.int64)
        self.k_bf16: Optional[torch.Tensor] = None
        self.v_bf16: Optional[torch.Tensor] = None
        self.k_codes: Optional[torch.Tensor] = None
        self.k_qjl_signs: Optional[torch.Tensor] = None
        self.k_norm: Optional[torch.Tensor] = None
        self.k_gamma: Optional[torch.Tensor] = None
        self.v_codes: Optional[torch.Tensor] = None
        self.v_norm: Optional[torch.Tensor] = None

        # Underscore-prefixed so retained_storage_objects() does NOT double-count shared runner tables
        self._tables: Optional[TurboQuantTables] = None
        self._require_shared_tables: bool = False
        self.evicted_tokens: int = 0

    def set_shared_tables(self, tables: TurboQuantTables, *, strict_owner: bool = False) -> None:
        self._tables = tables
        if strict_owner:
            self._require_shared_tables = True

    def get_tables(self, device: torch.device) -> TurboQuantTables:
        if self._require_shared_tables:
            if self._tables is None:
                raise RuntimeError(
                    f"Layer {self.layer_idx} TurboQuantLayerState requires runner-owned shared tables; "
                    f"refusing to allocate private tables."
                )
            if self._tables.R.device != device:
                raise RuntimeError(
                    f"Layer {self.layer_idx} runner-owned TurboQuant tables on {self._tables.R.device} "
                    f"!= tensor device {device}; refusing silent private copy."
                )
            return self._tables
        if self._tables is None:
            self._tables = make_turboquant_tables(
                self.head_dim,
                mse_bits=self.mse_bits,
                seed=int(self.cfg.turboquant_seed),
                device=device,
            )
        elif self._tables.R.device != device:
            self._tables = self._tables.to(device)
        return self._tables

    @property
    def occupancy(self) -> int:
        if self.is_l0_bf16:
            return 0 if self.k_bf16 is None else int(self.k_bf16.shape[2])
        return 0 if self.k_codes is None else int(self.k_codes.shape[1])

    def expected_live_bytes(self) -> int:
        return self.meta_fixed_bytes + self.occupancy * self.slot_bytes

    def reset(self) -> None:
        super().reset()
        self.k_bf16 = None
        self.v_bf16 = None
        self.k_codes = None
        self.k_qjl_signs = None
        self.k_norm = None
        self.k_gamma = None
        self.v_codes = None
        self.v_norm = None
        self.next_pos = torch.zeros((1,), dtype=torch.int64, device=self.next_pos.device)
        self.evicted_tokens = 0

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.next_pos)
            + _obj_bytes(self.k_bf16)
            + _obj_bytes(self.v_bf16)
            + _obj_bytes(self.k_codes)
            + _obj_bytes(self.k_qjl_signs)
            + _obj_bytes(self.k_norm)
            + _obj_bytes(self.k_gamma)
            + _obj_bytes(self.v_codes)
            + _obj_bytes(self.v_norm)
        )

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = k_rope.device
        orig_dtype = q_rope.dtype
        _, H_q, q_len, D = q_rope.shape
        H_kv = self.num_kv_heads
        G = H_q // H_kv
        past_len = self.occupancy
        total_len = past_len + q_len

        # Fail closed BEFORE any state mutation for pure turboquant!
        if total_len > self.capacity and self.overflow_policy != "fifo":
            raise TurboQuantCapacityError(
                f"Layer {self.layer_idx} pure turboquant capacity exceeded: "
                f"past={past_len} + incoming={q_len} = {total_len} > capacity={self.capacity} "
                f"(mse_bits={self.mse_bits}). Use method='turboquant_fifo' / overflow='fifo' for FIFO eviction."
            )

        # Matched Layer-0 BF16 steelman path (`turboquant_l0_bf16`): exact unquantized BF16 K/V on Layer 0!
        if self.is_l0_bf16:
            k_in = k_rope.to(self.kv_dtype)
            v_in = v.to(self.kv_dtype)
            k_all = k_in if self.k_bf16 is None else torch.cat([self.k_bf16, k_in], dim=2)
            v_all = v_in if self.v_bf16 is None else torch.cat([self.v_bf16, v_in], dim=2)

            k_f_t = k_all[0].to(torch.float32).transpose(1, 2).contiguous()  # [H_kv, D, total_len]
            v_f = v_all[0].to(torch.float32)  # [H_kv, total_len, D]
            q_g = q_rope[0].view(H_kv, G, q_len, D).to(torch.float32)

            need_mask = (q_len > 1) or (total_len > self.capacity)
            k_idx_all = torch.arange(total_len, device=device) if need_mask else None
            start_abs = max(0, self.committed_pos - past_len)
            caller_mask = _normalize_caller_attention_mask(
                attention_mask,
                q_len=q_len,
                past_len=past_len,
                total_len=total_len,
                num_kv_heads=H_kv,
                num_q_heads=H_q,
                device=device,
                start_abs=start_abs,
            )
            out_chunks = []
            q_tile = 128
            for q0 in range(0, q_len, q_tile):
                q1 = min(q_len, q0 + q_tile)
                qt = q1 - q0
                q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, D)
                logits = torch.bmm(q_blk, k_f_t).view(H_kv, G, qt, total_len) * float(scaling)
                if caller_mask is not None:
                    logits = logits + caller_mask[:, :, q0:q1, :]
                if need_mask and k_idx_all is not None:
                    q_idx = torch.arange(q0, q1, device=device) + past_len
                    invalid = k_idx_all.unsqueeze(0) > q_idx.unsqueeze(1)
                    if total_len > self.capacity:
                        expired = k_idx_all.unsqueeze(0) < (q_idx.unsqueeze(1) - self.capacity + 1)
                        invalid = invalid | expired
                    logits = logits.masked_fill(invalid[None, None, :, :], float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
                acc = torch.bmm(probs.reshape(H_kv, G * qt, total_len), v_f).view(H_kv, G, qt, D)
                out_chunks.append(acc)

            out_full = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
            out_hf = out_full.reshape(H_q, q_len, D).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)

            if total_len > self.capacity:
                drop = total_len - self.capacity
                self.k_bf16 = _compact(k_all[:, :, drop:, :])
                self.v_bf16 = _compact(v_all[:, :, drop:, :])
                self.compactions += 1
                self.evicted_tokens += drop
            else:
                self.k_bf16 = _compact(k_all)
                self.v_bf16 = _compact(v_all)

            self.committed_pos += q_len
            if self.next_pos.device != device:
                self.next_pos = torch.empty((1,), dtype=torch.int64, device=device)
            self.next_pos.fill_(self.committed_pos)
            if total_len > self.peak_kv_tokens:
                self.peak_kv_tokens = total_len
            self.last_active_read_bytes = self.meta_fixed_bytes + total_len * self.slot_bytes
            self._record_peak_live()
            return out_hf

        tbl = self.get_tables(device)

        # Quantize incoming keys and values through the exact same codec
        inc_k_codes, inc_k_qjl, inc_k_norm, inc_k_gamma = tq_encode_keys(k_rope[0], tbl)
        inc_v_codes, inc_v_norm = tq_encode_values(v[0], tbl)

        if self.k_codes is None:
            all_k_codes = inc_k_codes
            all_k_qjl = inc_k_qjl
            all_k_norm = inc_k_norm
            all_k_gamma = inc_k_gamma
            all_v_codes = inc_v_codes
            all_v_norm = inc_v_norm
        else:
            assert (
                self.k_qjl_signs is not None
                and self.k_norm is not None
                and self.k_gamma is not None
                and self.v_codes is not None
                and self.v_norm is not None
            )
            all_k_codes = torch.cat([self.k_codes, inc_k_codes], dim=1)
            all_k_qjl = torch.cat([self.k_qjl_signs, inc_k_qjl], dim=1)
            all_k_norm = torch.cat([self.k_norm, inc_k_norm], dim=1)
            all_k_gamma = torch.cat([self.k_gamma, inc_k_gamma], dim=1)
            all_v_codes = torch.cat([self.v_codes, inc_v_codes], dim=1)
            all_v_norm = torch.cat([self.v_norm, inc_v_norm], dim=1)

        # Unpack scratch representations once for this block (FP32)
        k_idx = tq_unpack_codes(all_k_codes, self.mse_bits, D)  # [H_kv, total_len, D]
        c_k_t = tbl.centroids[k_idx].transpose(1, 2).contiguous()  # [H_kv, D, total_len]
        z_bits = tq_unpack_codes(all_k_qjl, 1, D)
        z_t = (z_bits.to(torch.float32) * 2.0 - 1.0).transpose(1, 2).contiguous()  # [H_kv, D, total_len]

        v_idx = tq_unpack_codes(all_v_codes, self.mse_bits, D)
        v_rot_scaled = tbl.centroids[v_idx] * all_v_norm.unsqueeze(-1)  # [H_kv, total_len, D]

        q_g = q_rope[0].view(H_kv, G, q_len, D).to(torch.float32)
        q_rot_all = torch.matmul(q_g, tbl.R.transpose(0, 1))  # [H_kv, G, q_len, D]
        q_qjl_all = torch.matmul(q_g, tbl.S.transpose(0, 1))  # [H_kv, G, q_len, D]

        qjl_scale = (math.sqrt(math.pi / 2.0) / float(D)) * all_k_gamma  # [H_kv, total_len]
        k_norm_b = all_k_norm[:, None, None, :]
        qjl_scale_b = qjl_scale[:, None, None, :]

        # Tiled exact causal (+ per-row FIFO window when crossing capacity) + caller attention_mask FP32 attention
        need_mask = (q_len > 1) or (total_len > self.capacity)
        k_idx_all = torch.arange(total_len, device=device) if need_mask else None
        start_abs = max(0, self.committed_pos - past_len)
        caller_mask = _normalize_caller_attention_mask(
            attention_mask,
            q_len=q_len,
            past_len=past_len,
            total_len=total_len,
            num_kv_heads=H_kv,
            num_q_heads=H_q,
            device=device,
            start_abs=start_abs,
        )
        out_chunks = []
        q_tile = 128

        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            qr_blk = q_rot_all[:, :, q0:q1, :].reshape(H_kv, G * qt, D)
            qq_blk = q_qjl_all[:, :, q0:q1, :].reshape(H_kv, G * qt, D)

            base_dots = torch.bmm(qr_blk, c_k_t).view(H_kv, G, qt, total_len)
            qjl_dots = torch.bmm(qq_blk, z_t).view(H_kv, G, qt, total_len)
            logits = (base_dots * k_norm_b + qjl_dots * qjl_scale_b) * float(scaling)

            if caller_mask is not None:
                logits = logits + caller_mask[:, :, q0:q1, :]

            if need_mask and k_idx_all is not None:
                q_idx = torch.arange(q0, q1, device=device) + past_len  # [qt]
                invalid = k_idx_all.unsqueeze(0) > q_idx.unsqueeze(1)
                if total_len > self.capacity:
                    expired = k_idx_all.unsqueeze(0) < (q_idx.unsqueeze(1) - self.capacity + 1)
                    invalid = invalid | expired
                logits = logits.masked_fill(invalid[None, None, :, :], float("-inf"))

            probs = torch.softmax(logits, dim=-1)
            probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
            acc_rot = torch.bmm(probs.reshape(H_kv, G * qt, total_len), v_rot_scaled).view(H_kv, G, qt, D)
            out_chunks.append(acc_rot)

        out_rot = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
        out_full = torch.matmul(out_rot, tbl.R)  # Rotate value output back to original coordinates once
        out_hf = out_full.reshape(H_q, q_len, D).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)

        # Commit compact retained state (applying FIFO tail slice if overflow_policy == "fifo")
        if total_len > self.capacity:
            drop = total_len - self.capacity
            self.k_codes = _compact(all_k_codes[:, drop:, :])
            self.k_qjl_signs = _compact(all_k_qjl[:, drop:, :])
            self.k_norm = _compact(all_k_norm[:, drop:])
            self.k_gamma = _compact(all_k_gamma[:, drop:])
            self.v_codes = _compact(all_v_codes[:, drop:, :])
            self.v_norm = _compact(all_v_norm[:, drop:])
            self.compactions += 1
            self.evicted_tokens += drop
        else:
            self.k_codes = _compact(all_k_codes)
            self.k_qjl_signs = _compact(all_k_qjl)
            self.k_norm = _compact(all_k_norm)
            self.k_gamma = _compact(all_k_gamma)
            self.v_codes = _compact(all_v_codes)
            self.v_norm = _compact(all_v_norm)

        self.committed_pos += q_len
        if self.next_pos.device != device:
            self.next_pos = torch.empty((1,), dtype=torch.int64, device=device)
        self.next_pos.fill_(self.committed_pos)

        if total_len > self.peak_kv_tokens:
            self.peak_kv_tokens = total_len
        self.last_active_read_bytes = self.meta_fixed_bytes + total_len * self.slot_bytes
        self._record_peak_live()
        return out_hf


# ==============================================================================
# Attention Matching ("attention_matching") — arXiv:2602.16284v2 §§3.1-3.3
# ==============================================================================


class AttentionMatchingLayerState(BaseLayerKVState):
    """Strict-byte Attention Matching layer state (fitted document bank + W exact live-tail slots).

    Retained layout per layer:
      - `state_meta`: [2] int64 -> [next_pos, phase] (M = 16 bytes; phase 0=build, 1=serve)
      - Fitted document bank (frozen after on_doc_end(), up to C slots):
          `doc_k`:    [1, H_kv, c_fit, D] model dtype
          `doc_v`:    [1, H_kv, c_fit, D] model dtype
          `doc_beta`: [H_kv, c_fit] float32 (log-mass bias added AFTER model scaling)
          -> c_fit * P bytes where P = H_kv * (2 * D * s + 4)
      - Exact live-tail bank (exclusively for query + decode tokens, up to W slots, zero bias):
          `tail_k`:   [1, H_kv, t_tail, D] model dtype
          `tail_v`:   [1, H_kv, t_tail, D] model dtype
          -> t_tail * E bytes where E = 2 * H_kv * D * s
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.capacity: int = int(self.budget["am_capacity"])
        self.prefix_capacity: int = int(self.budget.get("am_prefix_tokens", 0))
        self.live_tail_window: int = int(self.budget["am_live_tail_window"])
        self.meta_fixed_bytes: int = int(self.budget.get("am_meta_fixed_bytes", 16))
        self.fitted_slot_bytes: int = int(self.budget["am_fitted_slot_bytes"])
        self.tail_slot_bytes: int = int(self.budget["am_tail_slot_bytes"])

        # M = 16 bytes: [next_pos, phase] (0=build/ingest, 1=serve)
        self.state_meta: torch.Tensor = torch.zeros((2,), dtype=torch.int64)
        self.prefix_k: Optional[torch.Tensor] = None
        self.prefix_v: Optional[torch.Tensor] = None
        self.doc_k: Optional[torch.Tensor] = None
        self.doc_v: Optional[torch.Tensor] = None
        self.doc_beta: Optional[torch.Tensor] = None
        self.tail_k: Optional[torch.Tensor] = None
        self.tail_v: Optional[torch.Tensor] = None
        self.tail_evictions: int = 0
        self.doc_len_fitted: int = 0
        self.is_exact_doc: bool = False
        self.nnls_converged: bool = True
        self.mass_fit_statuses: list[str] = []
        self.effective_ranks: list[int] = []
        self.max_pg_residual: float = 0.0

    @property
    def prefix_slots(self) -> int:
        return 0 if self.prefix_k is None else int(self.prefix_k.shape[2])

    @property
    def fitted_slots(self) -> int:
        return 0 if self.doc_k is None else int(self.doc_k.shape[2])

    @property
    def tail_slots(self) -> int:
        return 0 if self.tail_k is None else int(self.tail_k.shape[2])

    @property
    def phase(self) -> int:
        return int(self.state_meta[1].item())

    def expected_live_bytes(self) -> int:
        return (
            self.meta_fixed_bytes
            + self.prefix_slots * self.tail_slot_bytes
            + self.fitted_slots * self.fitted_slot_bytes
            + self.tail_slots * self.tail_slot_bytes
        )

    def reset(self) -> None:
        super().reset()
        self.prefix_k = None
        self.prefix_v = None
        self.doc_k = None
        self.doc_v = None
        self.doc_beta = None
        self.tail_k = None
        self.tail_v = None
        self.state_meta = torch.zeros((2,), dtype=torch.int64, device=self.state_meta.device)
        self.tail_evictions = 0
        self.doc_len_fitted = 0
        self.is_exact_doc = False
        self.nnls_converged = True
        self.mass_fit_statuses = []
        self.effective_ranks = []
        self.max_pg_residual = 0.0

    def live_retained_bytes(self) -> int:
        return (
            _obj_bytes(self.state_meta)
            + _obj_bytes(self.prefix_k)
            + _obj_bytes(self.prefix_v)
            + _obj_bytes(self.doc_k)
            + _obj_bytes(self.doc_v)
            + _obj_bytes(self.doc_beta)
            + _obj_bytes(self.tail_k)
            + _obj_bytes(self.tail_v)
        )

    def allocate_build_banks(
        self,
        *,
        prefix_len: int,
        fitted_len: int,
        kv_dtype: torch.dtype,
        device: torch.device | str,
        doc_len: int,
        is_exact_doc: bool,
    ) -> None:
        """Allocate final prefix and fitted banks ONCE before fitting heads (zero stack/list duplicates)."""
        p_len = int(prefix_len)
        c_fit = int(fitted_len)
        if p_len > self.prefix_capacity:
            raise RuntimeError(
                f"AttentionMatching layer {self.layer_idx} prefix slots {p_len} > planned prefix_capacity {self.prefix_capacity}"
            )
        if c_fit > self.capacity:
            raise RuntimeError(
                f"AttentionMatching layer {self.layer_idx} fitted slots {c_fit} > capacity {self.capacity}"
            )
        dev = torch.device(device)
        H_kv = self.num_kv_heads
        D = self.head_dim

        self.prefix_k = torch.empty((1, H_kv, p_len, D), dtype=kv_dtype, device=dev) if p_len > 0 else None
        self.prefix_v = torch.empty((1, H_kv, p_len, D), dtype=kv_dtype, device=dev) if p_len > 0 else None
        self.doc_k = torch.empty((1, H_kv, c_fit, D), dtype=kv_dtype, device=dev) if c_fit > 0 else None
        self.doc_v = torch.empty((1, H_kv, c_fit, D), dtype=kv_dtype, device=dev) if c_fit > 0 else None
        self.doc_beta = torch.zeros((H_kv, c_fit), dtype=torch.float32, device=dev) if c_fit > 0 else None
        self.tail_k = None
        self.tail_v = None
        self.doc_len_fitted = int(doc_len)
        self.is_exact_doc = bool(is_exact_doc)
        self.committed_pos = int(doc_len)
        self.nnls_converged = True
        self.mass_fit_statuses = []
        self.effective_ranks = []
        self.max_pg_residual = 0.0
        if self.state_meta.device != dev:
            self.state_meta = torch.empty((2,), dtype=torch.int64, device=dev)
        self.state_meta[0] = int(doc_len)
        self.state_meta[1] = 0  # Still building until finalize_build_banks()

    def finalize_build_banks(
        self,
        *,
        nnls_converged: bool = True,
        mass_fit_statuses: Optional[list[str]] = None,
        effective_ranks: Optional[list[int]] = None,
        max_pg_residual: float = 0.0,
    ) -> None:
        """Transition preallocated fitted layer banks to serve phase (phase=1)."""
        self.nnls_converged = bool(nnls_converged)
        self.mass_fit_statuses = list(mass_fit_statuses) if mass_fit_statuses is not None else []
        self.effective_ranks = list(effective_ranks) if effective_ranks is not None else []
        self.max_pg_residual = float(max_pg_residual)
        self.state_meta[1] = 1
        occ = self.prefix_slots + self.fitted_slots
        if occ > self.peak_kv_tokens:
            self.peak_kv_tokens = occ
        self.last_active_read_bytes = self.live_retained_bytes()
        self._record_peak_live()

    def install_fitted_bank(
        self,
        doc_k: torch.Tensor,     # [1, H_kv, c_fit, D]
        doc_v: torch.Tensor,     # [1, H_kv, c_fit, D]
        doc_beta: torch.Tensor,  # [H_kv, c_fit] float32
        doc_len: int,
        *,
        prefix_k: Optional[torch.Tensor] = None,
        prefix_v: Optional[torch.Tensor] = None,
        is_exact_doc: Optional[bool] = None,
        nnls_converged: bool = True,
    ) -> None:
        """Install the frozen fitted document bank (and optional exact prefix) and transition to serve phase (phase=1)."""
        c_fit = int(doc_k.shape[2]) if doc_k is not None else 0
        p_len = int(prefix_k.shape[2]) if prefix_k is not None else 0
        if p_len > self.prefix_capacity:
            raise RuntimeError(
                f"AttentionMatching layer {self.layer_idx} prefix slots {p_len} > prefix_capacity {self.prefix_capacity}"
            )
        if c_fit > self.capacity:
            raise RuntimeError(f"AttentionMatching layer {self.layer_idx} fitted slots {c_fit} > capacity {self.capacity}")
        device = doc_k.device if doc_k is not None else (prefix_k.device if prefix_k is not None else self.state_meta.device)
        self.prefix_k = _compact(prefix_k) if (prefix_k is not None and p_len > 0) else None
        self.prefix_v = _compact(prefix_v) if (prefix_v is not None and p_len > 0) else None
        self.doc_k = _compact(doc_k) if (doc_k is not None and c_fit > 0) else None
        self.doc_v = _compact(doc_v) if (doc_v is not None and c_fit > 0) else None
        self.doc_beta = _compact(doc_beta.to(dtype=torch.float32)) if (doc_beta is not None and c_fit > 0) else None
        self.tail_k = None
        self.tail_v = None
        self.doc_len_fitted = int(doc_len)
        if is_exact_doc is None:
            beta_zero = True if self.doc_beta is None else bool((self.doc_beta == 0).all().item())
            self.is_exact_doc = bool((p_len + c_fit == int(doc_len)) and beta_zero)
        else:
            self.is_exact_doc = bool(is_exact_doc)
        self.committed_pos = int(doc_len)
        self.nnls_converged = bool(nnls_converged)
        self.mass_fit_statuses = []
        self.effective_ranks = []
        self.max_pg_residual = 0.0
        if self.state_meta.device != device:
            self.state_meta = torch.empty((2,), dtype=torch.int64, device=device)
        self.state_meta[0] = int(doc_len)
        self.state_meta[1] = 1
        occ = p_len + c_fit
        if occ > self.peak_kv_tokens:
            self.peak_kv_tokens = occ
        self.last_active_read_bytes = self.live_retained_bytes()
        self._record_peak_live()

    def forward_attention_readonly(
        self,
        q_rope: torch.Tensor,  # [1, H_q, q_len, D]
        k_rope: torch.Tensor,  # [1, H_kv, q_len, D]
        v: torch.Tensor,       # [1, H_kv, q_len, D]
        scaling: float,
        q_tile: int = 128,
    ) -> torch.Tensor:
        """Non-mutating causal attention read over `[prefix, fitted_doc, k_rope]` for on-policy repeat capture.

        Never touches `tail_k`, `tail_v`, `committed_pos`, `tail_evictions`, or `state_meta`.
        """
        if self.phase != 1:
            raise RuntimeError(f"AttentionMatching layer {self.layer_idx} readonly read requires phase=1")
        device = k_rope.device
        orig_dtype = q_rope.dtype
        _, H_q, q_len, D = q_rope.shape
        H_kv = self.num_kv_heads
        G = H_q // H_kv
        p_len = self.prefix_slots
        c_fit = self.fitted_slots

        q_g = q_rope[0].view(H_kv, G, q_len, D).to(torch.float32)
        rep_k_t = k_rope[0].to(torch.float32).transpose(1, 2).contiguous()  # [H_kv, D, q_len]
        rep_v_f = v[0].to(torch.float32)

        v_parts: list[torch.Tensor] = []
        pref_k_t: Optional[torch.Tensor] = None
        if p_len > 0 and self.prefix_k is not None and self.prefix_v is not None:
            pref_k_t = self.prefix_k[0].to(torch.float32).transpose(1, 2).contiguous()
            v_parts.append(self.prefix_v[0].to(torch.float32))
        doc_k_t: Optional[torch.Tensor] = None
        doc_beta_b: Optional[torch.Tensor] = None
        if c_fit > 0 and self.doc_k is not None and self.doc_v is not None and self.doc_beta is not None:
            doc_k_t = self.doc_k[0].to(torch.float32).transpose(1, 2).contiguous()
            doc_beta_b = self.doc_beta[:, None, None, :].to(torch.float32)
            v_parts.append(self.doc_v[0].to(torch.float32))
        v_parts.append(rep_v_f)
        v_joint = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=1)
        total_k = p_len + c_fit + q_len
        t_idx = torch.arange(q_len, device=device) if q_len > 1 else None

        out_chunks = []
        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, D)

            logit_parts: list[torch.Tensor] = []
            if pref_k_t is not None:
                logit_parts.append(torch.bmm(q_blk, pref_k_t).view(H_kv, G, qt, p_len) * float(scaling))
            if doc_k_t is not None and doc_beta_b is not None:
                logit_parts.append(
                    torch.bmm(q_blk, doc_k_t).view(H_kv, G, qt, c_fit) * float(scaling) + doc_beta_b
                )
            rep_logits = torch.bmm(q_blk, rep_k_t).view(H_kv, G, qt, q_len) * float(scaling)
            if t_idx is not None:
                q_idx = torch.arange(q0, q1, device=device)
                invalid = t_idx.unsqueeze(0) > q_idx.unsqueeze(1)
                rep_logits = rep_logits.masked_fill(invalid[None, None, :, :], float("-inf"))
            logit_parts.append(rep_logits)

            joint_logits = logit_parts[0] if len(logit_parts) == 1 else torch.cat(logit_parts, dim=-1)
            probs = torch.softmax(joint_logits, dim=-1)
            probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
            acc = torch.bmm(probs.reshape(H_kv, G * qt, total_k), v_joint).view(H_kv, G, qt, D)
            out_chunks.append(acc)

        out_full = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
        return out_full.reshape(H_q, q_len, D).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)

    def _split_caller_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        *,
        q_len: int,
        past_tail: int,
        tail_total: int,
        H_kv: int,
        H_q: int,
        device: torch.device,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compose caller attention_mask across `(prefix, fitted_or_exact_body, tail)` honestly.

        - Chunk-local (`m_len == q_len`) or tail-window (`m_len == tail_total`): applies to tail columns.
        - Full-history (`m_len >= doc_len_fitted + past_tail + q_len` or `m_len == doc_len_fitted + tail_total`):
          * Applies prefix columns `[0 : prefix_slots]` directly to exact prefix logits.
          * Applies body columns `[prefix_slots : doc_len_fitted]` directly when `is_exact_doc=True`;
            when `is_exact_doc=False` (compressed fitted bank), allows uniform all-visible or uniform
            all-masked rows and REJECTS selective partial masking of merged document positions.
          * Applies tail columns `[tail_start_abs : tail_start_abs + tail_total]` to live-tail logits.
        """
        if attention_mask is None:
            return None, None, None
        m_len = int(attention_mask.shape[-1])
        p_len = self.prefix_slots
        c_fit = self.fitted_slots
        doc_len = self.doc_len_fitted
        tail_start_abs = max(doc_len, self.committed_pos - past_tail)

        # Full-history mask covering document + live tail
        if doc_len > 0 and m_len >= (tail_start_abs + tail_total) and m_len != q_len and m_len != tail_total:
            full_norm = _normalize_caller_attention_mask(
                attention_mask,
                q_len=q_len,
                past_len=m_len - q_len,
                total_len=m_len,
                num_kv_heads=H_kv,
                num_q_heads=H_q,
                device=device,
                start_abs=0,
            )  # [H_kv, G, q_len, m_len] additive float32 (0 or -inf / negative)
            pref_mask = full_norm[:, :, :, :p_len] if p_len > 0 else None
            tail_mask = full_norm[:, :, :, tail_start_abs : tail_start_abs + tail_total]
            body_len = doc_len - p_len
            doc_mask: Optional[torch.Tensor] = None
            if c_fit > 0 and body_len > 0:
                body_slice = full_norm[:, :, :, p_len:doc_len]  # [H_kv, G, q_len, body_len]
                if self.is_exact_doc and c_fit == body_len:
                    doc_mask = body_slice
                else:
                    # Compressed fitted bank: every original body position is represented across c_fit slots.
                    # Allow all-visible (all == 0) or row-wise all-masked (all -inf), reject selective partial masking!
                    is_masked = torch.isneginf(body_slice) | (body_slice <= -1e4)
                    is_nonzero_finite = (~is_masked) & (body_slice != 0.0)
                    if bool(is_nonzero_finite.any().item()):
                        raise ValueError(
                            "AttentionMatchingLayerState cannot apply selective non-binary additive document mask "
                            "to a compressed fitted bank"
                        )
                    any_masked = is_masked.any(dim=-1)
                    all_masked = is_masked.all(dim=-1)
                    partial_masked = any_masked & (~all_masked)
                    if bool(partial_masked.any().item()):
                        raise ValueError(
                            "AttentionMatchingLayerState cannot apply selective partial document mask "
                            "to original positions already merged into a compressed fitted bank"
                        )
                    if bool(all_masked.any().item()):
                        doc_mask = torch.where(
                            all_masked.unsqueeze(-1),
                            torch.full((H_kv, H_q // H_kv, q_len, c_fit), float("-inf"), dtype=torch.float32, device=device),
                            torch.zeros((H_kv, H_q // H_kv, q_len, c_fit), dtype=torch.float32, device=device),
                        )
            return pref_mask, doc_mask, tail_mask

        # Chunk-local or tail-window mask
        if m_len in (q_len, tail_total):
            tail_mask = _normalize_caller_attention_mask(
                attention_mask,
                q_len=q_len,
                past_len=past_tail,
                total_len=tail_total,
                num_kv_heads=H_kv,
                num_q_heads=H_q,
                device=device,
                start_abs=0,
            )
            return None, None, tail_mask

        return None, None, None

    def forward_attention(
        self,
        q_rope: torch.Tensor,
        k_rope: torch.Tensor,
        v: torch.Tensor,
        q_pre: Optional[torch.Tensor],
        k_pre: Optional[torch.Tensor],
        pos_ids: torch.Tensor,
        scaling: float,
        sdpa_fn: Callable,
        attn_module: torch.nn.Module,
        attention_mask: Optional[torch.Tensor],
        *,
        is_decode: bool = False,
        inv_freq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.phase != 1:
            raise RuntimeError(
                f"AttentionMatchingLayerState layer {self.layer_idx} cannot serve before document finalization "
                f"(phase={self.phase}). Use doc_then_query protocol."
            )

        device = k_rope.device
        orig_dtype = q_rope.dtype
        _, H_q, q_len, D = q_rope.shape
        H_kv = self.num_kv_heads
        G = H_q // H_kv
        p_len = self.prefix_slots
        c_fit = self.fitted_slots
        past_tail = self.tail_slots

        tail_k_all = k_rope if self.tail_k is None else torch.cat([self.tail_k, k_rope], dim=2)
        tail_v_all = v if self.tail_v is None else torch.cat([self.tail_v, v], dim=2)
        tail_total = int(tail_k_all.shape[2])
        W = self.live_tail_window

        q_g = q_rope[0].view(H_kv, G, q_len, D).to(torch.float32)
        tail_k_t = tail_k_all[0].to(torch.float32).transpose(1, 2).contiguous()  # [H_kv, D, tail_total]
        tail_v_f = tail_v_all[0].to(torch.float32)  # [H_kv, tail_total, D]

        v_parts: list[torch.Tensor] = []
        has_prefix = p_len > 0 and self.prefix_k is not None and self.prefix_v is not None
        if has_prefix:
            assert self.prefix_k is not None and self.prefix_v is not None
            pref_k_t = self.prefix_k[0].to(torch.float32).transpose(1, 2).contiguous()
            v_parts.append(self.prefix_v[0].to(torch.float32))
        else:
            pref_k_t = None

        has_doc = c_fit > 0 and self.doc_k is not None and self.doc_v is not None and self.doc_beta is not None
        if has_doc:
            assert self.doc_k is not None and self.doc_v is not None and self.doc_beta is not None
            doc_k_t = self.doc_k[0].to(torch.float32).transpose(1, 2).contiguous()  # [H_kv, D, c_fit]
            doc_beta_b = self.doc_beta[:, None, None, :].to(torch.float32)  # [H_kv, 1, 1, c_fit]
            v_parts.append(self.doc_v[0].to(torch.float32))
        else:
            doc_k_t = None
            doc_beta_b = None

        v_parts.append(tail_v_f)
        v_joint = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=1)
        total_k = p_len + c_fit + tail_total

        need_tail_mask = (q_len > 1) or (tail_total > W)
        t_idx_all = torch.arange(tail_total, device=device) if need_tail_mask else None

        caller_pref_mask, caller_doc_mask, caller_tail_mask = self._split_caller_mask(
            attention_mask,
            q_len=q_len,
            past_tail=past_tail,
            tail_total=tail_total,
            H_kv=H_kv,
            H_q=H_q,
            device=device,
        )

        out_chunks = []
        q_tile = 128
        for q0 in range(0, q_len, q_tile):
            q1 = min(q_len, q0 + q_tile)
            qt = q1 - q0
            q_blk = q_g[:, :, q0:q1, :].reshape(H_kv, G * qt, D)

            logit_parts: list[torch.Tensor] = []
            if has_prefix and pref_k_t is not None:
                pref_logits = torch.bmm(q_blk, pref_k_t).view(H_kv, G, qt, p_len) * float(scaling)
                if caller_pref_mask is not None:
                    pref_logits = pref_logits + caller_pref_mask[:, :, q0:q1, :]
                logit_parts.append(pref_logits)

            if has_doc and doc_k_t is not None and doc_beta_b is not None:
                # Apply learned log-mass bias AFTER model scaling, BEFORE joint softmax!
                doc_logits = torch.bmm(q_blk, doc_k_t).view(H_kv, G, qt, c_fit) * float(scaling) + doc_beta_b
                if caller_doc_mask is not None:
                    doc_logits = doc_logits + caller_doc_mask[:, :, q0:q1, :]
                logit_parts.append(doc_logits)

            tail_logits = torch.bmm(q_blk, tail_k_t).view(H_kv, G, qt, tail_total) * float(scaling)
            if caller_tail_mask is not None:
                tail_logits = tail_logits + caller_tail_mask[:, :, q0:q1, :]
            if need_tail_mask and t_idx_all is not None:
                q_idx = torch.arange(q0, q1, device=device) + past_tail
                invalid = t_idx_all.unsqueeze(0) > q_idx.unsqueeze(1)
                if tail_total > W:
                    expired = t_idx_all.unsqueeze(0) < (q_idx.unsqueeze(1) - W + 1)
                    invalid = invalid | expired
                tail_logits = tail_logits.masked_fill(invalid[None, None, :, :], float("-inf"))
            logit_parts.append(tail_logits)

            joint_logits = logit_parts[0] if len(logit_parts) == 1 else torch.cat(logit_parts, dim=-1)
            probs = torch.softmax(joint_logits, dim=-1)
            probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
            acc = torch.bmm(probs.reshape(H_kv, G * qt, total_k), v_joint).view(H_kv, G, qt, D)
            out_chunks.append(acc)

        out_full = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
        out_hf = out_full.reshape(H_q, q_len, D).transpose(0, 1).unsqueeze(0).contiguous().to(orig_dtype)

        # Commit exact live tail with row-correct FIFO cap W (prefix + fitted doc bank stay frozen!)
        if tail_total > W:
            drop = tail_total - W
            self.tail_k = _compact(tail_k_all[:, :, drop:, :])
            self.tail_v = _compact(tail_v_all[:, :, drop:, :])
            self.tail_evictions += drop
            self.compactions += 1
        else:
            self.tail_k = _compact(tail_k_all)
            self.tail_v = _compact(tail_v_all)

        self.committed_pos += q_len
        if self.state_meta.device != device:
            self.state_meta = torch.empty((2,), dtype=torch.int64, device=device)
            self.state_meta[1] = 1
        self.state_meta[0] = self.committed_pos

        if p_len + c_fit + tail_total > self.peak_kv_tokens:
            self.peak_kv_tokens = p_len + c_fit + tail_total
        self.last_active_read_bytes = (
            self.meta_fixed_bytes
            + p_len * self.tail_slot_bytes
            + c_fit * self.fitted_slot_bytes
            + tail_total * self.tail_slot_bytes
        )
        self._record_peak_live()
        return out_hf


# ==============================================================================
# Factory
# ==============================================================================


def create_layer_state(
    layer_idx: int,
    num_kv_heads: int,
    num_q_heads: int,
    head_dim: int,
    cfg: FoldPolicyConfig,
    budget: dict[str, Any],
) -> BaseLayerKVState:
    if cfg.method == "full_kv":
        return FullKVLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "streaming_llm":
        return StreamingLLMLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "streaming_rerotated":
        return StreamingRerotatedLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method in ("h2o_online", "h2o_age_norm"):
        return H2OOnlineLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "kvmerger_cosine":
        return KVMergerCosineLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "d2o_merge":
        return D2OMergeLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "kivi_2bit":
        return KIVI2BitLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "keydiff":
        return KeyDiffLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method in ("turboquant", "turboquant_fifo", "turboquant_l0_bf16", "turboquant_l0_bf16_fifo"):
        return TurboQuantLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "attention_matching":
        return AttentionMatchingLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method in ("h2o_q4", "h2o_q4_replay"):
        return H2OQ4LayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method in ("snapkv_pooled", "snapkv_maxpool5"):
        return SnapKVPooledLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.method == "quest_query_aware":
        return QuestQueryAwareLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.is_cf2_c2_elastic:
        return CF2Cycle2ElasticLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.is_cf2_c2_unified:
        return CF2Cycle2UnifiedLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.is_cf2_replay_only:
        return CF2ReplayOnlyLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.is_cf2_unified:
        return CF2Q4UnifiedLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.is_cf2_safe:
        return CF2SafeInt8LayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    if cfg.is_v2:
        return V2ContextFoldingLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
    return ContextFoldingLayerState(layer_idx, num_kv_heads, num_q_heads, head_dim, cfg, budget)
