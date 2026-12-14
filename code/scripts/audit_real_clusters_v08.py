#!/usr/bin/env python3
"""Context Folding v08 — Audit A: Independently Fitted 1D-GN CF-Count Causal Offline Cluster & Assigned-Survivor Audit.

Directly addresses Audit A (common-trace output L2 and Layer 0 witness mechanism):
  (1) Common fixed cluster trace (`cf2_c2c_no_replay`) comparing:
        - Full 4-band calibrated `cf2_c2c_calibrated` (2D GN on kappa_h, beta_h)
        - Independently fitted 1D-GN `cf2_c2c_countonly` (1D GN on beta_h_indep ONLY, fitted on the
          exact same clean newly-merged clusters & document calibration queries!)
        - Plain `log(n)`
        - Legacy coupled `beta_h` (shown explicitly to measure the v07 audit bias!)
      Evaluated on STRICTLY CAUSAL held-out query tokens (`q_pos >= doc_len`, completely disjoint
      from document calibration queries and strictly future to every document key!).
      Reports unweighted + attention-weighted log-mass error, per-document mean/std, attention TV
      distance, conditional value error, and common-trace attention-output relative L2 error!
  (2) Actual post-selection assigned-survivor audit (after simultaneous top-k removal):
        - Assigned-survivor feature distance `d(disp, assigned_surv)` vs pre-removal `d_min`
        - Simultaneous-removal coverage jump `d_assigned - d_min` & ratio
        - Assigned-survivor key norm ratio (`>=2`, `>=5`, p50/p90/p99)
        - Actual held-out query logit deviation `|z_member(q) - z_leader(q)|`
  (3) Explicit calibration scope separation:
        - `all_36_layers` event counts (confirming exact 1,456 on 4 docs x 2 heads x (7 + 35*5))
        - `eval_10_layers` event counts (416 on 4 docs x 2 heads x (7 + 9*5))
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.gpu_lock import GpuLock, cleanup_cuda
from benchmarks.runner import resolve_geometry_for_length
from benchmarks.tasks import generate_task_items
from src.baselines import CF2Cycle2UnifiedLayerState
from src.config import FoldPolicyConfig
from src.hf_patch import ContextFoldingRunner
from src.math_core import c2_bessel_psi_4band, c2_build_joint_features, c2_quenched_fw_cumulant
from src.quant_rht import dequantize_rht4_unrotated, rht_inverse


def _pcts(arr: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "count": int(a.size),
        "mean": float(np.mean(a)),
        "p50": float(np.quantile(a, 0.50)),
        "p90": float(np.quantile(a, 0.90)),
        "p99": float(np.quantile(a, 0.99)),
    }


def _weighted_mean(vals: list[float], weights: list[float]) -> float:
    if not vals:
        return 0.0
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ws = float(np.sum(w))
    return float(np.sum(v * w) / ws) if ws > 0.0 else float(np.mean(v))


@torch.inference_mode()
def run_audit_v08(
    model_name: str,
    n_docs: int,
    budget_pct: float,
    out_dir: Path,
    lock_path: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, trust_remote_code=True)
    items = generate_task_items(
        task="long_qa",
        split="val",
        target_length=4096,
        tokenizer=tokenizer,
        n_items=max(1, n_docs),
        use_chat_template=True,
    )[:n_docs]

    # Aggregated common-trace metrics (strictly causal held-out queries q_pos >= doc_len!)
    readout_names = ("cf_4band", "indep_countonly", "plain_logn", "coupled_beta_legacy")
    signed_err: dict[str, list[float]] = {k: [] for k in readout_names}
    abs_err: dict[str, list[float]] = {k: [] for k in readout_names}
    err_weights: list[float] = []  # true Full-KV cluster attention weight W_i(q)
    per_doc_abs_mean: dict[str, list[float]] = {k: [] for k in readout_names}
    per_doc_w_abs_mean: dict[str, list[float]] = {k: [] for k in readout_names}
    per_doc_attn_out_err: dict[str, list[float]] = {k: [] for k in readout_names}
    per_doc_attn_tv: dict[str, list[float]] = {k: [] for k in readout_names}
    common_trace_out_err_by_layer: dict[int, dict[str, list[float]]] = {}
    common_trace_tv_by_layer: dict[int, dict[str, list[float]]] = {}
    val_err_all: list[float] = []
    logit_dev_all: list[float] = []
    logit_dev_weights: list[float] = []
    final_cluster_sampled_count = 0
    final_cluster_query_samples = 0

    # Post-selection assigned-survivor audit metrics (after simultaneous top-k removal)
    assigned_total_pairs = 0
    assigned_d_min: list[float] = []
    assigned_d_surv: list[float] = []
    assigned_d_jump: list[float] = []
    assigned_jump_gt_1e4 = 0
    assigned_ratio_gt_2 = 0
    assigned_ratio_denom = 0
    assigned_norm_ratio: list[float] = []
    assigned_norm_ge2 = 0
    assigned_norm_ge5 = 0
    assigned_dmin_small_count = 0
    assigned_dmin_small_norm_ge2 = 0
    assigned_pair_val_err: list[float] = []
    assigned_pair_val_err_sum = 0.0
    assigned_pair_logit_dev: list[float] = []
    assigned_pair_logit_dev_sum = 0.0
    assigned_pair_logit_dev_count = 0
    assigned_pair_q_stride_per_doc = 8

    # Explicit scope separation for calibration events!
    cal_scope_all36 = {"clean_heads": 0, "fallback_heads": 0, "total_head_events": 0, "compaction_calls": 0}
    cal_scope_eval10 = {"clean_heads": 0, "fallback_heads": 0, "total_head_events": 0, "compaction_calls": 0}

    beta_comparison_diffs: list[float] = []
    m_values: list[int] = []

    t0 = time.perf_counter()
    with GpuLock(lock_path=lock_path, label="audit_real_clusters_v08"):
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=True,
        ).to("cuda")
        model.eval()

        num_layers = int(model.config.num_hidden_layers)
        num_q_heads = int(model.config.num_attention_heads)
        num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_q_heads))
        head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // num_q_heads))
        G = num_q_heads // num_kv_heads
        scaling = 1.0 / math.sqrt(head_dim)

        eval_layers = sorted({0, 1, 4, 8, 12, 17, 22, 28, 32, num_layers - 1})
        eval_layer_set = set(eval_layers)
        for li in eval_layers:
            common_trace_out_err_by_layer[li] = {k: [] for k in readout_names}
            common_trace_tv_by_layer[li] = {k: [] for k in readout_names}

        geom = resolve_geometry_for_length(
            method="cf2_c2c_no_replay",
            target_length=4096,
            budget_pct=budget_pct,
            n_sink=16,
            window=512,
            page_size=128,
            span_len=24,
            spans_per_page=3,
            sparse_cap_override=None,
        )
        cfg_cf = FoldPolicyConfig(
            method="cf2_c2c_no_replay",
            n_sink=geom["n_sink"],
            window=geom["window"],
            strict_byte_match=True,
            target_budget_tokens=geom["target_budget_tokens"],
            alpha=1.0,
        )
        cfg_full = FoldPolicyConfig(method="full_kv")

        for doc_i, item in enumerate(items):
            doc_ids = torch.tensor([item.doc_ids], dtype=torch.long, device="cuda")
            q_ids = torch.tensor([item.query_ids], dtype=torch.long, device="cuda")
            doc_len = int(doc_ids.shape[1])
            q_len_heldout = int(q_ids.shape[1])

            # ---- Pass 1: Full-KV Reference on strictly causal held-out query tokens (q_pos >= doc_len) ----
            ref_k_doc: dict[int, torch.Tensor] = {}
            ref_v_doc: dict[int, torch.Tensor] = {}
            ref_q_held: dict[int, torch.Tensor] = {}

            with ContextFoldingRunner(model, tokenizer, cfg_full) as r_full:
                for li in eval_layers:
                    st = r_full.layer_states[li]
                    orig_fwd = st.forward_attention

                    def _make_ref_wrap(layer_id: int, orig_fn):
                        def _wrapped(*args, **kwargs):
                            out = orig_fn(*args, **kwargs)
                            q_rope = kwargs["q_rope"] if "q_rope" in kwargs else args[0]
                            pos_ids = kwargs["pos_ids"] if "pos_ids" in kwargs else args[5]
                            p0 = int(pos_ids[0].item())
                            p1 = p0 + int(q_rope.shape[2])
                            # Capture ONLY strictly causal held-out query positions >= doc_len!
                            if p1 > doc_len:
                                lo = max(0, doc_len - p0)
                                q_sl = q_rope[0, :, lo:, :].detach().to("cpu", dtype=torch.float32)
                                ref_q_held[layer_id] = (
                                    q_sl if layer_id not in ref_q_held else torch.cat([ref_q_held[layer_id], q_sl], dim=1)
                                )
                            return out
                        return _wrapped

                    st.forward_attention = _make_ref_wrap(li, orig_fwd)

                r_full.reset_cache()
                r_full._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False)
                for li in eval_layers:
                    st = r_full.layer_states[li]
                    ref_k_doc[li] = st.k_cache[0].detach().to("cpu", dtype=torch.float32)
                    ref_v_doc[li] = st.v_cache[0].detach().to("cpu", dtype=torch.float32)
                r_full._prefill_chunks(q_ids, start_pos=doc_len, chunk_size=512, need_last_logits=False)

            # ---- Pass 2: Common fixed cluster trace (`cf2_c2c_no_replay`) + parallel independent 1D-GN beta fit ----
            lineage: dict[int, list[dict[int, list[int]]]] = {
                li: [{p: [p] for p in range(doc_len)} for _ in range(num_kv_heads)]
                for li in eval_layers
            }
            indep_beta_by_layer: dict[int, torch.Tensor] = {
                li: torch.zeros((num_kv_heads,), device="cuda", dtype=torch.float32)
                for li in eval_layers
            }

            with ContextFoldingRunner(model, tokenizer, cfg_cf) as r_cf:
                for li, st in enumerate(r_cf.layer_states):
                    assert isinstance(st, CF2Cycle2UnifiedLayerState)

                    # Hook 1: Exact cluster lineage on eval_layers
                    if li in eval_layer_set:
                        def _make_merge_hook(layer_id: int):
                            def _hook(disp_abs: torch.Tensor, tgt_abs: torch.Tensor, _disp_n: torch.Tensor) -> None:
                                da = disp_abs.detach().cpu().tolist()
                                ta = tgt_abs.detach().cpu().tolist()
                                for h in range(num_kv_heads):
                                    lin_h = lineage[layer_id][h]
                                    for d_p, t_p in zip(da[h], ta[h]):
                                        members = lin_h.pop(int(d_p), [int(d_p)])
                                        lin_h.setdefault(int(t_p), [int(t_p)]).extend(members)
                            return _hook
                        st._diag_merge_hook = _make_merge_hook(li)

                    # Hook 2: Calibration scope counts (ALL 36 layers vs EVAL 10 layers) + parallel independent 1D-GN!
                    orig_cal = st._update_slot_calib_online

                    def _make_cal_wrap(layer_st: CF2Cycle2UnifiedLayerState, layer_id: int, orig_fn):
                        def _wrapped(q_cal_tilde, surv_k, disp_k, surv_n, disp_n, surv_n_new, tgt, new_r2, disp_e_band, surv_spr_new, n_coh):
                            if layer_st.is_calibrated and not layer_st._doc_ended and layer_st.beta_h is not None:
                                dev = q_cal_tilde.device
                                H_k, G_q, Q_c, d_h = q_cal_tilde.shape
                                n_kp = int(surv_k.shape[1])
                                disp_is_multi = (disp_n > 1).to(torch.int32)
                                recv_multi = torch.zeros((H_k, n_kp), device=dev, dtype=torch.int32)
                                recv_multi.scatter_add_(1, tgt, disp_is_multi)
                                clean_surv = (surv_n == 1) & (surv_n_new > 1) & (recv_multi == 0)
                                clean_disp = torch.gather(clean_surv, 1, tgt) & (disp_n == 1)
                                use_clean = clean_surv.sum(dim=-1) >= 8
                                n_cl = int(use_clean.sum().item())
                                n_fb = int(H_k - n_cl)

                                cal_scope_all36["clean_heads"] += n_cl
                                cal_scope_all36["fallback_heads"] += n_fb
                                cal_scope_all36["total_head_events"] += H_k
                                cal_scope_all36["compaction_calls"] += 1
                                if layer_id in eval_layer_set:
                                    cal_scope_eval10["clean_heads"] += n_cl
                                    cal_scope_eval10["fallback_heads"] += n_fb
                                    cal_scope_eval10["total_head_events"] += H_k
                                    cal_scope_eval10["compaction_calls"] += 1

                                    # Exact parallel independent 1D-GN fit (matches cf2_c2c_countonly line-for-line!)
                                    q_flat = q_cal_tilde.reshape(H_k, G_q * Q_c, d_h)
                                    surv_logits = torch.bmm(q_flat, surv_k.transpose(1, 2)).view(H_k, G_q, Q_c, n_kp)
                                    disp_logits = torch.bmm(q_flat, disp_k.transpose(1, 2)).view(H_k, G_q, Q_c, int(disp_k.shape[1]))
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
                                    m_g_s = (surv_n_new - 1).clamp(min=1).to(torch.float32)[:, None, None, :]
                                    log_m_s = torch.log(m_g_s)
                                    b_ref = indep_beta_by_layer[layer_id]
                                    b_cur = b_ref.clone()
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
                                    w_ema = max(0.35, 1.0 / float(layer_st.compactions + 1))
                                    b_new = ((1.0 - w_ema) * b_ref + w_ema * b_cur).clamp(min=-1.5, max=1.0)
                                    b_ref.copy_(torch.where(use_clean, b_new, b_ref))
                            return orig_fn(q_cal_tilde, surv_k, disp_k, surv_n, disp_n, surv_n_new, tgt, new_r2, disp_e_band, surv_spr_new, n_coh)
                        return _wrapped

                    st._update_slot_calib_online = _make_cal_wrap(st, li, orig_cal)

                    # Hook 3: Post-selection assigned-survivor audit on eval_layers!
                    if li in eval_layer_set:
                        orig_evict = st._evict_local_unified
                        # Pre-slice strictly causal held-out queries & doc mean ||v|| for true pair-level audit!
                        q_held_li = ref_q_held[li]  # [H_q, Q_held, D]
                        q_step_li = max(1, int(q_held_li.shape[1]) // assigned_pair_q_stride_per_doc)
                        q_sub_li = q_held_li[:, ::q_step_li, :][:, :assigned_pair_q_stride_per_doc, :].view(
                            num_kv_heads, G, -1, head_dim
                        ).to("cuda") * scaling  # [H_kv, G, Q_sub, D]
                        q_sub_flat_li = q_sub_li.reshape(num_kv_heads, -1, head_dim)  # [H_kv, G*Q_sub, D]
                        mean_v_norm_li = torch.linalg.vector_norm(ref_v_doc[li].to("cuda"), dim=-1).mean(dim=-1).clamp(min=1e-6)  # [H_kv]

                        def _make_evict_wrap(layer_st: CF2Cycle2UnifiedLayerState, layer_id: int, orig_fn, q_sub_flat=q_sub_flat_li, mv_norm=mean_v_norm_li):
                            def _wrapped(target_local: int, q_cal_tilde=None, scaling: float = 1.0):
                                nonlocal assigned_total_pairs, assigned_jump_gt_1e4, assigned_ratio_gt_2
                                nonlocal assigned_ratio_denom, assigned_norm_ge2, assigned_norm_ge5
                                nonlocal assigned_dmin_small_count, assigned_dmin_small_norm_ge2
                                nonlocal assigned_pair_val_err_sum, assigned_pair_logit_dev_sum, assigned_pair_logit_dev_count
                                if layer_st.local_k is not None and layer_st.slot_cap > 0:
                                    loc_len = int(layer_st.local_k.shape[2])
                                    n_move = loc_len - target_local
                                    old_len = layer_st.active_slot_len
                                    tot_cand = old_len + n_move
                                    if n_move > 0 and tot_cand > layer_st.slot_cap:
                                        mk_s = layer_st.local_k[:, :, :n_move, :]
                                        mv_s = layer_st.local_v[:, :, :n_move, :]
                                        ms = layer_st.local_score[:, :n_move]
                                        me = layer_st.local_exp[:, :n_move]
                                        if layer_st.use_q4:
                                            mk_u = rht_inverse(mk_s[0].float(), layer_id=layer_id, stream=0)
                                            mv_u = rht_inverse(mv_s[0].float(), layer_id=layer_id, stream=1)
                                            if old_len > 0 and layer_st.slot_k_q4 is not None:
                                                ok_u = dequantize_rht4_unrotated(layer_st.slot_k_q4, layer_st.slot_k_scale, layer_id=layer_id, stream=0)
                                                ov_u = dequantize_rht4_unrotated(layer_st.slot_v_q4, layer_st.slot_v_scale, layer_id=layer_id, stream=1)
                                                K_c = torch.cat([ok_u, mk_u], dim=1)
                                                V_c = torch.cat([ov_u, mv_u], dim=1)
                                                n_c = torch.cat([layer_st.slot_n, torch.ones((num_kv_heads, n_move), device=K_c.device, dtype=torch.int32)], dim=1)
                                                sc_c = torch.cat([layer_st.slot_score, ms], dim=1)
                                                exp_c = torch.cat([layer_st.slot_exp, me], dim=1)
                                            else:
                                                K_c, V_c = mk_u, mv_u
                                                n_c = torch.ones((num_kv_heads, n_move), device=K_c.device, dtype=torch.int32)
                                                sc_c, exp_c = ms, me
                                        else:
                                            mk_u, mv_u = mk_s[0].float(), mv_s[0].float()
                                            if old_len > 0 and layer_st.slot_k_bf16 is not None:
                                                K_c = torch.cat([layer_st.slot_k_bf16[0].float(), mk_u], dim=1)
                                                V_c = torch.cat([layer_st.slot_v_bf16[0].float(), mv_u], dim=1)
                                                n_c = torch.cat([layer_st.slot_n, torch.ones((num_kv_heads, n_move), device=K_c.device, dtype=torch.int32)], dim=1)
                                                sc_c = torch.cat([layer_st.slot_score, ms], dim=1)
                                                exp_c = torch.cat([layer_st.slot_exp, me], dim=1)
                                            else:
                                                K_c, V_c = mk_u, mv_u
                                                n_c = torch.ones((num_kv_heads, n_move), device=K_c.device, dtype=torch.int32)
                                                sc_c, exp_c = ms, me
                                        layer_st._ensure_stats(K_c.device)
                                        # Replicate exact v_rms2 + n_coh update state for faithful post-selection assignment
                                        next_start = layer_st.n_sink if layer_st.fold_watermark == 0 else layer_st.fold_watermark
                                        span = max(64, int(next_start + n_move) - int(layer_st.n_sink))
                                        from src.math_core import compute_dynamic_n_coh
                                        n_coh_c = compute_dynamic_n_coh(head_dim // 2, span, inv_freq=layer_st._last_inv_freq)
                                        v2_b = (mv_u * mv_u).mean(dim=(1, 2)).clamp(min=1e-6)
                                        v_rms2_c = layer_st.v_rms2 * 0.85 + 0.15 * v2_b
                                        U_c = c2_build_joint_features(K_c, V_c, layer_st.q_energy, v_rms2_c, n_coh_c, alpha_v=1.0, lambda_r=0.5)
                                        d_min_all = layer_st._pairwise_nearest_other(U_c)
                                        is_pin = exp_c < 0
                                        e_abs = torch.where(is_pin, (-1 - exp_c), exp_c).to(torch.float64).clamp(min=1.0)
                                        rho = sc_c.to(torch.float64) / e_abs
                                        m_rho = rho.mean(dim=-1, keepdim=True).clamp(min=1e-6)
                                        price = ((rho + m_rho) * n_c.to(torch.float64) * d_min_all.to(torch.float64)).masked_fill(is_pin, float("inf"))
                                        n_keep = layer_st.slot_cap
                                        n_disp = tot_cand - n_keep
                                        disp_idx = torch.topk(price, k=n_disp, dim=-1, largest=False, sorted=False).indices
                                        keep_mask = torch.ones((num_kv_heads, tot_cand), device=K_c.device, dtype=torch.bool)
                                        keep_mask.scatter_(1, disp_idx, False)
                                        surv_idx = torch.topk(keep_mask.to(torch.int8), k=n_keep, dim=-1, largest=True, sorted=False).indices

                                        d_feat = int(U_c.shape[-1])
                                        U_disp = torch.gather(U_c, 1, disp_idx.unsqueeze(-1).expand(num_kv_heads, n_disp, d_feat))
                                        U_surv = torch.gather(U_c, 1, surv_idx.unsqueeze(-1).expand(num_kv_heads, n_keep, d_feat))
                                        Ud2 = (U_disp * U_disp).sum(dim=-1, keepdim=True)
                                        Us2 = (U_surv * U_surv).sum(dim=-1).unsqueeze(1)
                                        D_ds = (Ud2 + Us2 - 2.0 * torch.bmm(U_disp, U_surv.transpose(1, 2))).clamp(min=0.0)
                                        d_ass_v, tgt_s = D_ds.min(dim=-1)
                                        d_min_disp = torch.gather(d_min_all, 1, disp_idx)
                                        jump = (d_ass_v - d_min_disp).clamp(min=0.0)

                                        kn_all = torch.linalg.vector_norm(K_c, dim=-1).clamp(min=1e-6)
                                        kn_disp = torch.gather(kn_all, 1, disp_idx)
                                        kn_surv = torch.gather(torch.gather(kn_all, 1, surv_idx), 1, tgt_s)
                                        nr = torch.maximum(kn_disp / kn_surv, kn_surv / kn_disp)

                                        # True pair-level assigned (disp -> surv) value distance & held-out query logit deviation!
                                        surv_orig_idx = torch.gather(surv_idx, 1, tgt_s)  # [H_kv, n_disp]
                                        K_disp_p = torch.gather(K_c, 1, disp_idx.unsqueeze(-1).expand(num_kv_heads, n_disp, head_dim))
                                        K_surv_p = torch.gather(K_c, 1, surv_orig_idx.unsqueeze(-1).expand(num_kv_heads, n_disp, head_dim))
                                        V_disp_p = torch.gather(V_c, 1, disp_idx.unsqueeze(-1).expand(num_kv_heads, n_disp, head_dim))
                                        V_surv_p = torch.gather(V_c, 1, surv_orig_idx.unsqueeze(-1).expand(num_kv_heads, n_disp, head_dim))

                                        pair_v_err = torch.linalg.vector_norm(V_disp_p - V_surv_p, dim=-1) / mv_norm.unsqueeze(-1)  # [H_kv, n_disp]
                                        assigned_pair_val_err_sum += float(pair_v_err.sum().item())
                                        assigned_pair_val_err.extend(pair_v_err.reshape(-1)[::4].cpu().tolist())

                                        dk_pair = K_disp_p - K_surv_p  # [H_kv, n_disp, head_dim]
                                        pair_ldev = torch.bmm(q_sub_flat, dk_pair.transpose(1, 2)).abs()  # [H_kv, G*Q_sub, n_disp]
                                        assigned_pair_logit_dev_sum += float(pair_ldev.sum().item())
                                        assigned_pair_logit_dev_count += int(pair_ldev.numel())
                                        assigned_pair_logit_dev.extend(pair_ldev.reshape(-1)[::32].cpu().tolist())

                                        assigned_total_pairs += int(d_ass_v.numel())
                                        assigned_jump_gt_1e4 += int((jump > 1e-4).sum().item())
                                        pos_dmin = d_min_disp > 1e-6
                                        assigned_ratio_denom += int(pos_dmin.sum().item())
                                        if bool(pos_dmin.any().item()):
                                            assigned_ratio_gt_2 += int((d_ass_v[pos_dmin] > 2.0 * d_min_disp[pos_dmin]).sum().item())
                                        assigned_norm_ge2 += int((nr >= 2.0).sum().item())
                                        assigned_norm_ge5 += int((nr >= 5.0).sum().item())
                                        sm_m = d_min_disp < 1e-4
                                        assigned_dmin_small_count += int(sm_m.sum().item())
                                        if bool(sm_m.any().item()):
                                            assigned_dmin_small_norm_ge2 += int((nr[sm_m] >= 2.0).sum().item())

                                        # Subsample stride 4 for compact quantile arrays
                                        assigned_d_min.extend(d_min_disp.reshape(-1)[::4].cpu().tolist())
                                        assigned_d_surv.extend(d_ass_v.reshape(-1)[::4].cpu().tolist())
                                        assigned_d_jump.extend(jump.reshape(-1)[::4].cpu().tolist())
                                        assigned_norm_ratio.extend(nr.reshape(-1)[::4].cpu().tolist())
                                return orig_fn(target_local, q_cal_tilde=q_cal_tilde, scaling=scaling)
                            return _wrapped

                        st._evict_local_unified = _make_evict_wrap(st, li, orig_evict)

                r_cf.reset_cache()
                r_cf._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False)
                for st in r_cf.layer_states:
                    st.on_doc_end()

                # Capture post-document frozen state on eval_layers
                doc_snapshots: dict[int, dict[str, Any]] = {}
                for li in eval_layers:
                    st = r_cf.layer_states[li]
                    assert isinstance(st, CF2Cycle2UnifiedLayerState)
                    if st.use_q4:
                        k_slots = dequantize_rht4_unrotated(st.slot_k_q4, st.slot_k_scale, layer_id=li, stream=0).detach().cpu()
                        v_slots = dequantize_rht4_unrotated(st.slot_v_q4, st.slot_v_scale, layer_id=li, stream=1).detach().cpu()
                        sk = rht_inverse(st.sink_k[0].float(), layer_id=li, stream=0).detach().cpu()
                        sv = rht_inverse(st.sink_v[0].float(), layer_id=li, stream=1).detach().cpu()
                        lk = rht_inverse(st.local_k[0].float(), layer_id=li, stream=0).detach().cpu()
                        lv = rht_inverse(st.local_v[0].float(), layer_id=li, stream=1).detach().cpu()
                    else:
                        k_slots = st.slot_k_bf16[0].detach().float().cpu()
                        v_slots = st.slot_v_bf16[0].detach().float().cpu()
                        sk = st.sink_k[0].detach().float().cpu()
                        sv = st.sink_v[0].detach().float().cpu()
                        lk = st.local_k[0].detach().float().cpu()
                        lv = st.local_v[0].detach().float().cpu()
                    b_full = st.beta_h.detach().cpu()
                    b_ind = indep_beta_by_layer[li].detach().cpu()
                    beta_comparison_diffs.extend((b_ind - b_full).abs().tolist())
                    doc_snapshots[li] = {
                        "k_slots": k_slots,
                        "v_slots": v_slots,
                        "sink_k": sk,
                        "sink_v": sv,
                        "local_k": lk,
                        "local_v": lv,
                        "slot_n": st.slot_n.detach().cpu(),
                        "slot_abs": st._tag16_to_abs_pos(st.slot_pos_tag, st.committed_pos).detach().cpu(),
                        "slot_spr": st.slot_pos_spread.detach().cpu(),
                        "slot_r2": st.slot_r2_band.detach().float().cpu(),
                        "plane_shape": st.plane_shape.detach().cpu(),
                        "kappa_h": st.kappa_h.detach().cpu(),
                        "beta_h": b_full,
                        "indep_beta_h": b_ind,
                        "n_coh": st._current_n_coh(),
                        "omega_ref": st._omega_hi_ref(st._current_n_coh()),
                    }

            # ---- Strictly Causal Common-Trace Evaluation on Held-Out Queries (q_pos >= doc_len) ----
            doc_abs: dict[str, list[float]] = {k: [] for k in readout_names}
            doc_w: list[float] = []
            doc_out_err: dict[str, list[float]] = {k: [] for k in readout_names}
            doc_tv: dict[str, list[float]] = {k: [] for k in readout_names}

            for li in eval_layers:
                K_full = ref_k_doc[li].to("cuda")   # [H_kv, doc_len, D]
                V_full = ref_v_doc[li].to("cuda")
                Q_ev = ref_q_held[li].to("cuda")    # [H_q, Q_held, D], ALL positions strictly >= doc_len!
                Q_len = int(Q_ev.shape[1])
                Q_g = Q_ev.view(num_kv_heads, G, Q_len, head_dim) * scaling
                q_flat = Q_g.reshape(num_kv_heads, G * Q_len, head_dim)

                # Full-KV exact document attention on these strictly causal held-out queries!
                Z_full = torch.bmm(q_flat, K_full.transpose(1, 2)).view(num_kv_heads, G, Q_len, doc_len)
                logZ_full_tot = torch.logsumexp(Z_full, dim=-1)  # [H_kv, G, Q_len]
                probs_full = torch.softmax(Z_full, dim=-1)
                out_full_doc = torch.bmm(probs_full.reshape(num_kv_heads, G * Q_len, doc_len), V_full).view(
                    num_kv_heads, G, Q_len, head_dim
                )
                mean_v_norm = torch.linalg.vector_norm(V_full, dim=-1).mean(dim=-1)

                snap = doc_snapshots[li]
                k_sl = snap["k_slots"].to("cuda")
                v_sl = snap["v_slots"].to("cuda")
                sk = snap["sink_k"].to("cuda")
                sv = snap["sink_v"].to("cuda")
                lk = snap["local_k"].to("cuda")
                lv = snap["local_v"].to("cuda")
                s_n = snap["slot_n"].to("cuda")
                s_abs = snap["slot_abs"]
                s_spr = snap["slot_spr"].to("cuda")
                s_r2 = snap["slot_r2"].to("cuda")
                p_shape = snap["plane_shape"].to("cuda")
                kap = snap["kappa_h"].to("cuda")[:, None, None, None]
                bet_full = snap["beta_h"].to("cuda")[:, None, None, None]
                bet_ind = snap["indep_beta_h"].to("cuda")[:, None, None, None]
                n_coh = int(snap["n_coh"])
                omega_ref = float(snap["omega_ref"])
                half = head_dim // 2
                split = max(0, half - n_coh)

                q_inc = torch.zeros_like(Q_g)
                if split > 0:
                    q_inc[..., :split] = Q_g[..., :split]
                    q_inc[..., half : half + split] = Q_g[..., half : half + split]
                psi_raw, hoeff = c2_bessel_psi_4band(q_inc, s_r2, p_shape, r_is_r2=True)
                g_gate = (1.0 - torch.exp(-0.5 * ((omega_ref * s_spr.float()) ** 2).clamp(max=80.0)))[:, None, None, :]
                psi_k = torch.minimum(psi_raw * g_gate * kap, hoeff).clamp(min=0.0, max=6.0)
                m_g = (s_n - 1).clamp(min=1).float()[:, None, None, :]
                psi_eff = c2_quenched_fw_cumulant(psi_k, m_g)
                q_inc_dot = torch.bmm(q_inc.reshape(num_kv_heads, G * Q_len, head_dim), k_sl.transpose(1, 2)).view(
                    num_kv_heads, G, Q_len, -1
                )
                is_multi = (s_n > 1)[:, None, None, :]

                biases: dict[str, torch.Tensor] = {
                    "cf_4band": F.softplus((psi_eff + torch.log(m_g) + bet_full - q_inc_dot * g_gate).clamp(-40.0, 40.0)).masked_fill(~is_multi, 0.0),
                    "indep_countonly": F.softplus((torch.log(m_g) + bet_ind).clamp(-40.0, 40.0)).masked_fill(~is_multi, 0.0),
                    "plain_logn": torch.log(s_n.clamp(min=1).float())[:, None, None, :].masked_fill(~is_multi, 0.0),
                    "coupled_beta_legacy": F.softplus((torch.log(m_g) + bet_full).clamp(-40.0, 40.0)).masked_fill(~is_multi, 0.0),
                }

                # Common-trace full-document attention output & TV distance over [sinks, slots, local]!
                K_cf_all = torch.cat([sk, k_sl, lk], dim=1)
                V_cf_all = torch.cat([sv, v_sl, lv], dim=1)
                n_sk = int(sk.shape[1])
                n_sl = int(k_sl.shape[1])
                n_lk = int(lk.shape[1])
                base_logits = torch.bmm(q_flat, K_cf_all.transpose(1, 2)).view(num_kv_heads, G, Q_len, -1)

                # Compute exact Full-KV aggregated mass per compressed slot [sinks, slots, local] for TV distance!
                true_slot_mass = torch.zeros((num_kv_heads, G, Q_len, n_sk + n_sl + n_lk), device="cuda", dtype=torch.float32)
                true_slot_mass[:, :, :, :n_sk] = probs_full[:, :, :, :n_sk]
                true_slot_mass[:, :, :, n_sk + n_sl :] = probs_full[:, :, :, doc_len - n_lk :]
                for h in range(num_kv_heads):
                    lin_h = lineage[li][h]
                    sabs_h = s_abs[h].tolist()
                    sn_h = s_n[h].cpu().tolist()
                    for idx, (lp, nv) in enumerate(zip(sabs_h, sn_h)):
                        mem = lin_h.get(int(lp), [int(lp)])
                        if len(mem) == 1:
                            true_slot_mass[h, :, :, n_sk + idx] = probs_full[h, :, :, mem[0]]
                        else:
                            mem_t = torch.tensor(mem, device="cuda", dtype=torch.long)
                            true_slot_mass[h, :, :, n_sk + idx] = probs_full[h, :, :, mem_t].sum(dim=-1)

                ref_out_norm = torch.linalg.vector_norm(out_full_doc.reshape(-1, head_dim), dim=-1).clamp(min=1e-6)
                for rname in readout_names:
                    l_r = base_logits.clone()
                    l_r[:, :, :, n_sk : n_sk + n_sl].add_(biases[rname])
                    p_r = torch.softmax(l_r, dim=-1)
                    out_r = torch.bmm(p_r.reshape(num_kv_heads, G * Q_len, -1), V_cf_all).view(num_kv_heads, G, Q_len, head_dim)
                    rel_e = (torch.linalg.vector_norm((out_r - out_full_doc).reshape(-1, head_dim), dim=-1) / ref_out_norm).cpu().tolist()
                    tv = (0.5 * (p_r - true_slot_mass).abs().sum(dim=-1)).reshape(-1).cpu().tolist()
                    common_trace_out_err_by_layer[li][rname].extend(rel_e)
                    common_trace_tv_by_layer[li][rname].extend(tv)
                    doc_out_err[rname].extend(rel_e)
                    doc_tv[rname].extend(tv)

                # Per-cluster mass error, attention weight, conditional value error, and member logit deviation!
                for h in range(num_kv_heads):
                    lin_h = lineage[li][h]
                    sn_h = s_n[h].cpu().tolist()
                    sabs_h = s_abs[h].tolist()
                    multi_indices = [idx for idx, nv in enumerate(sn_h) if nv > 1]
                    for idx in multi_indices:
                        m_values.append(int(sn_h[idx]) - 1)
                    step = max(1, len(multi_indices) // 64)
                    sampled = multi_indices[::step][:64]
                    mv_n = float(mean_v_norm[h].item())
                    for idx in sampled:
                        leader_p = int(sabs_h[idx])
                        members = lin_h.get(leader_p)
                        if not members or len(members) != int(sn_h[idx]):
                            continue
                        mem_t = torch.tensor(members, device="cuda", dtype=torch.long)
                        z_mem = Z_full[h][:, :, mem_t]  # [G, Q_len, n_i]
                        lse_true = torch.logsumexp(z_mem, dim=-1)  # [G, Q_len]
                        w_cluster = torch.exp((lse_true - logZ_full_tot[h]).clamp(min=-40.0, max=0.0))  # [G, Q_len]
                        z_lead_q = torch.matmul(Q_g[h], k_sl[h, idx])  # [G, Q_len]
                        true_delta = lse_true - z_lead_q

                        # Actual final-cluster mean-over-members logit deviation mean_{j in C} |z_j(q) - z_leader(q)|
                        final_cluster_sampled_count += 1
                        ldev = (z_mem - z_lead_q.unsqueeze(-1)).abs().mean(dim=-1).reshape(-1)
                        w_flat = w_cluster.reshape(-1)
                        w_l = w_flat[::4].cpu().tolist()
                        final_cluster_query_samples += len(w_l)
                        logit_dev_all.extend(ldev[::4].cpu().tolist())
                        logit_dev_weights.extend(w_l)
                        err_weights.extend(w_l)
                        doc_w.extend(w_l)

                        for rname in readout_names:
                            pred_b = biases[rname][h, :, :, idx]
                            e_flat = (pred_b - true_delta).reshape(-1)[::4].cpu().tolist()
                            signed_err[rname].extend(e_flat)
                            ae = [abs(x) for x in e_flat]
                            abs_err[rname].extend(ae)
                            doc_abs[rname].extend(ae)

                        # Conditional value error
                        w_mem = torch.softmax(z_mem, dim=-1)
                        v_bar = torch.matmul(w_mem, V_full[h, mem_t, :])
                        v_lead = v_sl[h, idx, :]
                        v_err = (torch.linalg.vector_norm(v_bar - v_lead, dim=-1) / max(mv_n, 1e-6)).reshape(-1)[::4].cpu().tolist()
                        val_err_all.extend(v_err)

                del K_full, V_full, Q_ev, Q_g, Z_full, probs_full
                torch.cuda.empty_cache()

            for rname in readout_names:
                per_doc_abs_mean[rname].append(float(np.mean(doc_abs[rname])) if doc_abs[rname] else 0.0)
                per_doc_w_abs_mean[rname].append(_weighted_mean(doc_abs[rname], doc_w))
                per_doc_attn_out_err[rname].append(float(np.mean(doc_out_err[rname])) if doc_out_err[rname] else 0.0)
                per_doc_attn_tv[rname].append(float(np.mean(doc_tv[rname])) if doc_tv[rname] else 0.0)

            print(f"[audit_v08] doc {doc_i + 1}/{len(items)} ({item.item_id}, doc_len={doc_len}, heldout_q={q_len_heldout}) done in {time.perf_counter() - t0:.1f}s")

        del model
        cleanup_cuda()

    report: dict[str, Any] = {
        "model": model_name,
        "split": "val",
        "n_docs": len(items),
        "budget_pct": budget_pct,
        "eval_layers": eval_layers,
        "query_protocol": "strictly_causal_heldout_query_ids_only (q_pos >= doc_len, disjoint from document calibration queries)",
        "wall_sec": round(time.perf_counter() - t0, 2),
        "calibration_scope_separation": {
            "all_36_layers": cal_scope_all36,
            "eval_10_layers": cal_scope_eval10,
            "beta_indep_vs_beta_4band_abs_diff": _pcts(beta_comparison_diffs),
        },
        "common_fixed_cluster_trace": {
            rname: {
                "signed_log_mass_err": _pcts(signed_err[rname]),
                "abs_log_mass_err": _pcts(abs_err[rname]),
                "attn_weighted_abs_log_mass_err": _weighted_mean(abs_err[rname], err_weights),
                "attn_weighted_signed_log_mass_err": _weighted_mean(signed_err[rname], err_weights),
                "per_doc_abs_mean": {
                    "values": per_doc_abs_mean[rname],
                    "mean": float(np.mean(per_doc_abs_mean[rname])),
                    "std": float(np.std(per_doc_abs_mean[rname])),
                },
                "per_doc_attn_weighted_abs_mean": {
                    "values": per_doc_w_abs_mean[rname],
                    "mean": float(np.mean(per_doc_w_abs_mean[rname])),
                    "std": float(np.std(per_doc_w_abs_mean[rname])),
                },
                "common_trace_attn_out_rel_err": {
                    "per_doc_values": per_doc_attn_out_err[rname],
                    "mean": float(np.mean(per_doc_attn_out_err[rname])),
                    "std": float(np.std(per_doc_attn_out_err[rname])),
                },
                "common_trace_attn_tv_dist": {
                    "per_doc_values": per_doc_attn_tv[rname],
                    "mean": float(np.mean(per_doc_attn_tv[rname])),
                    "std": float(np.std(per_doc_attn_tv[rname])),
                },
            }
            for rname in readout_names
        },
        "final_cluster_diagnostics": {
            "sampling_scope": "Up to 64 final multi-member clusters per (doc, eval_layer, kv_head), stride-4 over held-out (GQA head x query_pos) pairs",
            "n_sampled_final_clusters": int(final_cluster_sampled_count),
            "n_query_cluster_samples": int(final_cluster_query_samples),
            "mean_over_members_logit_deviation": {
                "aggregation": "mean_{j in cluster} |z_j(q) - z_leader(q)| per sampled final cluster & held-out query",
                "unweighted": _pcts(logit_dev_all),
                "attn_weighted_mean": _weighted_mean(logit_dev_all, logit_dev_weights),
            },
            "conditional_value_error_norm": {
                "aggregation": "||v_bar(q) - v_leader|| / mean||v_doc|| per sampled final cluster & held-out query",
                "stats": _pcts(val_err_all),
            },
        },
        "assigned_survivor_post_selection_audit": {
            "total_assigned_pairs": assigned_total_pairs,
            "quantile_sampling_note": "Exact counts/fractions/means computed over 100% of assigned pairs; quantiles over stride-4 pair subsample (stride-32 for pair x query logit dev).",
            "d_min_pre_removal": _pcts(assigned_d_min),
            "d_assigned_post_selection": _pcts(assigned_d_surv),
            "d_jump_post_minus_pre": _pcts(assigned_d_jump),
            "jump_gt_1e4_frac": float(assigned_jump_gt_1e4 / max(1, assigned_total_pairs)),
            "d_assigned_gt_2x_dmin_frac": float(assigned_ratio_gt_2 / max(1, assigned_ratio_denom)),
            "assigned_norm_ratio": _pcts(assigned_norm_ratio),
            "assigned_norm_ratio_ge2_count": assigned_norm_ge2,
            "assigned_norm_ratio_ge2_frac": float(assigned_norm_ge2 / max(1, assigned_total_pairs)),
            "assigned_norm_ratio_ge5_count": assigned_norm_ge5,
            "assigned_dmin_small_count": assigned_dmin_small_count,
            "assigned_dmin_small_norm_ge2_count": assigned_dmin_small_norm_ge2,
            "pair_level_value_dist_norm": {
                "exact_mean_all_pairs": float(assigned_pair_val_err_sum / max(1, assigned_total_pairs)),
                "quantiles_stride4": _pcts(assigned_pair_val_err),
            },
            "pair_level_heldout_logit_dev": {
                "heldout_queries_per_doc": int(assigned_pair_q_stride_per_doc),
                "total_pair_query_evals": int(assigned_pair_logit_dev_count),
                "exact_mean": float(assigned_pair_logit_dev_sum / max(1, assigned_pair_logit_dev_count)),
                "quantiles_stride32": _pcts(assigned_pair_logit_dev),
            },
            "cluster_size_m": _pcts(m_values),
        },
        "by_layer_common_trace_out_err": {
            str(li): {rname: float(np.mean(common_trace_out_err_by_layer[li][rname])) for rname in readout_names}
            for li in eval_layers
        },
    }

    (out_dir / "audit_a_real_clusters_v08.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    ct = report["common_fixed_cluster_trace"]
    asv = report["assigned_survivor_post_selection_audit"]
    cs = report["calibration_scope_separation"]
    md = [
        "# Audit A — Independently Fitted 1D-GN CF-Count Causal Offline Cluster & Assigned-Survivor Audit",
        "",
        f"- **Model:** `{model_name}` | **Docs:** `{len(items)}` (`long_qa` 4K `val`, 15% cap) | **Queries:** strictly causal held-out `query_ids` (`q_pos >= doc_len`) | **Wall:** `{report['wall_sec']}s`",
        f"- **Explicit Calibration Scope Separation:** all 36 layers = **`{cs['all_36_layers']['clean_heads']}/{cs['all_36_layers']['total_head_events']}`** clean head-events (`{cs['all_36_layers']['fallback_heads']}` fallbacks); 10 eval layers = **`{cs['eval_10_layers']['clean_heads']}/{cs['eval_10_layers']['total_head_events']}`** clean head-events.",
        f"- **Independent 1D-GN `beta_h` vs coupled 4-band `beta_h` abs diff:** mean=`{cs['beta_indep_vs_beta_4band_abs_diff']['mean']:.4f}`, p90=`{cs['beta_indep_vs_beta_4band_abs_diff']['p90']:.4f}`",
        "",
        "## 1. Common Fixed Cluster Trace (Strictly Causal Held-Out Queries)",
        "| Readout | Abs Mass Mean (doc mean±std) | Abs Mass p50 / p90 / p99 | Attn-Wtd Abs Mass | Attn TV Dist | Common-Trace Attn Out Rel L2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rname in readout_names:
        c = ct[rname]
        am = c["abs_log_mass_err"]
        pd = c["per_doc_abs_mean"]
        ao = c["common_trace_attn_out_rel_err"]
        tv = c["common_trace_attn_tv_dist"]
        md.append(
            f"| `{rname}` | {pd['mean']:.4f} ± {pd['std']:.4f} | {am['p50']:.4f} / {am['p90']:.4f} / {am['p99']:.4f} | "
            f"{c['attn_weighted_abs_log_mass_err']:.4f} | {tv['mean']:.4f} | {ao['mean']:.4f} ± {ao['std']:.4f} |"
        )
    fcd = report["final_cluster_diagnostics"]
    f_ld = fcd["mean_over_members_logit_deviation"]
    f_ve = fcd["conditional_value_error_norm"]["stats"]
    p_ld = asv["pair_level_heldout_logit_dev"]
    p_ve = asv["pair_level_value_dist_norm"]
    md += [
        "",
        f"### Sampled Final-Cluster Diagnostics (`{fcd['n_sampled_final_clusters']}` sampled final multi-member clusters, `{fcd['n_query_cluster_samples']}` stride-4 held-out query×head samples)",
        f"- **Mean-over-members logit deviation `mean_{{j in C}} |z_j(q) - z_leader(q)|` (final clusters):** p50=`{f_ld['unweighted']['p50']:.4f}`, p90=`{f_ld['unweighted']['p90']:.4f}`, p99=`{f_ld['unweighted']['p99']:.4f}`, attn-weighted mean=`{f_ld['attn_weighted_mean']:.4f}`",
        f"- **Conditional value error `||v_bar(q) - v_leader|| / mean||v_doc||` (final clusters):** p50=`{f_ve['p50']:.4f}`, p90=`{f_ve['p90']:.4f}`, p99=`{f_ve['p99']:.4f}`",
        "",
        "## 2. Actual Post-Selection Assigned-Survivor Audit (Production Compaction Assignments After Simultaneous Top-k Removal)",
        f"- **Total production assigned `(displaced -> survivor)` pairs (10 eval layers):** `{asv['total_assigned_pairs']}` *(counts/fractions/means exact over 100% of pairs; distance/value quantiles stride-4, pair×query logit quantiles stride-32)*",
        f"- **Pre-removal `d_min` vs Post-selection `d_assigned`:** p50 `{asv['d_min_pre_removal']['p50']:.4f}` -> `{asv['d_assigned_post_selection']['p50']:.4f}`, p90 `{asv['d_min_pre_removal']['p90']:.4f}` -> `{asv['d_assigned_post_selection']['p90']:.4f}`, p99 `{asv['d_min_pre_removal']['p99']:.4f}` -> `{asv['d_assigned_post_selection']['p99']:.4f}`",
        f"- **Simultaneous-removal coverage jump (`d_assigned - d_min > 1e-4`):** `{asv['jump_gt_1e4_frac']*100:.2f}%` (`d_assigned > 2*d_min`: `{asv['d_assigned_gt_2x_dmin_frac']*100:.2f}%`)",
        f"- **Assigned-survivor key norm ratio:** p50=`{asv['assigned_norm_ratio']['p50']:.3f}`, p90=`{asv['assigned_norm_ratio']['p90']:.3f}`, p99=`{asv['assigned_norm_ratio']['p99']:.3f}`; `>=2`: `{asv['assigned_norm_ratio_ge2_count']}` (`{asv['assigned_norm_ratio_ge2_frac']*100:.3f}%`), `>=5`: `{asv['assigned_norm_ratio_ge5_count']}`; among `d_min<1e-4` (`{asv['assigned_dmin_small_count']}` pairs): norm>=2 = `{asv['assigned_dmin_small_norm_ge2_count']}`",
        f"- **True pair-level held-out logit deviation `|z_disp(q) - z_surv(q)|` (all `{asv['total_assigned_pairs']}` assigned pairs × `{p_ld['heldout_queries_per_doc']}` held-out queries/doc, `{p_ld['total_pair_query_evals']}` evals):** mean=`{p_ld['exact_mean']:.4f}`, p50=`{p_ld['quantiles_stride32']['p50']:.4f}`, p90=`{p_ld['quantiles_stride32']['p90']:.4f}`, p99=`{p_ld['quantiles_stride32']['p99']:.4f}`",
        f"- **True pair-level value distance `||v_disp - v_surv|| / mean||v_doc||` (all `{asv['total_assigned_pairs']}` assigned pairs):** exact mean=`{p_ve['exact_mean_all_pairs']:.4f}`, p50=`{p_ve['quantiles_stride4']['p50']:.4f}`, p90=`{p_ve['quantiles_stride4']['p90']:.4f}`, p99=`{p_ve['quantiles_stride4']['p99']:.4f}`",
    ]
    (out_dir / "audit_a_real_clusters_v08.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--n-docs", type=int, default=4)
    p.add_argument("--budget-pct", type=float, default=15.0)
    p.add_argument("--out-dir", type=Path, default=Path("results_v08_track1"))
    p.add_argument("--lock-path", default="/tmp/cfold_local_rtx3060.gpu.lock")
    args = p.parse_args()
    rep = run_audit_v08(args.model, args.n_docs, args.budget_pct, args.out_dir, args.lock_path)
    print(json.dumps({
        "wall_sec": rep["wall_sec"],
        "cal_scope": rep["calibration_scope_separation"],
        "common_trace_summary": {
            k: {
                "abs_p50": v["abs_log_mass_err"]["p50"],
                "abs_p90": v["abs_log_mass_err"]["p90"],
                "abs_p99": v["abs_log_mass_err"]["p99"],
                "attn_wtd_abs": v["attn_weighted_abs_log_mass_err"],
                "out_rel_err": v["common_trace_attn_out_rel_err"]["mean"],
            }
            for k, v in rep["common_fixed_cluster_trace"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
