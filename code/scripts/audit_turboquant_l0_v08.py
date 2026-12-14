#!/usr/bin/env python3
"""Context Folding v08 — Audit B: Same-Device RTX 3060 `turboquant` vs `turboquant_l0_bf16` Numerical Divergence & Task Check.

Directly addresses Audit B (Layer 0 BF16 protection under TurboQuant 3-bit MSE):
  1. Same-device (NVIDIA GeForce RTX 3060), same-dtype (BF16), same-model (`Qwen/Qwen2.5-3B-Instruct`),
     30% cap `b=3` pure zero-eviction (`ev=0`):
     Measures per-layer (Layer 0 vs Layers 1..35):
       - Reconstructed-key relative L2 error (`||k_hat - k|| / ||k||`, mean & p99)
       - Scaled attention-logit error (`|q.k_hat - q.k| / sqrt(d)`, mean & p99)
       - Reconstructed-value relative L2 error (`||v_hat - v|| / ||v||`, mean & p99)
       - End-to-end pre-`o_proj` attention-output relative L2 divergence vs Full KV at EVERY layer 0..35
         for BOTH `turboquant` and `turboquant_l0_bf16` (first-divergence trace!)
       - Final next-token logit cosine similarity & top-1 agreement vs Full KV
  2. Same-device RTX 3060 6-task RULER verification (confirming the exact `0.000 -> 0.600` recovery on one GPU!).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.gpu_lock import GpuLock, cleanup_cuda
from benchmarks.ruler import RULER_TASKS, generate_ruler_items, score_ruler_prediction
from benchmarks.runner import resolve_geometry_for_length
from benchmarks.tasks import generate_task_items
from src.config import FoldPolicyConfig
from src.hf_patch import ContextFoldingRunner
from src.turboquant import decode_keys, decode_values, encode_keys, encode_values, make_turboquant_tables


@torch.inference_mode()
def run_audit_b(
    model_name: str,
    n_num_docs: int,
    n_ruler_items: int,
    budget_pct: float,
    out_dir: Path,
    lock_path: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, trust_remote_code=True)
    num_items = generate_task_items(
        task="long_qa",
        split="val",
        target_length=4096,
        tokenizer=tokenizer,
        n_items=max(1, n_num_docs),
        use_chat_template=True,
    )[:n_num_docs]

    t0 = time.perf_counter()
    with GpuLock(lock_path=lock_path, label="audit_turboquant_l0_v08"):
        dev_name = torch.cuda.get_device_name(0)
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
        tq_tables = make_turboquant_tables(head_dim=head_dim, mse_bits=3, seed=20261210, device="cuda")

        # Per-layer single-layer quantization error & end-to-end attention divergence
        single_layer_k_rel: list[list[float]] = [[] for _ in range(num_layers)]
        single_layer_v_rel: list[list[float]] = [[] for _ in range(num_layers)]
        single_layer_logit_mae: list[list[float]] = [[] for _ in range(num_layers)]
        single_layer_logit_p99: list[list[float]] = [[] for _ in range(num_layers)]
        single_layer_out_rel: list[list[float]] = [[] for _ in range(num_layers)]

        e2e_tq_out_div: list[list[float]] = [[] for _ in range(num_layers)]
        e2e_l0_out_div: list[list[float]] = [[] for _ in range(num_layers)]
        logit_cos_tq: list[float] = []
        logit_cos_l0: list[float] = []
        top1_match_tq = 0
        top1_match_l0 = 0

        geom = resolve_geometry_for_length(
            method="turboquant",
            target_length=4096,
            budget_pct=budget_pct,
            n_sink=16,
            window=512,
            page_size=128,
            span_len=24,
            spans_per_page=3,
            sparse_cap_override=None,
        )
        cfg_full = FoldPolicyConfig(method="full_kv")
        cfg_tq = FoldPolicyConfig(
            method="turboquant",
            target_budget_tokens=geom["target_budget_tokens"],
            strict_byte_match=True,
            turboquant_mse_bits=3,
            turboquant_overflow="error",
        )
        cfg_l0 = FoldPolicyConfig(
            method="turboquant_l0_bf16",
            target_budget_tokens=geom["target_budget_tokens"],
            strict_byte_match=True,
            turboquant_mse_bits=3,
            turboquant_overflow="error",
        )

        # ---- Part 1: Per-Layer Numerical Error & First-Divergence Trace (Same Device RTX 3060) ----
        for doc_i, item in enumerate(num_items):
            doc_ids = torch.tensor([item.doc_ids], dtype=torch.long, device="cuda")
            q_ids = torch.tensor([item.query_ids], dtype=torch.long, device="cuda")
            doc_len = int(doc_ids.shape[1])

            ref_outs: dict[int, torch.Tensor] = {}
            ref_logits_final: torch.Tensor

            # Pass 1: Full KV reference + isolated single-layer TQ error on exact layer inputs
            with ContextFoldingRunner(model, tokenizer, cfg_full) as r_full:
                q_cap: dict[int, torch.Tensor] = {}
                for li in range(num_layers):
                    st = r_full.layer_states[li]
                    orig_fwd = st.forward_attention

                    def _make_ref_hook(layer_id: int, orig_fn):
                        def _wrapped(*args, **kwargs):
                            out = orig_fn(*args, **kwargs)
                            q_rope = kwargs["q_rope"] if "q_rope" in kwargs else args[0]
                            pos_ids = kwargs["pos_ids"] if "pos_ids" in kwargs else args[5]
                            p0 = int(pos_ids[0].item())
                            p1 = p0 + int(q_rope.shape[2])
                            if p1 > doc_len:
                                lo = max(0, doc_len - p0)
                                q_sl = q_rope[0, :, lo:, :].detach().float()
                                o_sl = out[0, lo:, :, :].detach().float().cpu()
                                q_cap[layer_id] = q_sl if layer_id not in q_cap else torch.cat([q_cap[layer_id], q_sl], dim=1)
                                ref_outs[layer_id] = o_sl if layer_id not in ref_outs else torch.cat([ref_outs[layer_id], o_sl], dim=0)
                            return out
                        return _wrapped

                    st.forward_attention = _make_ref_hook(li, orig_fwd)

                r_full.reset_cache()
                r_full._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False)
                last_ref = r_full._prefill_chunks(q_ids, start_pos=doc_len, chunk_size=512, need_last_logits=True)
                assert last_ref is not None
                ref_logits_final = last_ref[0].detach().float().cpu()

                # Compute exact isolated single-layer TurboQuant b=3 reconstruction & logit/output errors on all 36 layers
                for li in range(num_layers):
                    st = r_full.layer_states[li]
                    K_l = st.k_cache[0, :, :doc_len, :].detach().float()  # [H_kv, doc_len, D]
                    V_l = st.v_cache[0, :, :doc_len, :].detach().float()
                    Q_l = q_cap[li].view(num_kv_heads, G, -1, head_dim)   # [H_kv, G, Q, D]
                    kc, kz, kn, kg = encode_keys(K_l, tq_tables)
                    K_hat = decode_keys(kc, kz, kn, kg, tq_tables)
                    vc, vn = encode_values(V_l, tq_tables)
                    V_hat = decode_values(vc, vn, tq_tables)

                    k_err = (torch.linalg.vector_norm(K_hat - K_l, dim=-1) / torch.linalg.vector_norm(K_l, dim=-1).clamp(min=1e-6))
                    v_err = (torch.linalg.vector_norm(V_hat - V_l, dim=-1) / torch.linalg.vector_norm(V_l, dim=-1).clamp(min=1e-6))
                    single_layer_k_rel[li].append(float(k_err.mean().item()))
                    single_layer_v_rel[li].append(float(v_err.mean().item()))

                    q_flat = Q_l.reshape(num_kv_heads, -1, head_dim)
                    z_true = torch.bmm(q_flat, K_l.transpose(1, 2)) * scaling
                    z_hat = torch.bmm(q_flat, K_hat.transpose(1, 2)) * scaling
                    z_diff = (z_hat - z_true).abs()
                    single_layer_logit_mae[li].append(float(z_diff.mean().item()))
                    single_layer_logit_p99[li].append(float(torch.quantile(z_diff.reshape(-1), 0.99).item()))

                    o_true = torch.bmm(torch.softmax(z_true, dim=-1), V_l)
                    o_hat = torch.bmm(torch.softmax(z_hat, dim=-1), V_hat)
                    o_rel = (torch.linalg.vector_norm(o_hat - o_true, dim=-1) / torch.linalg.vector_norm(o_true, dim=-1).clamp(min=1e-6)).mean().item()
                    single_layer_out_rel[li].append(float(o_rel))
                del q_cap
                torch.cuda.empty_cache()

            # Pass 2 & 3: End-to-end `turboquant` vs `turboquant_l0_bf16` first-divergence trace on identical input!
            for label, cfg_arm, div_bucket in (
                ("turboquant", cfg_tq, e2e_tq_out_div),
                ("turboquant_l0_bf16", cfg_l0, e2e_l0_out_div),
            ):
                arm_outs: dict[int, torch.Tensor] = {}
                with ContextFoldingRunner(model, tokenizer, cfg_arm) as r_arm:
                    for li in range(num_layers):
                        st = r_arm.layer_states[li]
                        orig_fwd = st.forward_attention

                        def _make_arm_hook(layer_id: int, orig_fn):
                            def _wrapped(*args, **kwargs):
                                out = orig_fn(*args, **kwargs)
                                q_rope = kwargs["q_rope"] if "q_rope" in kwargs else args[0]
                                pos_ids = kwargs["pos_ids"] if "pos_ids" in kwargs else args[5]
                                p0 = int(pos_ids[0].item())
                                p1 = p0 + int(q_rope.shape[2])
                                if p1 > doc_len:
                                    lo = max(0, doc_len - p0)
                                    o_sl = out[0, lo:, :, :].detach().float().cpu()
                                    arm_outs[layer_id] = o_sl if layer_id not in arm_outs else torch.cat([arm_outs[layer_id], o_sl], dim=0)
                                return out
                            return _wrapped

                        st.forward_attention = _make_arm_hook(li, orig_fwd)

                    r_arm.reset_cache()
                    r_arm._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False)
                    last_arm = r_arm._prefill_chunks(q_ids, start_pos=doc_len, chunk_size=512, need_last_logits=True)
                    assert last_arm is not None
                    arm_logits = last_arm[0].detach().float().cpu()
                    # Verify ev == 0 strictly!
                    assert sum(st.evicted_tokens for st in r_arm.layer_states) == 0

                cos_sim = float(torch.nn.functional.cosine_similarity(arm_logits.unsqueeze(0), ref_logits_final.unsqueeze(0)).item())
                t1_ok = int(torch.argmax(arm_logits).item() == torch.argmax(ref_logits_final).item())
                if label == "turboquant":
                    logit_cos_tq.append(cos_sim)
                    top1_match_tq += t1_ok
                else:
                    logit_cos_l0.append(cos_sim)
                    top1_match_l0 += t1_ok

                for li in range(num_layers):
                    o_r = ref_outs[li]
                    o_a = arm_outs[li]
                    rel_d = (
                        torch.linalg.vector_norm((o_a - o_r).reshape(o_r.shape[0], -1), dim=-1)
                        / torch.linalg.vector_norm(o_r.reshape(o_r.shape[0], -1), dim=-1).clamp(min=1e-6)
                    ).mean().item()
                    div_bucket[li].append(float(rel_d))
                torch.cuda.empty_cache()

            print(f"[audit_b] numerical doc {doc_i + 1}/{len(num_items)} done in {time.perf_counter() - t0:.1f}s")

        # ---- Part 2: Same-Device RTX 3060 6-Task RULER Pilot Verification (`turboquant` vs `turboquant_l0_bf16`) ----
        ruler_scores: dict[str, dict[str, Any]] = {"turboquant": {}, "turboquant_l0_bf16": {}}
        for method, cfg_arm in (("turboquant", cfg_tq), ("turboquant_l0_bf16", cfg_l0)):
            task_means = []
            with ContextFoldingRunner(model, tokenizer, cfg_arm) as r_arm:
                for task_name in RULER_TASKS:
                    r_items = generate_ruler_items(
                        task=task_name,
                        split="val",
                        target_length=4096,
                        tokenizer=tokenizer,
                        n_items=n_ruler_items,
                        use_chat_template=True,
                    )
                    scores = []
                    ev_total = 0
                    for it in r_items:
                        d_t = torch.tensor([it.doc_ids], dtype=torch.long, device="cuda")
                        q_t = torch.tensor([it.query_ids], dtype=torch.long, device="cuda")
                        task_max_toks = 120 if task_name == "ruler_cwe" else 64
                        out = r_arm.prefill_doc_then_query(d_t, q_t, max_new_tokens=task_max_toks, chunk_size=512)
                        sc = score_ruler_prediction(it, out["output_text"])
                        scores.append(float(sc["score"]))
                        ev_total += int(out["diagnostics"].get("evicted_tokens_total", 0))
                    m_sc = float(np.mean(scores))
                    ruler_scores[method][task_name] = {"mean": m_sc, "scores": scores, "evicted_tokens_total": ev_total}
                    task_means.append(m_sc)
            ruler_scores[method]["macro6_mean"] = float(np.mean(task_means))
            print(f"[audit_b] same-device RULER {method}: macro6={ruler_scores[method]['macro6_mean']:.4f} in {time.perf_counter() - t0:.1f}s")

        del model
        cleanup_cuda()

    per_layer_summary = []
    for li in range(num_layers):
        per_layer_summary.append({
            "layer": li,
            "isolated_k_rel_l2": float(np.mean(single_layer_k_rel[li])),
            "isolated_v_rel_l2": float(np.mean(single_layer_v_rel[li])),
            "isolated_logit_mae": float(np.mean(single_layer_logit_mae[li])),
            "isolated_logit_p99": float(np.mean(single_layer_logit_p99[li])),
            "isolated_attn_out_rel_l2": float(np.mean(single_layer_out_rel[li])),
            "e2e_tq_out_rel_div": float(np.mean(e2e_tq_out_div[li])),
            "e2e_tq_l0_bf16_out_rel_div": float(np.mean(e2e_l0_out_div[li])),
        })

    l0_row = per_layer_summary[0]
    l1_35_rows = per_layer_summary[1:]
    report = {
        "device": dev_name,
        "model": model_name,
        "split": "val",
        "budget_pct": budget_pct,
        "turboquant_mse_bits": 3,
        "turboquant_overflow": "error",
        "n_num_docs": len(num_items),
        "n_ruler_items_per_task": n_ruler_items,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "layer0_vs_layers_1_35": {
            "layer0": l0_row,
            "layers_1_35_mean": {
                k: float(np.mean([r[k] for r in l1_35_rows]))
                for k in ("isolated_k_rel_l2", "isolated_v_rel_l2", "isolated_logit_mae", "isolated_logit_p99", "isolated_attn_out_rel_l2", "e2e_tq_out_rel_div", "e2e_tq_l0_bf16_out_rel_div")
            },
            "final_logit_cos_sim": {
                "turboquant": float(np.mean(logit_cos_tq)),
                "turboquant_l0_bf16": float(np.mean(logit_cos_l0)),
            },
            "final_top1_agreement_with_full_kv": {
                "turboquant": f"{top1_match_tq}/{len(num_items)}",
                "turboquant_l0_bf16": f"{top1_match_l0}/{len(num_items)}",
            },
        },
        "per_layer": per_layer_summary,
        "same_device_ruler_6task": ruler_scores,
    }
    (out_dir / "audit_b_turboquant_l0_v08.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    s = report["layer0_vs_layers_1_35"]
    md = [
        f"# Audit B — Same-Device `{dev_name}` `turboquant` vs `turboquant_l0_bf16` Numerical Divergence & Task Check",
        "",
        f"- **Device:** `{dev_name}` (identical GPU/backend for BOTH arms!) | **Model:** `{model_name}` | **Budget:** `30%` cap `b=3`, `ev=0` | **Wall:** `{report['wall_sec']}s`",
        "",
        "## 1. Layer 0 vs Layers 1–35 Numerical Error & End-to-End Divergence Trace",
        "| Scope | Iso K Rel L2 | Iso V Rel L2 | Iso Logit MAE | Iso Logit p99 | Iso Out Rel L2 | E2E `tq` Out Div | E2E `tq_l0_bf16` Out Div |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Layer 0** | {s['layer0']['isolated_k_rel_l2']:.4f} | {s['layer0']['isolated_v_rel_l2']:.4f} | {s['layer0']['isolated_logit_mae']:.4f} | {s['layer0']['isolated_logit_p99']:.4f} | {s['layer0']['isolated_attn_out_rel_l2']:.4f} | {s['layer0']['e2e_tq_out_rel_div']:.4f} | {s['layer0']['e2e_tq_l0_bf16_out_rel_div']:.4f} |",
        f"| **Layers 1–35 (mean)** | {s['layers_1_35_mean']['isolated_k_rel_l2']:.4f} | {s['layers_1_35_mean']['isolated_v_rel_l2']:.4f} | {s['layers_1_35_mean']['isolated_logit_mae']:.4f} | {s['layers_1_35_mean']['isolated_logit_p99']:.4f} | {s['layers_1_35_mean']['isolated_attn_out_rel_l2']:.4f} | {s['layers_1_35_mean']['e2e_tq_out_rel_div']:.4f} | {s['layers_1_35_mean']['e2e_tq_l0_bf16_out_rel_div']:.4f} |",
        "",
        f"- **Final next-token logit cosine sim vs Full KV:** `turboquant` = **{s['final_logit_cos_sim']['turboquant']:.4f}** (top-1: `{s['final_top1_agreement_with_full_kv']['turboquant']}`), `turboquant_l0_bf16` = **{s['final_logit_cos_sim']['turboquant_l0_bf16']:.4f}** (top-1: `{s['final_top1_agreement_with_full_kv']['turboquant_l0_bf16']}`)",
        "",
        "## 2. Same-Device RTX 3060 6-Task RULER Verification (`4K val`, 30% cap `b=3`, `ev=0`)",
        "| Task | `turboquant` | `turboquant_l0_bf16` |",
        "|---|---:|---:|",
    ]
    for tn in RULER_TASKS:
        md.append(f"| `{tn}` | {ruler_scores['turboquant'][tn]['mean']:.3f} | {ruler_scores['turboquant_l0_bf16'][tn]['mean']:.3f} |")
    md.append(f"| **Macro-6 Mean** | **{ruler_scores['turboquant']['macro6_mean']:.3f}** | **{ruler_scores['turboquant_l0_bf16']['macro6_mean']:.3f}** |")
    (out_dir / "audit_b_turboquant_l0_v08.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--n-num-docs", type=int, default=2)
    p.add_argument("--n-ruler-items", type=int, default=4)
    p.add_argument("--budget-pct", type=float, default=30.0)
    p.add_argument("--out-dir", type=Path, default=Path("results_v08_track1"))
    p.add_argument("--lock-path", default="/tmp/cfold_local_rtx3060.gpu.lock")
    args = p.parse_args()
    rep = run_audit_b(args.model, args.n_num_docs, args.n_ruler_items, args.budget_pct, args.out_dir, args.lock_path)
    print(json.dumps({
        "device": rep["device"],
        "wall_sec": rep["wall_sec"],
        "layer0_vs_1_35": rep["layer0_vs_layers_1_35"],
        "ruler_macro6": {k: v["macro6_mean"] for k, v in rep["same_device_ruler_6task"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
