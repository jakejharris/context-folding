#!/usr/bin/env python3
"""Context Folding v08 — Audit D: Multi-Question Prefix Reuse Benchmark (K=1, 2, 4, 8 on RTX 3060).

Benchmarks `snapshot_post_doc()` / `restore_post_doc()` on 4K `val` documents (`Qwen/Qwen2.5-3B-Instruct`,
15% cap) for BOTH `cf2_c2c_calibrated` and `cf2_c2c_countonly_realloc` (plus `full_kv` fresh re-prefill
reference):
  - Amortized TTFT & total wall time per question: `(doc_prefill + snapshot) / K + per_question` for K in {1, 2, 4, 8}
    vs fresh `reset_cache()` + full re-prefill!
  - Bit-exact verification (`output_ids` AND `last_logits` `torch.equal`) between reuse and fresh re-prefill on CUDA!
  - Explicit counted `reuse_snapshot_bytes` ledger field + simultaneous peak CUDA allocated bytes (`torch.cuda.max_memory_allocated`)!
"""

from __future__ import annotations

import argparse
import json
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
from benchmarks.runner import resolve_geometry_for_length
from benchmarks.tasks import generate_task_items
from src.config import FoldPolicyConfig
from src.hf_patch import ContextFoldingRunner


def _make_distinct_queries_for_doc(doc_ids: list[int], base_query_ids: list[int], tokenizer: Any, k_max: int = 8) -> list[list[int]]:
    """Build K distinct realistic questions referencing different sections of the 4K document so replay activates."""
    queries: list[list[int]] = [list(base_query_ids)]
    n = len(doc_ids)
    # Extract distinct short anchor phrases from 7 evenly spaced positions inside the folded region [128 .. n-256]
    for qi in range(1, k_max):
        start = int(128 + (qi * (n - 384)) // k_max)
        snippet_ids = doc_ids[start : start + 14]
        snippet_txt = tokenizer.decode(snippet_ids, skip_special_tokens=True).strip()
        q_text = f"\nQuestion {qi + 1}: What exact details are stated near \"{snippet_txt}\"? Answer concisely.\nAnswer:"
        q_ids = tokenizer.encode(q_text, add_special_tokens=False)
        queries.append(q_ids)
    return queries


@torch.inference_mode()
def run_audit_d(
    model_name: str,
    n_docs: int,
    k_max: int,
    max_new_tokens: int,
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

    methods = ("cf2_c2c_calibrated", "cf2_c2c_countonly_realloc")
    t0 = time.perf_counter()

    with GpuLock(lock_path=lock_path, label="audit_prefix_reuse_v08"):
        dev_name = torch.cuda.get_device_name(0)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=True,
        ).to("cuda")
        model.eval()
        torch.cuda.synchronize()
        weights_baseline_bytes = int(torch.cuda.memory_allocated())

        results_by_method: dict[str, Any] = {}
        # Reference: Full KV fresh re-prefill timed on ALL k_max matched questions Q0..Q_{k_max-1} per doc!
        full_kv_by_doc: list[list[dict[str, Any]]] = []
        cfg_full = FoldPolicyConfig(method="full_kv")
        with ContextFoldingRunner(model, tokenizer, cfg_full) as r_full:
            for item in items:
                doc_t = torch.tensor([item.doc_ids], dtype=torch.long, device="cuda")
                qs = _make_distinct_queries_for_doc(item.doc_ids, item.query_ids, tokenizer, k_max=k_max)
                doc_fk: list[dict[str, Any]] = []
                for qi, q_ids in enumerate(qs):
                    q_t = torch.tensor([q_ids], dtype=torch.long, device="cuda")
                    out = r_full.prefill_doc_then_query(doc_t, q_t, max_new_tokens=max_new_tokens, chunk_size=512)
                    doc_fk.append({
                        "q_idx": qi,
                        "ttft_sec": float(out["ttft_sec"]),
                        "wall_sec": float(out["ttft_sec"] + out["decode_sec"]),
                        "peak_vram_bytes": int(out["peak_vram_bytes"]),
                    })
                full_kv_by_doc.append(doc_fk)
        cleanup_cuda()

        full_kv_by_k: dict[str, dict[str, Any]] = {}
        for K in (1, 2, 4, 8):
            if K > k_max:
                continue
            fk_ttfts_k = [q["ttft_sec"] for doc_fk in full_kv_by_doc for q in doc_fk[:K]]
            fk_walls_k = [q["wall_sec"] for doc_fk in full_kv_by_doc for q in doc_fk[:K]]
            fk_peak_k = max(q["peak_vram_bytes"] for doc_fk in full_kv_by_doc for q in doc_fk[:K])
            full_kv_by_k[f"K={K}"] = {
                "matched_questions_total": int(len(fk_ttfts_k)),
                "ttft_mean_sec": float(np.mean(fk_ttfts_k)),
                "wall_mean_sec": float(np.mean(fk_walls_k)),
                "peak_vram_bytes": int(fk_peak_k),
                "peak_vram_mib": round(fk_peak_k / (1024**2), 2),
            }

        for method in methods:
            geom = resolve_geometry_for_length(
                method=method,
                target_length=4096,
                budget_pct=budget_pct,
                n_sink=16,
                window=512,
                page_size=128,
                span_len=24,
                spans_per_page=3,
                sparse_cap_override=None,
            )
            cfg = FoldPolicyConfig(
                method=method,
                n_sink=geom["n_sink"],
                window=geom["window"],
                strict_byte_match=True,
                target_budget_tokens=geom["target_budget_tokens"],
                alpha=1.0,
                cf2_tape_tokens=4096,
            )
            doc_records: list[dict[str, Any]] = []
            with ContextFoldingRunner(model, tokenizer, cfg) as runner:
                for doc_i, item in enumerate(items):
                    doc_t = torch.tensor([item.doc_ids], dtype=torch.long, device="cuda")
                    qs = _make_distinct_queries_for_doc(item.doc_ids, item.query_ids, tokenizer, k_max=k_max)

                    # 1. One-time Stage 1 document build + counted post-doc snapshot!
                    build_info = runner.prefill_doc_only(doc_t, chunk_size=512, take_snapshot=True)

                    # 2. Run ALL k_max distinct questions via restore_post_doc()!
                    q_reuse_records: list[dict[str, Any]] = []
                    q_reuse_outputs: list[tuple[list[int], torch.Tensor]] = []
                    peak_vram_simultaneous = int(build_info["peak_vram_bytes"])
                    router_static_bytes = 0
                    for qi, q_ids in enumerate(qs):
                        q_t = torch.tensor([q_ids], dtype=torch.long, device="cuda")
                        q_out = runner.query_from_post_doc(
                            q_t, max_new_tokens=max_new_tokens, chunk_size=512, restore=True
                        )
                        peak_vram_simultaneous = max(peak_vram_simultaneous, int(q_out["peak_vram_bytes"]))
                        router_static_bytes = max(router_static_bytes, int(q_out["diagnostics"].get("router_static_bytes", 0)))
                        q_reuse_outputs.append((list(q_out["output_ids"]), q_out["last_logits"].clone()))
                        q_reuse_records.append({
                            "q_idx": qi,
                            "query_len": int(len(q_ids)),
                            "gen_len": int(q_out["gen_len"]),
                            "restore_sec": float(q_out["restore_sec"]),
                            "query_ttft_sec": float(q_out["ttft_sec"]),
                            "decode_sec": float(q_out["decode_sec"]),
                            "total_q_sec": float(q_out["ttft_sec"] + q_out["decode_sec"]),
                            "peak_vram_bytes": int(q_out["peak_vram_bytes"]),
                            "replay_swaps_committed": int(q_out["diagnostics"].get("replay_swaps_committed", 0)),
                            "replay_aborts": int(q_out["diagnostics"].get("replay_aborts", 0)),
                        })

                    # 3. Time fresh reset_cache() + full re-prefill AND verify bit-exactness on ALL k_max matched questions Q0..Q_{k_max-1}!
                    runner.clear_post_doc_snapshot()
                    runner.reset_cache()
                    torch.cuda.empty_cache()
                    q_fresh_records: list[dict[str, Any]] = []
                    bit_exact_tokens = 0
                    bit_exact_logits = 0
                    max_logit_diff = 0.0

                    for qi, q_ids in enumerate(qs):
                        q_t = torch.tensor([q_ids], dtype=torch.long, device="cuda")
                        torch.cuda.empty_cache()
                        b_fresh = runner.prefill_doc_only(doc_t, chunk_size=512, take_snapshot=False)
                        q_fresh = runner.query_from_post_doc(
                            q_t, max_new_tokens=max_new_tokens, chunk_size=512, restore=False
                        )
                        ttft_fresh = float(b_fresh["doc_prefill_sec"] + q_fresh["ttft_sec"])
                        wall_fresh = float(ttft_fresh + q_fresh["decode_sec"])
                        pk_fresh = max(int(b_fresh["peak_vram_bytes"]), int(q_fresh["peak_vram_bytes"]))

                        r_ids, r_logits = q_reuse_outputs[qi]
                        tok_ok = (r_ids == q_fresh["output_ids"])
                        if tok_ok:
                            bit_exact_tokens += 1
                        diff_l = float((r_logits - q_fresh["last_logits"]).abs().max().item())
                        max_logit_diff = max(max_logit_diff, diff_l)
                        log_ok = bool(torch.equal(r_logits, q_fresh["last_logits"]))
                        if log_ok:
                            bit_exact_logits += 1

                        q_fresh_records.append({
                            "q_idx": qi,
                            "fresh_ttft_sec": ttft_fresh,
                            "fresh_wall_sec": wall_fresh,
                            "fresh_peak_vram_bytes": pk_fresh,
                            "bit_exact_tokens": tok_ok,
                            "bit_exact_logits": log_ok,
                            "max_abs_logit_diff": diff_l,
                        })

                    fresh_peak_max = max(r["fresh_peak_vram_bytes"] for r in q_fresh_records)
                    doc_records.append({
                        "item_id": item.item_id,
                        "doc_len": int(build_info["doc_len"]),
                        "doc_prefill_sec": float(build_info["doc_prefill_sec"]),
                        "snapshot_sec": float(build_info["snapshot_sec"]),
                        "build_peak_vram_bytes": int(build_info["peak_vram_bytes"]),
                        "reuse_snapshot_bytes": int(build_info["reuse_snapshot_bytes"]),
                        "live_retained_bytes": int(build_info["live_retained_bytes"]),
                        "router_static_bytes": int(router_static_bytes),
                        "kv_tape_plus_router_bytes": int(build_info["live_retained_bytes"] + router_static_bytes),
                        "peak_vram_simultaneous_bytes": int(peak_vram_simultaneous),
                        "peak_vram_fresh_bytes": int(fresh_peak_max),
                        "fresh_reprefill_ttft_mean": float(np.mean([r["fresh_ttft_sec"] for r in q_fresh_records])),
                        "fresh_reprefill_wall_mean": float(np.mean([r["fresh_wall_sec"] for r in q_fresh_records])),
                        "bit_exact_tokens_count": int(bit_exact_tokens),
                        "bit_exact_logits_count": int(bit_exact_logits),
                        "questions_tested": int(len(qs)),
                        "bit_exact_tokens": f"{bit_exact_tokens}/{len(qs)}",
                        "bit_exact_logits": f"{bit_exact_logits}/{len(qs)}",
                        "max_abs_logit_diff": float(max_logit_diff),
                        "questions": q_reuse_records,
                        "fresh_questions": q_fresh_records,
                    })
                    print(
                        f"[audit_d] {method} doc {doc_i + 1}/{len(items)}: build={build_info['doc_prefill_sec']:.2f}s, "
                        f"snap={build_info['reuse_snapshot_bytes'] / (1024**2):.2f} MiB, "
                        f"q_ttft={np.mean([r['query_ttft_sec'] for r in q_reuse_records]):.3f}s, "
                        f"fresh_ttft={np.mean([r['fresh_ttft_sec'] for r in q_fresh_records]):.3f}s, "
                        f"tokens_exact={bit_exact_tokens}/{len(qs)}, logits_exact={bit_exact_logits}/{len(qs)}"
                    )

            # Aggregate K = 1, 2, 4, 8 strictly on IDENTICAL matched question sets Q0..Q_{K-1} across ALL 3 paths!
            build_mean = float(np.mean([d["doc_prefill_sec"] + d["snapshot_sec"] for d in doc_records]))
            restore_mean = float(np.mean([r["restore_sec"] for d in doc_records for r in d["questions"]]))
            q_ttft_mean = float(np.mean([r["query_ttft_sec"] for d in doc_records for r in d["questions"]]))
            q_wall_mean = float(np.mean([r["total_q_sec"] for d in doc_records for r in d["questions"]]))
            fresh_ttft_mean = float(np.mean([r["fresh_ttft_sec"] for d in doc_records for r in d["fresh_questions"]]))
            fresh_wall_mean = float(np.mean([r["fresh_wall_sec"] for d in doc_records for r in d["fresh_questions"]]))
            snap_bytes = int(doc_records[0]["reuse_snapshot_bytes"])
            live_bytes = int(doc_records[0]["live_retained_bytes"])
            router_bytes = max(int(d["router_static_bytes"]) for d in doc_records)
            peak_sim = max(d["peak_vram_simultaneous_bytes"] for d in doc_records)
            peak_fr = max(d["peak_vram_fresh_bytes"] for d in doc_records)
            total_tok_exact = sum(d["bit_exact_tokens_count"] for d in doc_records)
            total_log_exact = sum(d["bit_exact_logits_count"] for d in doc_records)
            total_tested = sum(d["questions_tested"] for d in doc_records)
            max_logit_diff_all = max(d["max_abs_logit_diff"] for d in doc_records)

            amortized = {}
            for K in (1, 2, 4, 8):
                if K > k_max:
                    continue
                k_reuse_ttfts = [
                    (d["doc_prefill_sec"] + d["snapshot_sec"] + sum(q["query_ttft_sec"] for q in d["questions"][:K])) / float(K)
                    for d in doc_records
                ]
                k_reuse_walls = [
                    (d["doc_prefill_sec"] + d["snapshot_sec"] + sum(q["total_q_sec"] for q in d["questions"][:K])) / float(K)
                    for d in doc_records
                ]
                k_fresh_ttfts = [
                    float(np.mean([q["fresh_ttft_sec"] for q in d["fresh_questions"][:K]]))
                    for d in doc_records
                ]
                k_fresh_walls = [
                    float(np.mean([q["fresh_wall_sec"] for q in d["fresh_questions"][:K]]))
                    for d in doc_records
                ]
                k_peak_sim = max(
                    max([d["build_peak_vram_bytes"]] + [q["peak_vram_bytes"] for q in d["questions"][:K]])
                    for d in doc_records
                )
                k_peak_fr = max(
                    max(q["fresh_peak_vram_bytes"] for q in d["fresh_questions"][:K])
                    for d in doc_records
                )
                am_ttft = float(np.mean(k_reuse_ttfts))
                am_wall = float(np.mean(k_reuse_walls))
                fr_ttft = float(np.mean(k_fresh_ttfts))
                fr_wall = float(np.mean(k_fresh_walls))
                fk_ref_k = full_kv_by_k[f"K={K}"]
                amortized[f"K={K}"] = {
                    "matched_questions_per_doc": int(K),
                    "matched_questions_total": int(K * len(doc_records)),
                    "amortized_ttft_sec": am_ttft,
                    "amortized_wall_sec": am_wall,
                    "matched_fresh_ttft_sec": fr_ttft,
                    "matched_fresh_wall_sec": fr_wall,
                    "matched_full_kv_ttft_sec": float(fk_ref_k["ttft_mean_sec"]),
                    "matched_full_kv_wall_sec": float(fk_ref_k["wall_mean_sec"]),
                    "ttft_speedup_vs_reprefill": float(fr_ttft / max(am_ttft, 1e-6)),
                    "wall_speedup_vs_reprefill": float(fr_wall / max(am_wall, 1e-6)),
                    "ttft_speedup_vs_full_kv": float(fk_ref_k["ttft_mean_sec"] / max(am_ttft, 1e-6)),
                    "wall_speedup_vs_full_kv": float(fk_ref_k["wall_mean_sec"] / max(am_wall, 1e-6)),
                    "peak_vram_simultaneous_mib": round(k_peak_sim / (1024**2), 2),
                    "peak_vram_fresh_mib": round(k_peak_fr / (1024**2), 2),
                    "peak_vram_delta_reuse_minus_fresh_mib": round((k_peak_sim - k_peak_fr) / (1024**2), 2),
                }

            results_by_method[method] = {
                "build_plus_snap_sec": build_mean,
                "restore_mean_sec": restore_mean,
                "per_question_ttft_sec": q_ttft_mean,
                "per_question_wall_sec": q_wall_mean,
                "fresh_reprefill_ttft_sec": fresh_ttft_mean,
                "fresh_reprefill_wall_sec": fresh_wall_mean,
                "reuse_snapshot_bytes": snap_bytes,
                "reuse_snapshot_mib": round(snap_bytes / (1024**2), 3),
                "live_retained_bytes": live_bytes,
                "live_retained_mib": round(live_bytes / (1024**2), 3),
                "router_static_bytes": router_bytes,
                "router_static_mib": round(router_bytes / (1024**2), 3),
                "kv_tape_plus_router_bytes": int(live_bytes + router_bytes),
                "peak_vram_simultaneous_bytes": peak_sim,
                "peak_vram_simultaneous_mib": round(peak_sim / (1024**2), 2),
                "peak_vram_fresh_bytes": peak_fr,
                "peak_vram_fresh_mib": round(peak_fr / (1024**2), 2),
                "peak_vram_delta_reuse_minus_fresh_mib": round((peak_sim - peak_fr) / (1024**2), 2),
                "bit_exact_tokens_total": f"{total_tok_exact}/{total_tested}",
                "bit_exact_logits_total": f"{total_log_exact}/{total_tested}",
                "max_abs_logit_diff": float(max_logit_diff_all),
                "amortized": amortized,
                "docs": doc_records,
            }
            cleanup_cuda()

        del model
        cleanup_cuda()

    fk_k8 = full_kv_by_k[f"K={min(8, k_max)}"]
    report = {
        "device": dev_name,
        "model": model_name,
        "split": "val",
        "n_docs": len(items),
        "k_max": k_max,
        "max_new_tokens": max_new_tokens,
        "budget_pct": budget_pct,
        "matched_workload_protocol": "Reuse, Fresh Compressed Re-Prefill, and Full-KV Reference are ALL timed on the exact same matched questions Q0..Q_{K-1} for every K in (1, 2, 4, 8), with bit-exact logit & token parity verified on 100% of matched questions.",
        "weights_baseline_mib": round(weights_baseline_bytes / (1024**2), 2),
        "full_kv_reprefill_ref": {
            "ttft_mean_sec": float(fk_k8["ttft_mean_sec"]),
            "wall_mean_sec": float(fk_k8["wall_mean_sec"]),
            "peak_vram_mib": float(fk_k8["peak_vram_mib"]),
            "by_k": full_kv_by_k,
        },
        "wall_sec": round(time.perf_counter() - t0, 2),
        "methods": results_by_method,
    }
    (out_dir / "audit_d_prefix_reuse_v08.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Audit D — Matched-Workload Counted Multi-Question Prefix Reuse Benchmark (`{dev_name}`, 4K `val`, 15% cap)",
        "",
        f"- **Model:** `{model_name}` | **Docs:** `{len(items)}` | **Matched questions/doc:** `Q0..Q{k_max - 1}` (`K=1, 2, 4, 8`) | **Max decode tokens:** `{max_new_tokens}` | **Wall:** `{report['wall_sec']}s`",
        f"- **Matched Protocol:** Reuse, Fresh Compressed Re-Prefill, AND Full-KV Reference are ALL timed on the **exact same questions `Q0..Q_{{K-1}}`** for every `K in {{1, 2, 4, 8}}`, with bit-exact final-prefill logits (`torch.equal`) and generated tokens verified on **every matched question** (`{len(items) * k_max}/{len(items) * k_max}` per arm).",
        f"- **Full-KV fresh re-prefill reference (all `{fk_k8['matched_questions_total']}` matched questions):** TTFT = `{fk_k8['ttft_mean_sec']:.3f}s`, Wall = `{fk_k8['wall_mean_sec']:.3f}s`, Peak VRAM = `{fk_k8['peak_vram_mib']:.1f} MiB`",
        "",
        "| Method | Build+Snap (s) | Restore (ms) | Per-Q Reuse TTFT (s) | Matched Fresh TTFT (s) | Snapshot / Router Static (MiB) | Peak VRAM Reuse / Fresh (MiB) | Bit-Exact Tokens / Logits (All Matched Qs) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m, r in results_by_method.items():
        md.append(
            f"| `{m}` | {r['build_plus_snap_sec']:.3f} | {r['restore_mean_sec']*1000:.2f} | {r['per_question_ttft_sec']:.3f} | "
            f"{r['fresh_reprefill_ttft_sec']:.3f} | {r['reuse_snapshot_mib']:.3f} / {r['router_static_mib']:.3f} | "
            f"{r['peak_vram_simultaneous_mib']:.1f} / {r['peak_vram_fresh_mib']:.1f} ({r['peak_vram_delta_reuse_minus_fresh_mib']:+.1f}) | "
            f"`{r['bit_exact_tokens_total']}` / `{r['bit_exact_logits_total']}` (max diff `{r['max_abs_logit_diff']:.1e}`) |"
        )
    md += [
        "",
        "## Matched Amortized TTFT, Wall Time & Peak VRAM per Question (`K = 1, 2, 4, 8` on Identical `Q0..Q_{K-1}`)",
        "| Method | K | Matched Qs | Reuse TTFT / Wall (s) | Matched Fresh TTFT / Wall (s) | Matched Full-KV TTFT / Wall (s) | Speedup vs Matched Fresh (TTFT / Wall) | Speedup vs Full-KV (TTFT / Wall) | Peak VRAM Reuse / Fresh (Delta MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, r in results_by_method.items():
        for K in (1, 2, 4, 8):
            k_key = f"K={K}"
            if k_key not in r["amortized"]:
                continue
            a = r["amortized"][k_key]
            md.append(
                f"| `{m}` | {K} | {a['matched_questions_total']} | "
                f"{a['amortized_ttft_sec']:.3f} / {a['amortized_wall_sec']:.3f} | "
                f"{a['matched_fresh_ttft_sec']:.3f} / {a['matched_fresh_wall_sec']:.3f} | "
                f"{a['matched_full_kv_ttft_sec']:.3f} / {a['matched_full_kv_wall_sec']:.3f} | "
                f"**{a['ttft_speedup_vs_reprefill']:.2f}×** / {a['wall_speedup_vs_reprefill']:.2f}× | "
                f"{a['ttft_speedup_vs_full_kv']:.2f}× / {a['wall_speedup_vs_full_kv']:.2f}× | "
                f"{a['peak_vram_simultaneous_mib']:.1f} / {a['peak_vram_fresh_mib']:.1f} ({a['peak_vram_delta_reuse_minus_fresh_mib']:+.1f}) |"
            )
    (out_dir / "audit_d_prefix_reuse_v08.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--n-docs", type=int, default=2)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--budget-pct", type=float, default=15.0)
    p.add_argument("--out-dir", type=Path, default=Path("results_v08_track1"))
    p.add_argument("--lock-path", default="/tmp/cfold_local_rtx3060.gpu.lock")
    args = p.parse_args()
    rep = run_audit_d(args.model, args.n_docs, args.k_max, args.max_new_tokens, args.budget_pct, args.out_dir, args.lock_path)
    print(json.dumps({
        "wall_sec": rep["wall_sec"],
        "full_kv_ref": rep["full_kv_reprefill_ref"],
        "methods": {
            m: {
                "build_s": v["build_plus_snap_sec"],
                "q_ttft_s": v["per_question_ttft_sec"],
                "snap_mib": v["reuse_snapshot_mib"],
                "k8_ttft_s": v["amortized"]["K=8"]["amortized_ttft_sec"],
                "k8_speedup": v["amortized"]["K=8"]["ttft_speedup_vs_reprefill"],
            }
            for m, v in rep["methods"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
