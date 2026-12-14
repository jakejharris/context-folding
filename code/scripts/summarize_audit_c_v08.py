#!/usr/bin/env python3
"""Context Folding v08 — Audit C Analyzer: Transactional Replay Invariants + `cf2_c2c_countonly_realloc` vs Phase B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _summarize_arm(records: list[dict[str, Any]], method: str) -> dict[str, Any]:
    m_recs = [r for r in records if r.get("method") == method]
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in m_recs:
        by_task.setdefault(str(r["task"]), []).append(r)

    task_stats: dict[str, Any] = {}
    replay_totals = {
        "replay_swaps_committed": 0,
        "replay_truncated": 0,
        "replay_aborts": 0,
        "replay_exhaustive_fallbacks": 0,
        "replay_splits_committed": 0,
        "replay_absent_committed": 0,
        "replay_singleton_pins": 0,
    }
    strict_ok_all = True
    for task, recs in sorted(by_task.items()):
        if task == "long_ppl":
            mean_nll = float(np.mean([float(r["mean_nll"]) for r in recs]))
            ppl = float(np.exp(mean_nll))
            task_stats[task] = {
                "n": len(recs),
                "ppl": ppl,
                "mean_nll": mean_nll,
                "wall_sec_mean": float(np.mean([float(r.get("wall_sec", 0.0)) for r in recs])),
                "live_retained_bytes_mean": float(np.mean([int(r.get("live_retained_bytes", 0)) for r in recs])),
            }
        else:
            scores = [float(r["score"]) for r in recs]
            conts = [float(r.get("exact_containment", r["score"])) for r in recs]
            task_stats[task] = {
                "n": len(recs),
                "primary_mean": float(np.mean(scores)),
                "containment_mean": float(np.mean(conts)),
                "ttft_sec_mean": float(np.mean([float(r.get("ttft_sec", 0.0)) for r in recs])),
                "wall_sec_mean": float(np.mean([float(r.get("wall_sec", 0.0)) for r in recs])),
                "live_retained_bytes_mean": float(np.mean([int(r.get("live_retained_bytes", 0)) for r in recs])),
                "per_item": {str(r["item_id"]): float(r["score"]) for r in recs},
            }
        for r in recs:
            diag = r.get("diagnostics", {})
            if diag.get("budget_satisfied") is not True:
                strict_ok_all = False
            for k in replay_totals:
                replay_totals[k] += int(diag.get(k, 0))

    four_tasks = ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa")
    macro4_f1 = float(np.mean([task_stats[t]["primary_mean"] for t in four_tasks if t in task_stats]))
    macro4_cont = float(
        np.mean([
            (task_stats[t]["containment_mean"] if t == "long_qa" else task_stats[t]["primary_mean"])
            for t in four_tasks if t in task_stats
        ])
    )
    return {
        "method": method,
        "budget_satisfied_all": strict_ok_all,
        "macro4_f1": macro4_f1,
        "macro4_containment": macro4_cont,
        "replay_invariants": replay_totals,
        "tasks": task_stats,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v08-json", type=Path, required=True)
    p.add_argument("--phaseb-json", type=Path, default=Path("results_v07_phaseb/ablation_4k_countonly_replay.json"))
    p.add_argument("--out-dir", type=Path, default=Path("results_v08_track1"))
    args = p.parse_args()

    v08_data = json.loads(args.v08_json.read_text(encoding="utf-8"))
    v08_recs = v08_data.get("records", v08_data)
    pb_recs = json.loads(args.phaseb_json.read_text(encoding="utf-8")).get("records", []) if args.phaseb_json.exists() else []

    methods = ("cf2_c2c_calibrated", "cf2_c2c_countonly", "cf2_c2c_countonly_realloc")
    v08_sum = {m: _summarize_arm(v08_recs, m) for m in methods}
    pb_sum = {m: _summarize_arm(pb_recs, m) for m in ("cf2_c2c_calibrated", "cf2_c2c_countonly") if pb_recs}

    # Exact item-by-item diff vs Phase B for calibrated & countonly
    phaseb_diffs: dict[str, Any] = {}
    for m in ("cf2_c2c_calibrated", "cf2_c2c_countonly"):
        if m not in pb_sum:
            continue
        changed_items: list[dict[str, Any]] = []
        for task in ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa"):
            p_map = pb_sum[m]["tasks"].get(task, {}).get("per_item", {})
            v_map = v08_sum[m]["tasks"].get(task, {}).get("per_item", {})
            for iid, v_sc in v_map.items():
                if iid in p_map and abs(v_sc - p_map[iid]) > 1e-9:
                    changed_items.append({"task": task, "item_id": iid, "phaseb": p_map[iid], "v08": v_sc})
        phaseb_diffs[m] = {
            "n_changed_items": len(changed_items),
            "changed_items": changed_items,
            "delta_macro4_f1": v08_sum[m]["macro4_f1"] - pb_sum[m]["macro4_f1"],
            "delta_macro4_cont": v08_sum[m]["macro4_containment"] - pb_sum[m]["macro4_containment"],
            "delta_ppl": v08_sum[m]["tasks"]["long_ppl"]["ppl"] - pb_sum[m]["tasks"]["long_ppl"]["ppl"],
        }

    out = {"v08": v08_sum, "phaseb": pb_sum, "phaseb_diffs": phaseb_diffs}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "audit_c_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# Audit C — 4K `val` (`N=8`) Transactional Replay & `cf2_c2c_countonly_realloc` Verification",
        "",
        "| Method | S-NIAH | Overflow | FWE | QA-F1 (Cont) | Macro4-F1 | Macro4-Cont | PPL (↓) | `replay_aborts` | `replay_truncated` | `exhaustive_fb` | `swaps_committed` | Strict Budget OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in methods:
        s = v08_sum[m]
        t = s["tasks"]
        ri = s["replay_invariants"]
        md.append(
            f"| `{m}` | {t['s_niah']['primary_mean']:.3f} | {t['mk_niah_overflow']['primary_mean']:.3f} | "
            f"{t['fwe_agg']['primary_mean']:.3f} | {t['long_qa']['primary_mean']:.3f} ({t['long_qa']['containment_mean']:.3f}) | "
            f"**{s['macro4_f1']:.4f}** | **{s['macro4_containment']:.4f}** | **{t['long_ppl']['ppl']:.3f}** | "
            f"{ri['replay_aborts']} | {ri['replay_truncated']} | {ri['replay_exhaustive_fallbacks']} | "
            f"{ri['replay_swaps_committed']} | `{s['budget_satisfied_all']}` |"
        )
    md += ["", "## Phase B Comparison (Did Transactional Replay Change Any 4K `val` Score?)"]
    for m, d in phaseb_diffs.items():
        md.append(
            f"- `{m}`: **{d['n_changed_items']} changed items** (ΔMacro4-F1 = `{d['delta_macro4_f1']:+.4f}`, "
            f"ΔMacro4-Cont = `{d['delta_macro4_cont']:+.4f}`, ΔPPL = `{d['delta_ppl']:+.4f}`)"
        )
        for ci in d["changed_items"]:
            md.append(f"  - `{ci['task']}` `{ci['item_id']}`: Phase B `{ci['phaseb']:.4f}` -> v08 `{ci['v08']:.4f}`")
    (args.out_dir / "audit_c_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
