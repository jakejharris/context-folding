#!/usr/bin/env python3
"""Compute secondary contrasts S1-S3 (using the exact frozen analyze_paired_contrast bootstrap,
n_boot=100000, seed=20261212) plus S4 (16K RULER CF-Witness+Val vs H2O-Q4+Replay), AND run a
fail-closed explicit hardware + latency audit on H4 (requiring non-empty device_name == 'NVIDIA GB10'
on every H4 record, reporting both manifest 2.0x and stricter 1.25x thresholds).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from benchmarks.analyze_phase_c import (  # noqa: E402
    CORE_M4C_TASKS,
    RULER_MACRO6_TASKS as RULER_6_TASKS,
    FROZEN_BOOTSTRAP_SEED,
    DEFAULT_N_BOOT,
    analyze_paired_contrast,
    _extract_hardware_tag,
)


def load_records(path: Path) -> list[dict[str, Any]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["records"] if isinstance(d, dict) and "records" in d else list(d)


def audit_h4_hardware_and_latency(q16_records: list[dict[str, Any]], expected_gpu: str = "NVIDIA GB10") -> dict[str, Any]:
    arms = ("cf2_c2c_calibrated", "cf2_c2c_countonly_realloc")
    tasks = set(CORE_M4C_TASKS) | {"long_ppl"}
    hw_tags: dict[str, set[str]] = {m: set() for m in arms}
    ttfts: dict[str, list[float]] = {m: [] for m in arms}
    qa_scores: dict[str, list[float]] = {m: [] for m in arms}
    missing_hw = 0
    bad_hw: list[str] = []

    for r in q16_records:
        m = str(r.get("method", ""))
        t = str(r.get("task", ""))
        if m not in arms or t not in tasks:
            continue
        hw = _extract_hardware_tag(r)
        if not hw:
            missing_hw += 1
        else:
            hw_tags[m].add(hw)
            if expected_gpu not in hw:
                bad_hw.append(f"{m}:{t}:{hw}")
        v_ttft = r.get("ttft_sec")
        if v_ttft is None:
            v_ttft = r.get("ttft_s", r.get("wall_sec"))
        if v_ttft is not None:
            ttfts[m].append(float(v_ttft))
        if t == "long_qa":
            sc = r.get("containment", r.get("exact_containment", r.get("score")))
            if sc is not None:
                qa_scores[m].append(float(sc))

    med_phase = statistics.median(ttfts["cf2_c2c_calibrated"]) if ttfts["cf2_c2c_calibrated"] else None
    med_realloc = statistics.median(ttfts["cf2_c2c_countonly_realloc"]) if ttfts["cf2_c2c_countonly_realloc"] else None
    ratio = (med_phase / med_realloc) if (med_phase and med_realloc) else None
    qa_diff = (
        (sum(qa_scores["cf2_c2c_calibrated"]) / len(qa_scores["cf2_c2c_calibrated"]))
        - (sum(qa_scores["cf2_c2c_countonly_realloc"]) / len(qa_scores["cf2_c2c_countonly_realloc"]))
        if qa_scores["cf2_c2c_calibrated"] and qa_scores["cf2_c2c_countonly_realloc"]
        else None
    )
    ok_hw = (missing_hw == 0) and (len(bad_hw) == 0) and all(len(s) >= 1 for s in hw_tags.values())
    return {
        "expected_gpu": expected_gpu,
        "hardware_tags": {k: sorted(v) for k, v in hw_tags.items()},
        "missing_hw_records": missing_hw,
        "bad_hw_records": bad_hw[:10],
        "explicit_gb10_pass": ok_hw,
        "median_ttft_phase_s": round(med_phase, 4) if med_phase is not None else None,
        "median_ttft_realloc_s": round(med_realloc, 4) if med_realloc is not None else None,
        "latency_ratio": round(ratio, 4) if ratio is not None else None,
        "pass_manifest_2_0x": (ratio is not None and ratio <= 2.0),
        "pass_strict_1_25x": (ratio is not None and ratio <= 1.25),
        "h4_qa_diff": round(qa_diff, 6) if qa_diff is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q16k", required=True, type=Path)
    ap.add_argument("--q4k", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    args = ap.parse_args()

    q16 = load_records(args.q16k)
    q4 = load_records(args.q4k)

    contrasts = {
        "S1": analyze_paired_contrast(
            q16,
            method_a="cf3_count_witness_l0",
            method_b="cf2_c2c_countonly_realloc",
            tasks=CORE_M4C_TASKS,
            expected_n_per_task=64,
            n_boot=args.n_boot,
            seed=FROZEN_BOOTSTRAP_SEED,
        ),
        "S2": analyze_paired_contrast(
            q16,
            method_a="cf3_count_witness_l0_value",
            method_b="cf3_count_witness_l0",
            tasks=CORE_M4C_TASKS,
            expected_n_per_task=64,
            n_boot=args.n_boot,
            seed=FROZEN_BOOTSTRAP_SEED,
        ),
        "S3": analyze_paired_contrast(
            q4,
            method_a="cf3_count_witness_l0_value",
            method_b="cf2_c2c_countonly_realloc",
            tasks=CORE_M4C_TASKS,
            expected_n_per_task=64,
            n_boot=args.n_boot,
            seed=FROZEN_BOOTSTRAP_SEED,
        ),
        "S4_RULER_VAL_VS_H2O": analyze_paired_contrast(
            q16,
            method_a="cf3_count_witness_l0_value",
            method_b="h2o_q4_replay",
            tasks=RULER_6_TASKS,
            expected_n_per_task=64,
            n_boot=args.n_boot,
            seed=FROZEN_BOOTSTRAP_SEED,
        ),
        "S5_RULER_VAL_VS_REALLOC": analyze_paired_contrast(
            q16,
            method_a="cf3_count_witness_l0_value",
            method_b="cf2_c2c_countonly_realloc",
            tasks=RULER_6_TASKS,
            expected_n_per_task=64,
            n_boot=args.n_boot,
            seed=FROZEN_BOOTSTRAP_SEED,
        ),
    }

    h4_audit = audit_h4_hardware_and_latency(q16)
    payload = {
        "schema": "phase_c_secondary_and_h4_audit_v1",
        "seed": FROZEN_BOOTSTRAP_SEED,
        "n_boot": args.n_boot,
        "contrasts": contrasts,
        "h4_audit": h4_audit,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    for k, v in contrasts.items():
        p = v["primary"]
        print(f"  {k}: {100*p['diff']:+.2f} pp [{100*p['ci_low']:+.2f}, {100*p['ci_high']:+.2f}] p={p['p_value']:.4f}")
    print("  H4 audit:", json.dumps(h4_audit))
    if not h4_audit["explicit_gb10_pass"]:
        print("FAIL: H4 explicit NVIDIA GB10 hardware tag check failed!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
