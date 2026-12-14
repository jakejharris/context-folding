#!/usr/bin/env python3
"""Preregistered Primary-Analysis Entry Point for Context Folding v08 Phase C (Review P0-12 / P0-14).

Enforces fail-closed scientific integrity:
  1. Verifies exact `item_fingerprint` equality and 100% complete pairing across compared arms
     (raises ValueError on ANY missing item, duplicate item, or fingerprint mismatch — NEVER silently
     averages an intersection!).
  2. Computes the preregistered primary endpoint **M4C (Containment-Macro4)**:
         M4C = 0.25 * (s_niah_EM + mk_niah_overflow_EM + fwe_agg_F1 + long_qa_containment)
     alongside secondary Macro4-F1 and 6-task RULER macro.
  3. Performs paired within-stratum bootstrap 95% CIs (`n_boot=100_000`, frozen seed `20261212`).
  4. Computes exact two-sided sign-flip p-values (exact 2^k enumeration for k <= 18 nonzero diffs,
     paired Monte Carlo sign-flip for k > 18) and exact two-sided McNemar p-values on binary tasks.
  5. Applies Holm-Bonferroni familywise multiplicity adjustment across the frozen headline family H1-H6.
  6. Reports all 4 leave-one-task-out (LOTO) estimates, both Overflow subtypes (`categorical_majority`
     and `evicted_fact`), document-level paired NLL differences & CIs, and the predeclared Phase
     promotion decision rule (H4).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest

CORE_M4C_TASKS: tuple[str, ...] = ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa")
RULER_MACRO6_TASKS: tuple[str, ...] = (
    "ruler_niah_single",
    "ruler_niah_multikey",
    "ruler_vt",
    "ruler_cwe",
    "ruler_fwe",
    "ruler_qa",
)
OVERFLOW_SUBMODES: tuple[str, ...] = ("categorical_majority", "evicted_fact")
FROZEN_BOOTSTRAP_SEED: int = 20261212
DEFAULT_N_BOOT: int = 100_000

# Canonical frozen cell specs for Phase C confirmatory provenance validation (Review P0-2).
FROZEN_CELL_SPECS: dict[str, dict[str, Any]] = {
    "qwen2_5_3b:16384": {
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "split": "confirm_v08",
        "target_length": 16384,
        "budget_pct": 12.5,
    },
    "qwen2_5_3b:4096": {
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "split": "confirm_v08",
        "target_length": 4096,
        "budget_pct": 15.0,
    },
    "smollm2_1_7b:4096": {
        "model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "split": "confirm_v08",
        "target_length": 4096,
        "budget_pct": 15.0,
    },
    "smollm2_1_7b:6144": {
        "model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "split": "confirm_v08",
        "target_length": 6144,
        "budget_pct": 15.0,
    },
}


@dataclass(frozen=True)
class HypothesisSpec:
    hid: str
    description: str
    method_a: str
    method_b: str
    cell_key: str
    endpoint: str  # "M4C" or "RULER_macro6"
    tasks: tuple[str, ...]


DEFAULT_PHASE_C_HYPOTHESES: tuple[HypothesisSpec, ...] = (
    HypothesisSpec(
        hid="H1",
        description="CF-Count-Realloc vs H2O-Q4+Replay, Qwen2.5-3B 16K (12.5% cap)",
        method_a="cf2_c2c_countonly_realloc",
        method_b="h2o_q4_replay",
        cell_key="qwen2_5_3b:16384",
        endpoint="M4C",
        tasks=CORE_M4C_TASKS,
    ),
    HypothesisSpec(
        hid="H2",
        description="CF-Count-Realloc vs H2O-Q4+Replay, Qwen2.5-3B 4K (15% cap)",
        method_a="cf2_c2c_countonly_realloc",
        method_b="h2o_q4_replay",
        cell_key="qwen2_5_3b:4096",
        endpoint="M4C",
        tasks=CORE_M4C_TASKS,
    ),
    HypothesisSpec(
        hid="H3",
        description="CF-Count-Realloc vs H2O-Q4+Replay, SmolLM2-1.7B 4K (15% cap)",
        method_a="cf2_c2c_countonly_realloc",
        method_b="h2o_q4_replay",
        cell_key="smollm2_1_7b:4096",
        endpoint="M4C",
        tasks=CORE_M4C_TASKS,
    ),
    HypothesisSpec(
        hid="H4",
        description="CF-Phase vs CF-Count-Realloc, Qwen2.5-3B 16K (12.5% cap)",
        method_a="cf2_c2c_calibrated",
        method_b="cf2_c2c_countonly_realloc",
        cell_key="qwen2_5_3b:16384",
        endpoint="M4C",
        tasks=CORE_M4C_TASKS,
    ),
    HypothesisSpec(
        hid="H5",
        description="CF-Count-Realloc (no replay) vs H2O-Q4 (no replay), Qwen2.5-3B 16K (12.5% cap)",
        method_a="cf2_c2c_countonly_realloc_no_replay",
        method_b="h2o_q4",
        cell_key="qwen2_5_3b:16384",
        endpoint="M4C",
        tasks=CORE_M4C_TASKS,
    ),
    HypothesisSpec(
        hid="H6",
        description="CF-Count-Realloc vs prespecified strongest eligible contemporary comparator, Qwen2.5-3B 16K RULER",
        method_a="cf2_c2c_countonly_realloc",
        method_b="keydiff",
        cell_key="qwen2_5_3b:16384",
        endpoint="RULER_macro6",
        tasks=RULER_MACRO6_TASKS,
    ),
)


def extract_primary_metric(rec: dict[str, Any], *, metric_mode: str = "primary") -> float:
    """Extract the exact prespecified primary outcome for a record (M4C uses QA exact_containment!)."""
    task = str(rec["task"])
    if metric_mode == "primary":
        if task == "long_qa":
            if "exact_containment" not in rec:
                raise ValueError(f"Missing 'exact_containment' on long_qa record {rec.get('item_id')!r}")
            return float(rec["exact_containment"])
        if task in ("s_niah", "mk_niah_overflow"):
            if "exact_match" in rec:
                return float(rec["exact_match"])
            return float(rec["score"])
        if task == "fwe_agg":
            if "top3_f1" in rec:
                return float(rec["top3_f1"])
            return float(rec["score"])
        if task == "long_ppl":
            if "mean_nll" not in rec:
                raise ValueError(f"Missing 'mean_nll' on long_ppl record {rec.get('item_id')!r}")
            return float(rec["mean_nll"])
        if "score" not in rec:
            raise ValueError(f"Missing 'score' on {task} record {rec.get('item_id')!r}")
        return float(rec["score"])
    if metric_mode == "f1":
        if task == "long_qa":
            return float(rec.get("token_f1", rec["score"]))
        return extract_primary_metric(rec, metric_mode="primary")
    raise ValueError(f"Unknown metric_mode={metric_mode!r}")


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def exact_mcnemar_test(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test for independent binary item outcomes."""
    arr_a = np.asarray(a, dtype=np.float64) > 0.5
    arr_b = np.asarray(b, dtype=np.float64) > 0.5
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size == 0:
        raise ValueError(f"Invalid binary arrays for McNemar test: {arr_a.shape} vs {arr_b.shape}")
    n10 = int(np.sum(arr_a & (~arr_b)))
    n01 = int(np.sum((~arr_a) & arr_b))
    n_disc = n10 + n01
    p_val = 1.0 if n_disc == 0 else float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n": int(arr_a.size),
        "a_only_wins": n10,
        "b_only_wins": n01,
        "discordant": n_disc,
        "diff": float(np.mean(arr_a.astype(np.float64) - arr_b.astype(np.float64))),
        "p_value": p_val,
    }


def paired_sign_flip_pvalue(
    diffs: Sequence[float],
    *,
    exact_max_nonzero: int = 18,
    n_mc: int = DEFAULT_N_BOOT,
    seed: int = FROZEN_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Exact two-sided sign-flip randomization p-value (enumerating all 2^k signs when k <= exact_max_nonzero)."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("diffs must be a non-empty 1D sequence")
    nz = d[np.abs(d) > 1e-12]
    k = int(nz.size)
    if k == 0:
        return {"p_value": 1.0, "method": "exact_zero_diff", "n_nonzero": 0}
    obs = abs(float(np.sum(nz)))
    if k <= exact_max_nonzero:
        # Exact enumeration over all 2^k sign assignments in vectorized chunks
        n_states = 1 << k
        # Use bitmasks to avoid large memory; 2^18 = 262,144 fits trivially in < 8 MB
        idx = np.arange(n_states, dtype=np.uint32)[:, None]
        bits = ((idx >> np.arange(k, dtype=np.uint32)[None, :]) & 1).astype(np.float64) * 2.0 - 1.0
        sums = np.abs(bits @ nz)
        ge = int(np.sum(sums >= obs - 1e-12))
        return {"p_value": float(ge / n_states), "method": "exact_enumeration", "n_nonzero": k}

    rng = np.random.default_rng(seed)
    ge = 0
    chunk = 10_000
    rem = int(n_mc)
    while rem > 0:
        c = min(chunk, rem)
        signs = rng.choice((-1.0, 1.0), size=(c, k))
        sums = np.abs(signs @ nz)
        ge += int(np.sum(sums >= obs - 1e-12))
        rem -= c
    return {"p_value": float((ge + 1) / (n_mc + 1)), "method": f"monte_carlo_{n_mc}", "n_nonzero": k}


def stratified_paired_bootstrap(
    diffs_by_task: dict[str, np.ndarray],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = FROZEN_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired within-stratum bootstrap 95% CI & sign-flip p-value for equally-weighted composite mean."""
    tasks = list(diffs_by_task.keys())
    if not tasks:
        raise ValueError("diffs_by_task must be non-empty")
    task_means = [float(np.mean(diffs_by_task[t])) for t in tasks]
    obs_diff = float(np.mean(task_means))

    rng = np.random.default_rng(seed)
    boot_totals = np.zeros(n_boot, dtype=np.float64)
    inv_t = 1.0 / float(len(tasks))

    # Vectorized chunked bootstrap for exact 100,000 resamples with bounded RAM
    chunk = 10_000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        c = end - start
        acc = np.zeros(c, dtype=np.float64)
        for t in tasks:
            arr = diffs_by_task[t]
            n_t = int(arr.size)
            idx = rng.integers(0, n_t, size=(c, n_t))
            acc += arr[idx].mean(axis=1) * inv_t
        boot_totals[start:end] = acc

    ci_lo = float(np.quantile(boot_totals, alpha / 2.0))
    ci_hi = float(np.quantile(boot_totals, 1.0 - alpha / 2.0))

    # Exact stratified sign-flip: scale each item's diff by (1 / (T * n_t)) so sum == obs_diff!
    scaled_diffs: list[float] = []
    for t in tasks:
        arr = diffs_by_task[t]
        w = inv_t / float(arr.size)
        scaled_diffs.extend((arr * w).tolist())
    sf = paired_sign_flip_pvalue(scaled_diffs, exact_max_nonzero=18, n_mc=n_boot, seed=seed + 17)
    return {
        "diff": obs_diff,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "se_boot": float(np.std(boot_totals, ddof=1)),
        "p_value": float(sf["p_value"]),
        "p_method": sf["method"],
        "n_nonzero_diffs": int(sf["n_nonzero"]),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def verify_complete_pairing_and_fingerprints(
    records: Sequence[dict[str, Any]],
    *,
    method_a: str,
    method_b: str,
    tasks: Sequence[str],
    expected_n_per_task: int | None = None,
    require_fingerprints: bool = True,
) -> dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Fail-closed pairing verifier.

    Raises ValueError immediately if:
      - Either arm is missing any task or has 0 items for a task,
      - Duplicate item_ids exist within a (method, task) cell,
      - Item ID sets do not match 100% identically between method_a and method_b,
      - `expected_n_per_task` is specified and any task has a different count,
      - `item_fingerprint` is missing (when required) or disagrees between paired records!
    """
    by_mt: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for rec in records:
        m = str(rec.get("method", ""))
        t = str(rec.get("task", ""))
        if m not in (method_a, method_b) or t not in tasks:
            continue
        iid = str(rec.get("item_id", ""))
        if not iid:
            raise ValueError(f"Record missing item_id for method={m!r}, task={t!r}")
        bucket = by_mt.setdefault((m, t), {})
        if iid in bucket:
            raise ValueError(f"Duplicate item_id={iid!r} for method={m!r}, task={t!r}")
        bucket[iid] = rec

    paired: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for t in tasks:
        map_a = by_mt.get((method_a, t), {})
        map_b = by_mt.get((method_b, t), {})
        if not map_a or not map_b:
            raise ValueError(
                f"Incomplete pairing for task={t!r}: {method_a} has {len(map_a)} items, "
                f"{method_b} has {len(map_b)} items"
            )
        keys_a = set(map_a.keys())
        keys_b = set(map_b.keys())
        if keys_a != keys_b:
            only_a = sorted(keys_a - keys_b)[:5]
            only_b = sorted(keys_b - keys_a)[:5]
            raise ValueError(
                f"Incomplete pairing mismatch on task={t!r} ({method_a} vs {method_b}): "
                f"missing_in_{method_b}={only_a}, missing_in_{method_a}={only_b}"
            )
        if expected_n_per_task is not None and len(keys_a) != expected_n_per_task:
            raise ValueError(
                f"Cardinality mismatch on task={t!r}: got {len(keys_a)} paired items, expected {expected_n_per_task}"
            )
        pairs_t: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for iid in sorted(keys_a):
            ra = map_a[iid]
            rb = map_b[iid]
            fp_a = str(ra.get("item_fingerprint") or "")
            fp_b = str(rb.get("item_fingerprint") or "")
            if require_fingerprints and (not fp_a or not fp_b):
                raise ValueError(
                    f"Missing item_fingerprint on paired item_id={iid!r} ({method_a}={fp_a!r}, {method_b}={fp_b!r})"
                )
            if fp_a and fp_b and fp_a != fp_b:
                raise ValueError(
                    f"item_fingerprint mismatch on item_id={iid!r} ({method_a}={fp_a!r} != {method_b}={fp_b!r})"
                )
            pairs_t.append((ra, rb))
        paired[t] = pairs_t
    return paired


def analyze_paired_contrast(
    records: Sequence[dict[str, Any]],
    *,
    method_a: str,
    method_b: str,
    tasks: Sequence[str] = CORE_M4C_TASKS,
    expected_n_per_task: int | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = FROZEN_BOOTSTRAP_SEED,
    require_fingerprints: bool = True,
) -> dict[str, Any]:
    """Full preregistered paired analysis for one contrast (M4C or RULER macro, LOTO, subtypes, McNemar)."""
    paired = verify_complete_pairing_and_fingerprints(
        records,
        method_a=method_a,
        method_b=method_b,
        tasks=tasks,
        expected_n_per_task=expected_n_per_task,
        require_fingerprints=require_fingerprints,
    )

    diffs_primary: dict[str, np.ndarray] = {}
    diffs_f1: dict[str, np.ndarray] = {}
    per_task: dict[str, Any] = {}
    overflow_subtypes: dict[str, Any] = {}

    for t in tasks:
        pairs_t = paired[t]
        va = np.array([extract_primary_metric(ra, metric_mode="primary") for ra, _ in pairs_t], dtype=np.float64)
        vb = np.array([extract_primary_metric(rb, metric_mode="primary") for _, rb in pairs_t], dtype=np.float64)
        da = va - vb
        diffs_primary[t] = da

        va_f1 = np.array([extract_primary_metric(ra, metric_mode="f1") for ra, _ in pairs_t], dtype=np.float64)
        vb_f1 = np.array([extract_primary_metric(rb, metric_mode="f1") for _, rb in pairs_t], dtype=np.float64)
        diffs_f1[t] = va_f1 - vb_f1

        boot_t = stratified_paired_bootstrap({t: da}, n_boot=n_boot, seed=seed + hash(t) % 10007)
        t_res: dict[str, Any] = {
            "n": int(len(pairs_t)),
            "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)),
            "diff": float(np.mean(da)),
            "ci_low": boot_t["ci_low"],
            "ci_high": boot_t["ci_high"],
            "sign_flip_p": boot_t["p_value"],
        }
        if t in ("s_niah", "mk_niah_overflow", "long_qa"):
            t_res["mcnemar"] = exact_mcnemar_test(va, vb)
        if t == "long_qa":
            t_res["token_f1_mean_a"] = float(np.mean(va_f1))
            t_res["token_f1_mean_b"] = float(np.mean(vb_f1))
            t_res["token_f1_diff"] = float(np.mean(va_f1 - vb_f1))
        per_task[t] = t_res

        if t == "mk_niah_overflow":
            for sm in OVERFLOW_SUBMODES:
                sub_pairs = [(ra, rb) for ra, rb in pairs_t if str(ra.get("submode", "")) == sm]
                if sub_pairs:
                    sa = np.array([extract_primary_metric(ra) for ra, _ in sub_pairs], dtype=np.float64)
                    sb = np.array([extract_primary_metric(rb) for _, rb in sub_pairs], dtype=np.float64)
                    overflow_subtypes[sm] = {
                        "n": len(sub_pairs),
                        "mean_a": float(np.mean(sa)),
                        "mean_b": float(np.mean(sb)),
                        "diff": float(np.mean(sa - sb)),
                        "mcnemar": exact_mcnemar_test(sa, sb),
                    }

    primary_boot = stratified_paired_bootstrap(diffs_primary, n_boot=n_boot, seed=seed)
    f1_boot = stratified_paired_bootstrap(diffs_f1, n_boot=n_boot, seed=seed + 101)

    # All leave-one-task-out (LOTO) estimates!
    loto: dict[str, Any] = {}
    if len(tasks) >= 2:
        for drop_t in tasks:
            sub_map = {k: v for k, v in diffs_primary.items() if k != drop_t}
            loto[f"drop_{drop_t}"] = stratified_paired_bootstrap(sub_map, n_boot=min(n_boot, 25_000), seed=seed + 31)

    mean_a_macro = float(np.mean([per_task[t]["mean_a"] for t in tasks]))
    mean_b_macro = float(np.mean([per_task[t]["mean_b"] for t in tasks]))

    return {
        "method_a": method_a,
        "method_b": method_b,
        "tasks": list(tasks),
        "n_per_task": {t: int(len(paired[t])) for t in tasks},
        "mean_a": mean_a_macro,
        "mean_b": mean_b_macro,
        "primary": primary_boot,
        "secondary_macro_f1": f1_boot,
        "per_task": per_task,
        "leave_one_task_out": loto,
        "overflow_subtypes": overflow_subtypes,
    }


def analyze_paired_ppl(
    records: Sequence[dict[str, Any]],
    *,
    method_a: str,
    method_b: str,
    expected_n_docs: int | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = FROZEN_BOOTSTRAP_SEED,
    require_fingerprints: bool = True,
) -> dict[str, Any]:
    """Document-level paired NLL analysis with 95% bootstrap CI & exact sign-flip p-value."""
    paired = verify_complete_pairing_and_fingerprints(
        records,
        method_a=method_a,
        method_b=method_b,
        tasks=("long_ppl",),
        expected_n_per_task=expected_n_docs,
        require_fingerprints=require_fingerprints,
    )["long_ppl"]

    nll_a = np.array([float(ra["mean_nll"]) for ra, _ in paired], dtype=np.float64)
    nll_b = np.array([float(rb["mean_nll"]) for _, rb in paired], dtype=np.float64)
    dnll = nll_a - nll_b  # Negative means method_a has LOWER (better) NLL / PPL!
    boot = stratified_paired_bootstrap({"long_ppl": dnll}, n_boot=n_boot, seed=seed + 709)
    mean_a = float(np.mean(nll_a))
    mean_b = float(np.mean(nll_b))
    delta = float(np.mean(dnll))
    return {
        "method_a": method_a,
        "method_b": method_b,
        "n_docs": int(len(paired)),
        "mean_nll_a": mean_a,
        "mean_nll_b": mean_b,
        "delta_nll": delta,
        "delta_nll_ci_low": boot["ci_low"],
        "delta_nll_ci_high": boot["ci_high"],
        "p_value": boot["p_value"],
        "p_method": boot["p_method"],
        "ppl_a": float(math.exp(mean_a)),
        "ppl_b": float(math.exp(mean_b)),
        "ppl_ratio_a_over_b": float(math.exp(delta)),
    }


def evaluate_phase_promotion_rule(
    h4_result: dict[str, Any],
    *,
    p_holm: float,
    min_meaningful_m4c_gain: float = 0.02,
    max_qa_regression: float = 0.02,
    ppl_result: dict[str, Any] | None = None,
    max_nll_regression: float = 0.05,
    latency_ratio: float | None = None,
    max_latency_ratio: float = 2.0,
) -> dict[str, Any]:
    """Evaluate Review P0-14 predeclared Phase promotion gate (H4: Phase vs Count-Realloc)."""
    diff = float(h4_result["primary"]["diff"])
    qa_diff = float(h4_result["per_task"]["long_qa"]["diff"]) if "long_qa" in h4_result["per_task"] else float("nan")
    ppl_ok = bool(
        ppl_result is not None
        and "delta_nll" in ppl_result
        and math.isfinite(float(ppl_result["delta_nll"]))
        and float(ppl_result["delta_nll"]) <= max_nll_regression
    )
    lat_ok = bool(
        latency_ratio is not None
        and math.isfinite(float(latency_ratio))
        and float(latency_ratio) <= max_latency_ratio
    )
    checks = {
        "clears_holm_superiority": bool(math.isfinite(p_holm) and p_holm < 0.05 and diff > 0.0),
        "meets_meaningful_margin": bool(diff >= min_meaningful_m4c_gain),
        "no_critical_qa_regression": bool(math.isfinite(qa_diff) and qa_diff >= -max_qa_regression),
        "no_critical_ppl_regression": ppl_ok,
        "within_latency_limit": lat_ok,
    }
    promote = all(checks.values())
    return {
        "promote_phase_over_realloc": bool(promote),
        "decision": "PROMOTE_PHASE" if promote else "KEEP_COUNT_REALLOC",
        "h4_m4c_diff": diff,
        "h4_p_holm": float(p_holm),
        "h4_ppl_delta_nll": (None if ppl_result is None or "delta_nll" not in ppl_result else float(ppl_result["delta_nll"])),
        "h4_latency_ratio": (None if latency_ratio is None else float(latency_ratio)),
        "checks": checks,
    }


def _extract_hardware_tag(rec: dict[str, Any]) -> str | None:
    """Extract normalized hardware / GPU tag from a record if present."""
    for key in ("device_name", "hardware"):
        val = rec.get(key)
        if val is not None:
            s = str(val).strip()
            if s:
                return s
    return None


def _parse_positive_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _load_manifest_obj(manifest: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(manifest, (str, Path)):
        return json.loads(Path(manifest).read_text(encoding="utf-8"))
    if isinstance(manifest, dict):
        return manifest
    raise TypeError(f"Expected manifest dict or path, got {type(manifest).__name__}")


def _resolve_manifest_cell_spec(
    manifest_obj: dict[str, Any],
    cell_key: str,
    *,
    power_tier: int | None = None,
) -> dict[str, Any]:
    """Resolve frozen cell provenance + expected cardinality from manifest (fail-closed)."""
    sample_sizes = manifest_obj.get("sample_sizes", {})
    if power_tier is not None:
        tiers = sample_sizes.get("verified_power_tiers")
        if tiers is not None and int(power_tier) not in [int(t) for t in tiers]:
            raise ValueError(
                f"Requested power_tier={power_tier} is not in manifest verified_power_tiers={tiers}"
            )
        req_n = int(power_tier)
    else:
        raw_n = sample_sizes.get("confirmatory_n_per_task_verified_in_manifest")
        if raw_n is None:
            raise ValueError("Manifest missing sample_sizes.confirmatory_n_per_task_verified_in_manifest")
        req_n = int(raw_n)

    manifest_specs = manifest_obj.get("cell_specs", {})
    if cell_key in manifest_specs:
        base = dict(manifest_specs[cell_key])
    elif cell_key in FROZEN_CELL_SPECS:
        base = dict(FROZEN_CELL_SPECS[cell_key])
    else:
        raise ValueError(f"Unknown cell_key={cell_key!r} not present in manifest cell_specs or FROZEN_CELL_SPECS")

    exp_n = req_n if power_tier is not None else int(base.get("expected_n_per_task", req_n))
    exp_docs = req_n if power_tier is not None else int(base.get("expected_n_docs", req_n))
    return {
        "model": str(base["model"]),
        "split": str(base.get("split", "confirm_v08")),
        "target_length": int(base["target_length"]),
        "budget_pct": float(base["budget_pct"]),
        "expected_n_per_task": exp_n,
        "expected_n_docs": exp_docs,
    }


def verify_cell_provenance_against_spec(
    records: Sequence[dict[str, Any]],
    *,
    cell_key: str,
    spec: dict[str, Any],
    methods: Sequence[str],
    tasks: Sequence[str],
) -> None:
    """Fail-closed validation of split, model, target_length, and budget_pct on every evaluated record."""
    exp_split = str(spec["split"])
    exp_model = str(spec["model"])
    exp_len = int(spec["target_length"])
    exp_budget = float(spec["budget_pct"])
    method_set = set(methods)
    task_set = set(tasks)

    matched = 0
    for rec in records:
        if str(rec.get("method", "")) not in method_set or str(rec.get("task", "")) not in task_set:
            continue
        matched += 1
        iid = rec.get("item_id")
        got_split = rec.get("split")
        if str(got_split or "") != exp_split:
            raise ValueError(
                f"Cell {cell_key!r} split mismatch on item={iid!r} (method={rec.get('method')!r}, task={rec.get('task')!r}): "
                f"got split={got_split!r}, expected {exp_split!r}"
            )
        got_model = rec.get("model")
        if str(got_model or "") != exp_model:
            raise ValueError(
                f"Cell {cell_key!r} model mismatch on item={iid!r} (method={rec.get('method')!r}, task={rec.get('task')!r}): "
                f"got model={got_model!r}, expected {exp_model!r}"
            )
        got_len = rec.get("target_length")
        if got_len is None or int(got_len) != exp_len:
            raise ValueError(
                f"Cell {cell_key!r} target_length mismatch on item={iid!r}: got {got_len!r}, expected {exp_len}"
            )
        got_budget = rec.get("budget_pct")
        if got_budget is None or not math.isfinite(float(got_budget)) or abs(float(got_budget) - exp_budget) > 1e-6:
            raise ValueError(
                f"Cell {cell_key!r} budget_pct mismatch on item={iid!r}: got {got_budget!r}, expected {exp_budget}"
            )
    if matched == 0:
        raise ValueError(
            f"Cell {cell_key!r} contained 0 records matching methods={sorted(method_set)} tasks={sorted(task_set)}"
        )


def _compute_h4_ppl_and_latency(
    cell_records: Sequence[dict[str, Any]],
    *,
    method_a: str,
    method_b: str,
    tasks: Sequence[str],
    n_boot: int,
    seed: int,
    require_fingerprints: bool,
    expected_n_per_task: int | None = None,
    expected_n_docs: int | None = None,
) -> tuple[dict[str, Any] | None, float | None, dict[str, Any]]:
    """Extract paired `long_ppl` delta_nll and strictly matched-pair `wall_sec` latency ratio for H4.

    Fail-closed rules (Review P0-1 / P0-2):
      - Reads ONLY `wall_sec` (never falls back to `wall_s` or `ttft_s`).
      - Requires 100% matched `(task, item_id)` pairing across ALL items of `tasks` (zero disjoint subsets).
      - Requires finite positive `wall_sec` on EVERY matched pair.
      - Requires identical `device_name` / `hardware` tag across `method_a` and `method_b` on every pair
        (fails closed to `latency_ratio=None` -> `within_latency_limit=False` on any mismatch or missing timing).
      - Enforces `expected_n_docs` on `long_ppl` whenever specified by manifest (raises ValueError on truncation).
    """
    ppl_recs = [r for r in cell_records if r.get("task") == "long_ppl" and r.get("method") in (method_a, method_b)]
    ppl_result: dict[str, Any] | None = None
    if expected_n_docs is not None:
        ppl_result = analyze_paired_ppl(
            ppl_recs,
            method_a=method_a,
            method_b=method_b,
            expected_n_docs=expected_n_docs,
            n_boot=n_boot,
            seed=seed,
            require_fingerprints=require_fingerprints,
        )
    elif ppl_recs:
        has_a = any(r.get("method") == method_a for r in ppl_recs)
        has_b = any(r.get("method") == method_b for r in ppl_recs)
        if has_a and has_b:
            ppl_result = analyze_paired_ppl(
                ppl_recs,
                method_a=method_a,
                method_b=method_b,
                expected_n_docs=None,
                n_boot=n_boot,
                seed=seed,
                require_fingerprints=require_fingerprints,
            )

    paired = verify_complete_pairing_and_fingerprints(
        cell_records,
        method_a=method_a,
        method_b=method_b,
        tasks=tasks,
        expected_n_per_task=expected_n_per_task,
        require_fingerprints=require_fingerprints,
    )

    sum_a = 0.0
    sum_b = 0.0
    n_pairs = 0
    timing_ok = True
    hardware_ok = True
    failure_reason: str | None = None
    seen_hw_a: set[str | None] = set()
    seen_hw_b: set[str | None] = set()

    for t in tasks:
        for ra, rb in paired[t]:
            wa = _parse_positive_finite_float(ra.get("wall_sec"))
            wb = _parse_positive_finite_float(rb.get("wall_sec"))
            if wa is None or wb is None:
                timing_ok = False
                if failure_reason is None:
                    failure_reason = (
                        f"missing_or_invalid_wall_sec on task={t!r} item_id={ra.get('item_id')!r} "
                        f"({method_a}={ra.get('wall_sec')!r}, {method_b}={rb.get('wall_sec')!r})"
                    )
            else:
                sum_a += wa
                sum_b += wb
                n_pairs += 1

            hw_a = _extract_hardware_tag(ra)
            hw_b = _extract_hardware_tag(rb)
            seen_hw_a.add(hw_a)
            seen_hw_b.add(hw_b)
            if hw_a != hw_b:
                hardware_ok = False
                if failure_reason is None:
                    failure_reason = (
                        f"hardware_mismatch on task={t!r} item_id={ra.get('item_id')!r} "
                        f"({method_a}={hw_a!r} != {method_b}={hw_b!r})"
                    )

    if len(seen_hw_a) > 1 or len(seen_hw_b) > 1:
        hardware_ok = False
        if failure_reason is None:
            failure_reason = f"mixed_hardware_within_arm (a={sorted(map(str, seen_hw_a))}, b={sorted(map(str, seen_hw_b))})"

    latency_ratio: float | None = None
    if timing_ok and hardware_ok and n_pairs > 0 and sum_b > 0.0:
        latency_ratio = sum_a / sum_b

    latency_meta = {
        "n_matched_pairs": int(n_pairs),
        "timing_ok": bool(timing_ok),
        "hardware_ok": bool(hardware_ok),
        "hardware_a": sorted(x for x in seen_hw_a if x is not None),
        "hardware_b": sorted(x for x in seen_hw_b if x is not None),
        "failure_reason": failure_reason,
    }
    return ppl_result, latency_ratio, latency_meta


def analyze_phase_c_family(
    records_by_cell: dict[str, Sequence[dict[str, Any]]],
    *,
    hypotheses: Sequence[HypothesisSpec] = DEFAULT_PHASE_C_HYPOTHESES,
    expected_n_by_cell: dict[str, int] | None = None,
    manifest: dict[str, Any] | str | Path | None = None,
    power_tier: int | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = FROZEN_BOOTSTRAP_SEED,
    require_fingerprints: bool = True,
) -> dict[str, Any]:
    """Run all preregistered hypotheses H1-H6 with familywise Holm-Bonferroni adjustment."""
    manifest_obj = _load_manifest_obj(manifest) if manifest is not None else None
    resolved_cell_specs: dict[str, dict[str, Any]] = {}
    if manifest_obj is not None:
        for h in hypotheses:
            if h.cell_key not in resolved_cell_specs:
                resolved_cell_specs[h.cell_key] = _resolve_manifest_cell_spec(
                    manifest_obj, h.cell_key, power_tier=power_tier
                )

    results: dict[str, dict[str, Any]] = {}
    raw_ps: list[float] = []
    hids: list[str] = []

    for h in hypotheses:
        if h.cell_key not in records_by_cell:
            raise ValueError(f"Missing cell {h.cell_key!r} required for preregistered hypothesis {h.hid}")
        exp_n = expected_n_by_cell.get(h.cell_key) if expected_n_by_cell else None
        if h.cell_key in resolved_cell_specs:
            cspec = resolved_cell_specs[h.cell_key]
            m_exp_n = int(cspec["expected_n_per_task"])
            if exp_n is not None and int(exp_n) != m_exp_n:
                raise ValueError(
                    f"Conflicting expected_n_by_cell[{h.cell_key!r}]={exp_n} vs manifest expected_n_per_task={m_exp_n}"
                )
            exp_n = m_exp_n
            verify_cell_provenance_against_spec(
                records_by_cell[h.cell_key],
                cell_key=h.cell_key,
                spec=cspec,
                methods=(h.method_a, h.method_b),
                tasks=h.tasks,
            )
        res = analyze_paired_contrast(
            records_by_cell[h.cell_key],
            method_a=h.method_a,
            method_b=h.method_b,
            tasks=h.tasks,
            expected_n_per_task=exp_n,
            n_boot=n_boot,
            seed=seed,
            require_fingerprints=require_fingerprints,
        )
        res["hid"] = h.hid
        res["description"] = h.description
        res["cell_key"] = h.cell_key
        res["endpoint"] = h.endpoint
        results[h.hid] = res
        raw_ps.append(float(res["primary"]["p_value"]))
        hids.append(h.hid)

    holm_ps = holm_bonferroni_adjust(raw_ps)
    for hid, p_adj in zip(hids, holm_ps):
        results[hid]["primary"]["p_holm"] = float(p_adj)
        results[hid]["primary"]["significant_holm_05"] = bool(p_adj < 0.05)

    out: dict[str, Any] = {
        "schema": "phase_c_primary_analysis_v1",
        "primary_endpoint": "M4C = 0.25 * (s_niah_EM + mk_niah_overflow_EM + fwe_agg_F1 + long_qa_containment)",
        "multiplicity_correction": "Holm-Bonferroni across preregistered family H1-H6",
        "n_boot": int(n_boot),
        "seed": int(seed),
        "manifest_enforced": bool(manifest_obj is not None),
        "hypotheses": results,
    }
    if "H4" in results:
        h4_spec = next(h for h in hypotheses if h.hid == "H4")
        h4_exp_n: int | None = expected_n_by_cell.get(h4_spec.cell_key) if expected_n_by_cell else None
        h4_exp_docs: int | None = None
        if h4_spec.cell_key in resolved_cell_specs:
            cspec = resolved_cell_specs[h4_spec.cell_key]
            h4_exp_n = int(cspec["expected_n_per_task"])
            h4_exp_docs = int(cspec["expected_n_docs"])
            verify_cell_provenance_against_spec(
                records_by_cell[h4_spec.cell_key],
                cell_key=h4_spec.cell_key,
                spec=cspec,
                methods=(h4_spec.method_a, h4_spec.method_b),
                tasks=("long_ppl",),
            )
        h4_ppl, h4_lat_ratio, h4_lat_meta = _compute_h4_ppl_and_latency(
            records_by_cell[h4_spec.cell_key],
            method_a=h4_spec.method_a,
            method_b=h4_spec.method_b,
            tasks=h4_spec.tasks,
            n_boot=n_boot,
            seed=seed,
            require_fingerprints=require_fingerprints,
            expected_n_per_task=h4_exp_n,
            expected_n_docs=h4_exp_docs,
        )
        promo = evaluate_phase_promotion_rule(
            results["H4"],
            p_holm=float(results["H4"]["primary"]["p_holm"]),
            ppl_result=h4_ppl,
            latency_ratio=h4_lat_ratio,
        )
        promo["latency_check_meta"] = h4_lat_meta
        out["phase_promotion_gate"] = promo
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Preregistered Phase C Primary Analysis (M4C + Holm H1-H6)")
    p.add_argument(
        "--cell",
        action="append",
        required=True,
        help="Cell mapping `cell_key=path/to/results.json` (repeatable, e.g. qwen2_5_3b:16384=out.json)",
    )
    p.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Frozen PHASE_C_PROTOCOL_MANIFEST.json path to enforce exact cardinality & cell provenance",
    )
    p.add_argument(
        "--power-tier",
        type=int,
        default=None,
        help="Optional verified manifest power tier (e.g. 64 or 128); defaults to manifest confirmatory N",
    )
    p.add_argument("--h6-comparator", default="keydiff", help="Prespecified contemporary comparator for H6")
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=FROZEN_BOOTSTRAP_SEED)
    p.add_argument("--out", required=True, help="Output JSON analysis path")
    args = p.parse_args()

    records_by_cell: dict[str, list[dict[str, Any]]] = {}
    for spec in args.cell:
        if "=" not in spec:
            raise ValueError(f"Expected cell_key=path, got {spec!r}")
        ck, path_s = spec.split("=", 1)
        data = json.loads(Path(path_s).read_text(encoding="utf-8"))
        file_setup = data.get("summary", {}).get("setup", {}) if isinstance(data, dict) else {}
        raw_recs = data["records"] if isinstance(data, dict) and "records" in data else data
        hydrated: list[dict[str, Any]] = []
        for r in raw_recs:
            rec = dict(r)
            for prov_key in ("model", "split", "budget_pct", "device_name"):
                if rec.get(prov_key) is None and file_setup.get(prov_key) is not None:
                    rec[prov_key] = file_setup[prov_key]
            hydrated.append(rec)
        records_by_cell[ck] = hydrated

    hyps = tuple(
        HypothesisSpec(
            hid=h.hid,
            description=h.description,
            method_a=h.method_a,
            method_b=args.h6_comparator if h.hid == "H6" else h.method_b,
            cell_key=h.cell_key,
            endpoint=h.endpoint,
            tasks=h.tasks,
        )
        for h in DEFAULT_PHASE_C_HYPOTHESES
    )
    report = analyze_phase_c_family(
        records_by_cell,
        hypotheses=hyps,
        manifest=args.manifest,
        power_tier=args.power_tier,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[analyze_phase_c] Wrote {args.out}")


if __name__ == "__main__":
    main()
