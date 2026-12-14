"""Publication-grade statistical inference, formatting, and regression detection.

Inferential rigor (paired nonparametric testing and Holm-Bonferroni correction):
- Binary item tasks (`s_niah`, `mk_niah_overflow`, `vt`):
    Exact two-sided McNemar test (`scipy.stats.binomtest`) + paired bootstrap 95% CI.
- Continuous item tasks (`mk_niah_dense`, `tsu`, `fwe_agg`, `long_qa`):
    Exact/Monte-Carlo paired sign-flip permutation test (`paired_sign_flip_test`)
    + Wilcoxon signed-rank test + paired bootstrap 95% CI.
- Long-context perplexity (`long_ppl`):
    Document-level paired sign-flip test + Wilcoxon signed-rank test + document-level
    paired bootstrap 95% CI over independent non-overlapping documents within the same L
    (NEVER pooling dependent adjacent token NLLs across documents or across lengths!).
- Multiplicity control:
    Exact step-down Holm-Bonferroni (`holm_bonferroni`) across contrasts within each cell.
- Uncentered bootstrap zero-crossing (`p_boot`) is NEVER used as an inferential p-value;
  bootstrap is used strictly for 95% confidence intervals.
- Separate reporting of Live Retained MiB (% Full KV) and Active Read MiB.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy import stats as scipy_stats

DEFAULT_BOOT_SEED = 20261209
DEFAULT_N_BOOT = 10_000
DEFAULT_N_PERMS = 100_000

DEFAULT_BASELINE_METHODS = (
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
    "quest_fixed_block",
    "fixed_grid_ablation",
    "quest_query_aware",
)

DEFAULT_TARGET_METHODS = (
    "sparse_only",
    "fold_only",
    "hybrid_mean",
    "hybrid_stein",
    "hybrid_delta",
    "hybrid_novel",
    "v2_bf16",
    "v2_rht_q4",
    "v2_tape_replay",
    "v2_full",
    "cf2_safe_int8",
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
    "cf2_replay_only",
)


def mcnemar_exact(a: Sequence[int | bool | float], b: Sequence[int | bool | float]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing binary outcomes `a` vs `b`.

    Returns positive `diff = mean(a) - mean(b)` when method `a` outperforms `b`.
    Uses `scipy.stats.binomtest` on discordant pairs `(a_only, b_only)`.
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError(f"Expected equal 1D sequences, got {arr_a.shape} vs {arr_b.shape}")
    n = int(arr_a.size)
    if n == 0:
        raise ValueError("Cannot run McNemar test on empty sequences")

    bin_a = arr_a > 0.5
    bin_b = arr_b > 0.5

    both_correct = int(np.sum(bin_a & bin_b))
    both_wrong = int(np.sum((~bin_a) & (~bin_b)))
    a_only = int(np.sum(bin_a & (~bin_b)))
    b_only = int(np.sum((~bin_a) & bin_b))
    n_disc = a_only + b_only

    if n_disc == 0:
        p_value = 1.0
    else:
        res = scipy_stats.binomtest(k=min(a_only, b_only), n=n_disc, p=0.5, alternative="two-sided")
        p_value = float(res.pvalue)

    mean_a = float(np.mean(bin_a))
    mean_b = float(np.mean(bin_b))
    return {
        "test": "mcnemar_exact",
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": mean_a - mean_b,
        "a_only": a_only,
        "b_only": b_only,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "n_discordant": n_disc,
        "p_value": p_value,
        "p_mcnemar": p_value,
    }


def paired_sign_flip_test(
    a: Sequence[float],
    b: Sequence[float],
    n_perms: int = DEFAULT_N_PERMS,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Exact (n <= 20) or Monte-Carlo (n > 20) two-sided paired sign-flip permutation test.

    Under paired exchangeability H_0, each independent item/document difference d_i = a_i - b_i
    is symmetrically distributed around 0, so all sign vectors s in {-1, +1}^n are equally likely.
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError(f"Expected equal 1D sequences, got {arr_a.shape} vs {arr_b.shape}")
    n = int(arr_a.size)
    if n == 0:
        raise ValueError("Cannot run paired sign-flip test on empty sequences")

    diff = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    obs_diff = float(np.mean(diff))
    abs_obs = abs(obs_diff)

    if np.all(diff == 0.0):
        return {
            "test": "paired_sign_flip",
            "n": n,
            "exact": n <= 20,
            "n_perms": (1 << n) if n <= 20 else int(n_perms),
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": 0.0,
            "p_value": 1.0,
            "p_signflip": 1.0,
        }

    tol = 1e-15
    if n <= 20:
        total = 1 << n
        bit_shifts = np.arange(n, dtype=np.uint32)
        chunk = min(total, 65536)
        count_ge = 0
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            masks = np.arange(start, end, dtype=np.uint32)[:, None]
            signs = (((masks >> bit_shifts) & 1).astype(np.float64) * 2.0) - 1.0
            perm_means = (signs @ diff) / float(n)
            count_ge += int(np.sum(np.abs(perm_means) >= abs_obs - tol))
        p_val = float(count_ge / float(total))
        return {
            "test": "paired_sign_flip",
            "n": n,
            "exact": True,
            "n_perms": total,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": obs_diff,
            "p_value": p_val,
            "p_signflip": p_val,
        }

    # Monte-Carlo sign-flip permutation test with Phipson-Smyth +1 finite-sample guard
    rng = np.random.default_rng(seed)
    chunk = max(1, min(20_000, 16_000_000 // max(n, 1)))
    count_ge = 0
    done = 0
    while done < n_perms:
        k = min(chunk, n_perms - done)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(k, n))
        perm_means = (signs @ diff) / float(n)
        count_ge += int(np.sum(np.abs(perm_means) >= abs_obs - tol))
        done += k
    p_val = float((count_ge + 1) / float(n_perms + 1))
    return {
        "test": "paired_sign_flip",
        "n": n,
        "exact": False,
        "n_perms": int(n_perms),
        "seed": int(seed),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": obs_diff,
        "p_value": p_val,
        "p_signflip": p_val,
    }


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni multiplicity adjustment across a family of contrasts.

    For sorted raw p-values p_(1) <= ... <= p_(m):
      p_adj_(k) = max_{j <= k} min(1.0, (m - j + 1) * p_(j))
    """
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for j, (key, raw_p) in enumerate(ordered):
        raw_adj = min(1.0, float(m - j) * float(raw_p))
        running_max = max(running_max, raw_adj)
        adjusted[key] = float(min(1.0, running_max))
    return adjusted


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
    batch_size: int = 2000,
) -> dict[str, Any]:
    """Seeded paired bootstrap for 95% confidence interval of `mean(a - b)`.

    Strictly for confidence-interval estimation (NEVER used as a null-hypothesis p-value).
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError(f"Expected equal 1D sequences, got {arr_a.shape} vs {arr_b.shape}")
    n = int(arr_a.size)
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on empty sequences")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}")

    diff = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    obs_diff = float(np.mean(diff))

    if np.all(diff == 0.0):
        return {
            "test": "paired_bootstrap_ci",
            "n": n,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        }

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    eff_batch = max(1, min(batch_size, max(1, 20_000_000 // max(n, 1))))
    offset = 0
    while offset < n_boot:
        k = min(eff_batch, n_boot - offset)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[offset : offset + k] = diff[idx].mean(axis=1)
        offset += k

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    return {
        "test": "paired_bootstrap_ci",
        "n": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": obs_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired differences `a - b`."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError(f"Expected equal 1D sequences, got {arr_a.shape} vs {arr_b.shape}")
    n = int(arr_a.size)
    if n == 0:
        raise ValueError("Cannot run Wilcoxon test on empty sequences")

    diff = arr_a - arr_b
    n_nonzero = int(np.sum(diff != 0.0))
    if n_nonzero == 0:
        return {
            "test": "wilcoxon_signed_rank",
            "n": n,
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "p_wilcoxon": 1.0,
            "mean_diff": 0.0,
        }

    res = scipy_stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    pv = float(res.pvalue)
    return {
        "test": "wilcoxon_signed_rank",
        "n": n,
        "n_nonzero": n_nonzero,
        "statistic": float(res.statistic),
        "p_value": pv,
        "p_wilcoxon": pv,
        "mean_diff": float(np.mean(diff)),
    }


def paired_ppl_bootstrap(
    doc_nlls_a: Sequence[float],
    doc_nlls_b: Sequence[float],
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
    batch_size: int = 2000,
) -> dict[str, Any]:
    """Document-level paired comparison for ΔNLL (`a - b`) and ΔPPL (`exp(mean(a)) - exp(mean(b))`).

    Unit of inference & resampling is strictly independent non-overlapping documents (`N = n_docs`).
    Lower NLL and lower PPL are better (negative delta means `a` outperforms `b`).
    Uses `paired_sign_flip_test` + `wilcoxon_signed_rank` for p-values and bootstrap strictly for 95% CIs.
    """
    arr_a = np.asarray(doc_nlls_a, dtype=np.float64)
    arr_b = np.asarray(doc_nlls_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size == 0:
        raise ValueError(f"Expected non-empty equal 1D document NLL arrays, got {arr_a.shape} vs {arr_b.shape}")

    n = int(arr_a.size)
    mean_nll_a = float(np.mean(arr_a))
    mean_nll_b = float(np.mean(arr_b))
    ppl_a = float(math.exp(min(mean_nll_a, 50.0)))
    ppl_b = float(math.exp(min(mean_nll_b, 50.0)))
    obs_dnll = mean_nll_a - mean_nll_b
    obs_dppl = ppl_a - ppl_b

    sf = paired_sign_flip_test(arr_a, arr_b, seed=seed)
    wilcox = wilcoxon_signed_rank(arr_a, arr_b)

    diff = arr_a - arr_b
    if np.all(diff == 0.0):
        return {
            "test": "paired_ppl_doc_inference",
            "n_docs": n,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "mean_nll_a": mean_nll_a,
            "mean_nll_b": mean_nll_b,
            "delta_nll": 0.0,
            "delta_nll_ci95": [0.0, 0.0],
            "ppl_a": ppl_a,
            "ppl_b": ppl_b,
            "delta_ppl": 0.0,
            "delta_ppl_ci95": [0.0, 0.0],
            "p_signflip": 1.0,
            "p_wilcoxon": 1.0,
            "p_value": 1.0,
        }

    rng = np.random.default_rng(seed)
    boot_dnll = np.empty(n_boot, dtype=np.float64)
    boot_dppl = np.empty(n_boot, dtype=np.float64)
    eff_batch = max(1, min(batch_size, max(1, 15_000_000 // max(n, 1))))
    offset = 0
    while offset < n_boot:
        k = min(eff_batch, n_boot - offset)
        idx = rng.integers(0, n, size=(k, n))
        ma = arr_a[idx].mean(axis=1)
        mb = arr_b[idx].mean(axis=1)
        boot_dnll[offset : offset + k] = ma - mb
        boot_dppl[offset : offset + k] = np.exp(np.minimum(ma, 50.0)) - np.exp(np.minimum(mb, 50.0))
        offset += k

    return {
        "test": "paired_ppl_doc_inference",
        "n_docs": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_nll_a": mean_nll_a,
        "mean_nll_b": mean_nll_b,
        "delta_nll": obs_dnll,
        "delta_nll_ci95": [
            float(np.quantile(boot_dnll, alpha / 2.0)),
            float(np.quantile(boot_dnll, 1.0 - alpha / 2.0)),
        ],
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "delta_ppl": obs_dppl,
        "delta_ppl_ci95": [
            float(np.quantile(boot_dppl, alpha / 2.0)),
            float(np.quantile(boot_dppl, 1.0 - alpha / 2.0)),
        ],
        "p_signflip": sf["p_signflip"],
        "p_wilcoxon": wilcox["p_wilcoxon"],
        "p_value": sf["p_signflip"],
    }


def _aggregate_clusters(
    values: np.ndarray,
    cluster_ids: Optional[Sequence[Any]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Group 1D `values` into per-cluster sums and counts in deterministic first-seen order."""
    n = int(values.size)
    if cluster_ids is None:
        return values.astype(np.float64, copy=False), np.ones(n, dtype=np.float64)
    if len(cluster_ids) != n:
        raise ValueError(f"Expected {n} cluster_ids, got {len(cluster_ids)}")
    buckets: dict[Any, list[float]] = {}
    for cid, v in zip(cluster_ids, values.tolist()):
        buckets.setdefault(cid, []).append(float(v))
    sums = np.array([sum(vs) for vs in buckets.values()], dtype=np.float64)
    counts = np.array([len(vs) for vs in buckets.values()], dtype=np.float64)
    return sums, counts


def stratified_macro_diff(
    task_pairs: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    n_perms: int = DEFAULT_N_PERMS,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
    tost_margin: float = 0.05,
    batch_size: int = 2000,
) -> dict[str, Any]:
    """Stratified cluster-bootstrap Macro difference estimator + 95% CI + TOST equivalence check.

    Estimator:
      D = (1 / T) * sum_{t=1..T} mean_j (a_{t,j} - b_{t,j})

    Each entry in `task_pairs[task]` may be either:
      - `(a_scores, b_scores)` (each item is its own cluster),
      - `(a_scores, b_scores, cluster_ids)` (document/item-clustered resampling within stratum), or
      - `{"a": ..., "b": ..., "clusters": ...}` mapping.

    Uses stratified cluster resampling (`n_boot` resamples, default 10,000, fixed seed) for
    95% CI & 90% TOST CI, plus cluster-level stratified sign-flip permutation p-value.
    """
    if not task_pairs:
        raise ValueError("task_pairs must be non-empty")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}")
    if tost_margin <= 0.0:
        raise ValueError(f"tost_margin must be > 0, got {tost_margin}")

    task_names = sorted(task_pairs.keys())
    T = len(task_names)
    rng = np.random.default_rng(seed)

    per_task: dict[str, dict[str, Any]] = {}
    boot_macro = np.zeros(n_boot, dtype=np.float64)
    cluster_contributions: list[np.ndarray] = []
    obs_means_a: list[float] = []
    obs_means_b: list[float] = []
    obs_diffs: list[float] = []
    var_terms: list[float] = []

    for task in task_names:
        entry = task_pairs[task]
        if isinstance(entry, Mapping):
            seq_a = entry["a"]
            seq_b = entry["b"]
            cids = entry.get("clusters")
        elif len(entry) == 2:
            seq_a, seq_b = entry
            cids = None
        elif len(entry) == 3:
            seq_a, seq_b, cids = entry
        else:
            raise ValueError(f"Unsupported task_pairs entry format for {task!r}")

        arr_a = np.asarray(seq_a, dtype=np.float64)
        arr_b = np.asarray(seq_b, dtype=np.float64)
        if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size == 0:
            raise ValueError(f"Task {task!r}: expected non-empty equal 1D sequences, got {arr_a.shape} vs {arr_b.shape}")

        diff = arr_a - arr_b
        n_items = int(diff.size)
        mean_a = float(np.mean(arr_a))
        mean_b = float(np.mean(arr_b))
        mean_d = float(np.mean(diff))
        obs_means_a.append(mean_a)
        obs_means_b.append(mean_b)
        obs_diffs.append(mean_d)

        c_sums, c_counts = _aggregate_clusters(diff, cids)
        n_clusters = int(c_sums.size)
        # Cluster-robust variance of ratio estimator sum(c_sums) / sum(c_counts)
        if n_clusters > 1:
            resid = c_sums - mean_d * c_counts
            total_w = float(np.sum(c_counts))
            se_t = float(
                math.sqrt(
                    (n_clusters / float(n_clusters - 1)) * float(np.sum(resid * resid))
                )
                / total_w
            )
        else:
            se_t = 0.0
        var_terms.append(se_t * se_t)

        # Cluster-level contribution to the stratified Macro mean for sign-flip permutation
        cluster_contributions.append((c_sums / float(n_items)) / float(T))

        # Draw stratified cluster bootstrap resamples for this task
        boot_t = np.empty(n_boot, dtype=np.float64)
        if np.all(diff == 0.0):
            boot_t.fill(0.0)
        else:
            eff_batch = max(1, min(batch_size, max(1, 15_000_000 // max(n_clusters, 1))))
            offset = 0
            while offset < n_boot:
                k = min(eff_batch, n_boot - offset)
                idx = rng.integers(0, n_clusters, size=(k, n_clusters))
                num = c_sums[idx].sum(axis=1)
                den = c_counts[idx].sum(axis=1)
                boot_t[offset : offset + k] = num / den
                offset += k
        boot_macro += boot_t / float(T)

        per_task[task] = {
            "n_items": n_items,
            "n_clusters": n_clusters,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "mean_diff": mean_d,
            "se": se_t,
            "ci95_low": float(np.quantile(boot_t, alpha / 2.0)),
            "ci95_high": float(np.quantile(boot_t, 1.0 - alpha / 2.0)),
        }

    obs_D = float(np.mean(obs_diffs))
    macro_a = float(np.mean(obs_means_a))
    macro_b = float(np.mean(obs_means_b))
    se_analytic = float(math.sqrt(sum(var_terms)) / float(T))
    se_boot = float(np.std(boot_macro, ddof=1)) if n_boot > 1 else 0.0
    ci95_low = float(np.quantile(boot_macro, alpha / 2.0))
    ci95_high = float(np.quantile(boot_macro, 1.0 - alpha / 2.0))
    ci90_low = float(np.quantile(boot_macro, alpha))
    ci90_high = float(np.quantile(boot_macro, 1.0 - alpha))

    # TOST equivalence at [-tost_margin, +tost_margin]
    se_tost = se_analytic if se_analytic > 0.0 else se_boot
    if se_tost <= 0.0:
        p_tost_lo = 0.0 if obs_D > -tost_margin else 1.0
        p_tost_hi = 0.0 if obs_D < tost_margin else 1.0
    else:
        p_tost_lo = float(scipy_stats.norm.sf((obs_D + tost_margin) / se_tost))
        p_tost_hi = float(scipy_stats.norm.cdf((obs_D - tost_margin) / se_tost))
    p_tost = float(max(p_tost_lo, p_tost_hi))
    tost_boot_eq = bool((ci90_low > -tost_margin) and (ci90_high < tost_margin))
    tost_eq = bool((p_tost < alpha) and tost_boot_eq)

    # Stratified cluster-level sign-flip permutation p-value
    all_contrib = np.concatenate(cluster_contributions, axis=0)
    n_tot_c = int(all_contrib.size)
    abs_obs = abs(obs_D)
    tol = 1e-15
    if np.all(all_contrib == 0.0):
        p_sf = 1.0
        sf_exact = n_tot_c <= 20
        sf_perms = (1 << n_tot_c) if sf_exact else int(n_perms)
    elif n_tot_c <= 20:
        sf_exact = True
        sf_perms = 1 << n_tot_c
        bit_shifts = np.arange(n_tot_c, dtype=np.uint32)
        chunk = min(sf_perms, 65536)
        count_ge = 0
        for start in range(0, sf_perms, chunk):
            end = min(sf_perms, start + chunk)
            masks = np.arange(start, end, dtype=np.uint32)[:, None]
            signs = (((masks >> bit_shifts) & 1).astype(np.float64) * 2.0) - 1.0
            perm_D = signs @ all_contrib
            count_ge += int(np.sum(np.abs(perm_D) >= abs_obs - tol))
        p_sf = float(count_ge / float(sf_perms))
    else:
        sf_exact = False
        sf_perms = int(n_perms)
        rng_sf = np.random.default_rng(seed + 1)
        chunk = max(1, min(20_000, 16_000_000 // max(n_tot_c, 1)))
        count_ge = 0
        done = 0
        while done < sf_perms:
            k = min(chunk, sf_perms - done)
            signs = rng_sf.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(k, n_tot_c))
            perm_D = signs @ all_contrib
            count_ge += int(np.sum(np.abs(perm_D) >= abs_obs - tol))
            done += k
        p_sf = float((count_ge + 1) / float(sf_perms + 1))

    return {
        "test": "stratified_cluster_macro_diff",
        "tasks": task_names,
        "n_tasks": T,
        "n_boot": int(n_boot),
        "n_perms": int(sf_perms),
        "exact_signflip": bool(sf_exact),
        "seed": int(seed),
        "macro_a": macro_a,
        "macro_b": macro_b,
        "mean_diff": obs_D,
        "se_analytic": se_analytic,
        "se_boot": se_boot,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "ci90_low": ci90_low,
        "ci90_high": ci90_high,
        "tost_margin": float(tost_margin),
        "p_tost_lower": p_tost_lo,
        "p_tost_upper": p_tost_hi,
        "p_tost": p_tost,
        "tost_boot_equivalent": tost_boot_eq,
        "tost_equivalent": tost_eq,
        "p_signflip": p_sf,
        "p_value": p_sf,
        "per_task": per_task,
    }


def paired_did_interaction(
    a_on: Sequence[float],
    a_off: Sequence[float],
    b_on: Sequence[float],
    b_off: Sequence[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    n_perms: int = DEFAULT_N_PERMS,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
    cluster_ids: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Direct paired difference-in-differences interaction estimator:

      I = mean_i [ (a_on[i] - a_off[i]) - (b_on[i] - b_off[i]) ]

    Reports exact point estimate `I`, sample/cluster SE, normal-approx & paired-bootstrap 95% CIs,
    and two-sided paired sign-flip permutation p-value.
    """
    arr_a1 = np.asarray(a_on, dtype=np.float64)
    arr_a0 = np.asarray(a_off, dtype=np.float64)
    arr_b1 = np.asarray(b_on, dtype=np.float64)
    arr_b0 = np.asarray(b_off, dtype=np.float64)
    shapes = {arr_a1.shape, arr_a0.shape, arr_b1.shape, arr_b0.shape}
    if len(shapes) != 1 or arr_a1.ndim != 1 or arr_a1.size == 0:
        raise ValueError(
            f"Expected four equal non-empty 1D sequences, got "
            f"{arr_a1.shape}, {arr_a0.shape}, {arr_b1.shape}, {arr_b0.shape}"
        )

    n = int(arr_a1.size)
    da = arr_a1 - arr_a0
    db = arr_b1 - arr_b0
    did = da - db

    obs_I = float(np.mean(did))
    c_sums, c_counts = _aggregate_clusters(did, cluster_ids)
    n_clusters = int(c_sums.size)

    if cluster_ids is None:
        se = float(np.std(did, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    elif n_clusters > 1:
        resid = c_sums - obs_I * c_counts
        se = float(
            math.sqrt((n_clusters / float(n_clusters - 1)) * float(np.sum(resid * resid)))
            / float(np.sum(c_counts))
        )
    else:
        se = 0.0

    z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    ci_norm_lo = obs_I - z_crit * se
    ci_norm_hi = obs_I + z_crit * se

    if cluster_ids is None:
        boot = paired_bootstrap(da, db, n_boot=n_boot, seed=seed, alpha=alpha)
        ci_boot_lo = float(boot["ci95_low"])
        ci_boot_hi = float(boot["ci95_high"])
        sf = paired_sign_flip_test(da, db, n_perms=n_perms, seed=seed)
        p_sf = float(sf["p_signflip"])
        sf_exact = bool(sf["exact"])
        sf_perms = int(sf["n_perms"])
    else:
        macro_res = stratified_macro_diff(
            {"did": (da, db, cluster_ids)},
            n_boot=n_boot,
            n_perms=n_perms,
            seed=seed,
            alpha=alpha,
        )
        ci_boot_lo = float(macro_res["ci95_low"])
        ci_boot_hi = float(macro_res["ci95_high"])
        p_sf = float(macro_res["p_signflip"])
        sf_exact = bool(macro_res["exact_signflip"])
        sf_perms = int(macro_res["n_perms"])

    return {
        "test": "paired_did_interaction",
        "n": n,
        "n_clusters": n_clusters,
        "n_boot": int(n_boot),
        "n_perms": int(sf_perms),
        "exact_signflip": bool(sf_exact),
        "seed": int(seed),
        "mean_a_on": float(np.mean(arr_a1)),
        "mean_a_off": float(np.mean(arr_a0)),
        "mean_b_on": float(np.mean(arr_b1)),
        "mean_b_off": float(np.mean(arr_b0)),
        "diff_a": float(np.mean(da)),
        "diff_b": float(np.mean(db)),
        "interaction": obs_I,
        "se": se,
        "ci95_low": ci_boot_lo,
        "ci95_high": ci_boot_hi,
        "ci95_normal_low": ci_norm_lo,
        "ci95_normal_high": ci_norm_hi,
        "p_signflip": p_sf,
        "p_value": p_sf,
    }


def _is_lower_better(task: str) -> bool:
    return task == "long_ppl"


def _is_binary_task(task: str) -> bool:
    return task in {
        "s_niah",
        "mk_niah_overflow",
        "vt",
        "ruler_niah_single",
        "ruler_niah_multikey",
        "ruler_qa",
    }


def detect_regressions(
    records: Sequence[Mapping[str, Any]],
    target_methods: Sequence[str] = DEFAULT_TARGET_METHODS,
    baseline_methods: Sequence[str] = DEFAULT_BASELINE_METHODS,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Automated "Regressions / What Got Worse" diff detector.

    Flags:
    1. Aggregate `(task, target_length)` regressions where a target method
       (`sparse_only`, `hybrid_*`, `fold_only`) loses to any baseline OR where
       a `hybrid_*` arm loses to `sparse_only`.
    2. Item-level regressions where a target method scores strictly worse than a
       baseline (or `hybrid_*` worse than `sparse_only`) on the exact same `item_id`.
    """
    grouped: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    for rec in records:
        task = str(rec["task"])
        length = int(rec["target_length"])
        method = str(rec["method"])
        item_id = str(rec["item_id"])
        metric_val = float(rec["mean_nll"] if task == "long_ppl" else rec["score"])
        grouped.setdefault((task, length), {}).setdefault(method, {})[item_id] = metric_val

    aggregate_regressions: list[dict[str, Any]] = []
    item_regressions: list[dict[str, Any]] = []

    for (task, length), by_method in sorted(grouped.items()):
        lower_better = _is_lower_better(task)
        present_targets = [m for m in target_methods if m in by_method]
        present_baselines = [m for m in baseline_methods if m in by_method]

        for tgt in present_targets:
            compare_against = list(present_baselines)
            if tgt.startswith("hybrid_") and "sparse_only" in by_method and "sparse_only" not in compare_against:
                compare_against.append("sparse_only")

            for ref in compare_against:
                if tgt == ref:
                    continue
                common_ids = sorted(set(by_method[tgt].keys()) & set(by_method[ref].keys()))
                if not common_ids:
                    continue
                vals_t = [by_method[tgt][i] for i in common_ids]
                vals_r = [by_method[ref][i] for i in common_ids]
                mean_t = float(np.mean(vals_t))
                mean_r = float(np.mean(vals_r))

                worse_agg = (mean_t > mean_r + tol) if lower_better else (mean_t < mean_r - tol)
                if worse_agg:
                    aggregate_regressions.append(
                        {
                            "task": task,
                            "target_length": length,
                            "target_method": tgt,
                            "reference_method": ref,
                            "metric": "mean_nll" if lower_better else "score",
                            "lower_is_better": lower_better,
                            "target_mean": mean_t,
                            "reference_mean": mean_r,
                            "delta": mean_t - mean_r,
                            "n_items": len(common_ids),
                        }
                    )

                for iid, vt, vr in zip(common_ids, vals_t, vals_r):
                    worse_item = (vt > vr + tol) if lower_better else (vt < vr - tol)
                    if worse_item:
                        item_regressions.append(
                            {
                                "task": task,
                                "target_length": length,
                                "item_id": iid,
                                "target_method": tgt,
                                "reference_method": ref,
                                "metric": "mean_nll" if lower_better else "score",
                                "target_value": vt,
                                "reference_value": vr,
                                "delta": vt - vr,
                            }
                        )

    return {
        "n_aggregate_regressions": len(aggregate_regressions),
        "n_item_regressions": len(item_regressions),
        "aggregate_regressions": aggregate_regressions,
        "item_regressions": item_regressions,
    }


def _extract_live_retained_bytes(rec: Mapping[str, Any]) -> float:
    val = rec.get("live_retained_bytes")
    if val is not None and float(val) > 0:
        return float(val)
    return float(rec.get("retained_budget_bytes", 0))


def _extract_active_read_bytes(rec: Mapping[str, Any]) -> float:
    val = rec.get("active_read_bytes")
    if val is not None and float(val) > 0:
        return float(val)
    return float(rec.get("retained_budget_bytes", 0))


def summarize_experiment(
    records: Sequence[Mapping[str, Any]],
    setup: Mapping[str, Any],
    reference_method: str = "sparse_only",
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Compute per-(task, length, method) summaries, valid paired tests, Holm-Bonferroni, and regressions."""
    grouped: dict[tuple[str, int], dict[str, list[Mapping[str, Any]]]] = {}
    for rec in records:
        key = (str(rec["task"]), int(rec["target_length"]))
        grouped.setdefault(key, {}).setdefault(str(rec["method"]), []).append(rec)

    cells: list[dict[str, Any]] = []
    for (task, length), by_method in sorted(grouped.items()):
        lower_better = _is_lower_better(task)
        binary = _is_binary_task(task)
        method_order = sorted(
            by_method.keys(),
            key=lambda m: (
                0 if m == "full_kv" else (1 if m in DEFAULT_BASELINE_METHODS else (2 if m == "sparse_only" else 3)),
                m,
            ),
        )

        ref_map = {str(r["item_id"]): r for r in by_method.get(reference_method, [])}
        full_kv_map = {str(r["item_id"]): r for r in by_method.get("full_kv", [])}
        full_kv_bytes = None
        if full_kv_map:
            full_kv_bytes = float(
                np.mean([_extract_live_retained_bytes(r) for r in full_kv_map.values()])
            )

        method_summaries: dict[str, Any] = {}
        raw_p_for_holm: dict[str, float] = {}

        for m in method_order:
            recs = sorted(by_method[m], key=lambda r: str(r["item_id"]))
            n_items = len(recs)
            live_retained_bytes = float(np.mean([_extract_live_retained_bytes(r) for r in recs]))
            active_read_bytes = float(np.mean([_extract_active_read_bytes(r) for r in recs]))
            peak_prefill_bytes_vals = [
                float(r["peak_prefill_kv_bytes"])
                for r in recs
                if r.get("peak_prefill_kv_bytes") is not None and float(r["peak_prefill_kv_bytes"]) > 0
            ]
            peak_prefill_kv_bytes = float(np.mean(peak_prefill_bytes_vals)) if peak_prefill_bytes_vals else None

            pct_full_kv = (
                (100.0 * live_retained_bytes / full_kv_bytes)
                if (full_kv_bytes is not None and full_kv_bytes > 0)
                else (100.0 if m == "full_kv" else float(setup.get("budget_pct", 0.0)))
            )
            active_pct_full_kv = (
                (100.0 * active_read_bytes / full_kv_bytes)
                if (full_kv_bytes is not None and full_kv_bytes > 0)
                else (100.0 if m == "full_kv" else float(setup.get("budget_pct", 0.0)))
            )
            peak_vram_gib = float(
                np.max([float(r.get("peak_vram_bytes", 0)) for r in recs]) / float(1024**3)
            )
            mean_ttft = float(np.mean([float(r.get("ttft_sec", 0.0)) for r in recs]))
            mean_wall = float(np.mean([float(r.get("wall_sec", 0.0)) for r in recs]))

            if task == "long_ppl":
                doc_nlls = [float(r["mean_nll"]) for r in recs]
                mean_nll = float(np.mean(doc_nlls))
                ppl = float(math.exp(min(mean_nll, 50.0)))
                total_eval_tokens = int(sum(int(r.get("num_eval_tokens", 0)) for r in recs))
                primary_val = ppl
                secondary: dict[str, Any] = {
                    "mean_nll": mean_nll,
                    "total_eval_tokens": total_eval_tokens,
                }
            else:
                scores = [float(r["score"]) for r in recs]
                primary_val = float(np.mean(scores))
                secondary = {}
                for diag_key in (
                    "exact_match",
                    "exact_all",
                    "prefix_only_hallucination",
                    "stale_error_rate",
                    "top1_exact",
                    "top3_jaccard",
                    "exact_containment",
                ):
                    vals = [float(r[diag_key]) for r in recs if diag_key in r and r[diag_key] is not None]
                    if vals:
                        secondary[diag_key] = float(np.mean(vals))

            if peak_prefill_kv_bytes is not None:
                secondary["peak_prefill_kv_mib"] = peak_prefill_kv_bytes / float(1024**2)

            # Paired statistical inference against reference_method (strictly at independent item/doc level)
            vs_ref: dict[str, Any] | None = None
            if m != reference_method and ref_map:
                common = [r for r in recs if str(r["item_id"]) in ref_map]
                if common:
                    if task == "long_ppl":
                        a_doc = [float(r["mean_nll"]) for r in common]
                        b_doc = [float(ref_map[str(r["item_id"])]["mean_nll"]) for r in common]
                        vs_ref = paired_ppl_bootstrap(a_doc, b_doc, n_boot=n_boot, seed=seed)
                        raw_p_for_holm[m] = vs_ref["p_signflip"]
                    else:
                        a_vals = [float(r["score"]) for r in common]
                        b_vals = [float(ref_map[str(r["item_id"])]["score"]) for r in common]
                        boot = paired_bootstrap(a_vals, b_vals, n_boot=n_boot, seed=seed)
                        if binary:
                            vs_ref = mcnemar_exact(a_vals, b_vals)
                            vs_ref["ci95_low"] = boot["ci95_low"]
                            vs_ref["ci95_high"] = boot["ci95_high"]
                            raw_p_for_holm[m] = vs_ref["p_mcnemar"]
                        else:
                            sf = paired_sign_flip_test(a_vals, b_vals, seed=seed)
                            wx = wilcoxon_signed_rank(a_vals, b_vals)
                            vs_ref = {
                                "test": "paired_sign_flip_and_wilcoxon",
                                "n": sf["n"],
                                "exact_signflip": sf["exact"],
                                "mean_a": sf["mean_a"],
                                "mean_b": sf["mean_b"],
                                "mean_diff": sf["mean_diff"],
                                "ci95_low": boot["ci95_low"],
                                "ci95_high": boot["ci95_high"],
                                "p_signflip": sf["p_signflip"],
                                "p_wilcoxon": wx["p_wilcoxon"],
                                "p_value": sf["p_signflip"],
                            }
                            raw_p_for_holm[m] = sf["p_signflip"]

            method_summaries[m] = {
                "method": m,
                "n_items": n_items,
                "primary_metric": "ppl" if task == "long_ppl" else "score",
                "primary_value": primary_val,
                "lower_is_better": lower_better,
                "secondary_metrics": secondary,
                "retained_bytes": live_retained_bytes,
                "live_retained_bytes": live_retained_bytes,
                "active_read_bytes": active_read_bytes,
                "peak_prefill_kv_bytes": peak_prefill_kv_bytes,
                "pct_full_kv": pct_full_kv,
                "active_pct_full_kv": active_pct_full_kv,
                "peak_vram_gib": peak_vram_gib,
                "mean_ttft_sec": mean_ttft,
                "mean_wall_sec": mean_wall,
                f"vs_{reference_method}": vs_ref,
            }

        # Apply exact Holm-Bonferroni adjustment across all non-reference methods in this (task, L) cell
        if raw_p_for_holm:
            holm_adj = holm_bonferroni(raw_p_for_holm)
            for m, p_h in holm_adj.items():
                vs = method_summaries[m].get(f"vs_{reference_method}")
                if vs is not None:
                    vs["p_holm"] = p_h

        cells.append(
            {
                "task": task,
                "target_length": length,
                "methods": method_summaries,
            }
        )

    regressions = detect_regressions(records)
    return {
        "setup": dict(setup),
        "reference_method": reference_method,
        "cells": cells,
        "regressions": regressions,
    }


def format_results_json(summary: Mapping[str, Any], indent: int = 2) -> str:
    """Serialize structured summary dictionary to deterministic JSON."""
    return json.dumps(summary, indent=indent, sort_keys=False)


def _fmt_p(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "—"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def format_results_markdown(summary: Mapping[str, Any]) -> str:
    """Render publication-grade Markdown tables + automated 'Regressions / What Got Worse' section."""
    setup = summary.get("setup", {})
    ref = str(summary.get("reference_method", "sparse_only"))
    lines: list[str] = []

    lines.append("# Context Folding Benchmark Summary")
    lines.append("")
    lines.append("## Experimental Setup")
    lines.append(f"- **Model:** `{setup.get('model', 'unknown')}`")
    lines.append(f"- **Split:** `{setup.get('split', 'unknown')}` (SHA-256: `{setup.get('split_digest', 'n/a')}`)")
    lines.append(f"- **Protocol:** `{setup.get('protocol', 'unknown')}` (`chat_template={setup.get('chat_template', 'auto')}`)")
    lines.append(
        f"- **Geometry:** `W_local={setup.get('window', 'n/a')}`, "
        f"`page_size={setup.get('page_size', 'n/a')}`, "
        f"`span_len={setup.get('span_len', 'n/a')}`, "
        f"`spans_per_page={setup.get('spans_per_page', 'n/a')}`, "
        f"`sparse_cap={setup.get('sparse_cap', 'n/a')}`, "
        f"`strict_byte_match={setup.get('strict_byte_match', True)}`"
    )
    lines.append(
        f"- **Statistical Inference vs `{ref}`:** McNemar exact (binary) / Paired sign-flip + Wilcoxon (continuous & doc-level PPL), "
        f"Holm-Bonferroni adjusted `p_holm`, paired bootstrap (`n_boot=10,000`) strictly for 95% CIs."
    )
    lines.append("")

    for cell in summary.get("cells", []):
        task = cell["task"]
        length = cell["target_length"]
        methods = cell["methods"]
        lines.append(f"## Task `{task}` @ `L = {length}`")
        lines.append("")
        if task == "long_ppl":
            lines.append(
                f"| Method | N Docs | Eval Toks | PPL (↓) | Mean NLL (↓) | ΔPPL vs `{ref}` (95% doc-CI) | `p_signflip` / `p_wilcoxon` / `p_holm` | Live Retained MiB (% Full) | Active Read MiB | Peak VRAM (GiB) | Wall (s) |"
            )
            lines.append("|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|")
            for m, info in methods.items():
                vs = info.get(f"vs_{ref}")
                if vs:
                    ci = vs["delta_ppl_ci95"]
                    delta_str = f"{vs['delta_ppl']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
                    p_str = f"{_fmt_p(vs['p_signflip'])} / {_fmt_p(vs.get('p_wilcoxon'))} / {_fmt_p(vs.get('p_holm'))}"
                else:
                    delta_str = "—"
                    p_str = "—"
                live_mib = info["live_retained_bytes"] / float(1024**2)
                active_mib = info["active_read_bytes"] / float(1024**2)
                sec = info["secondary_metrics"]
                mean_nll = sec.get("mean_nll", float("nan"))
                eval_toks = sec.get("total_eval_tokens", 0)
                lines.append(
                    f"| `{m}` | {info['n_items']} | {eval_toks} | {info['primary_value']:.3f} | {mean_nll:.4f} | "
                    f"{delta_str} | {p_str} | {live_mib:.2f} ({info['pct_full_kv']:.1f}%) | {active_mib:.2f} | "
                    f"{info['peak_vram_gib']:.2f} | {info['mean_wall_sec']:.2f} |"
                )
        else:
            binary = _is_binary_task(task)
            p_hdr = "`p_mcnemar` / `p_holm`" if binary else "`p_signflip` / `p_wilcoxon` / `p_holm`"
            lines.append(
                f"| Method | N | Score (↑) | Δ vs `{ref}` (95% CI) | {p_hdr} | Diagnostics | Live Retained MiB (% Full) | Active Read MiB | Peak VRAM (GiB) | TTFT / Wall (s) |"
            )
            lines.append("|---|---:|---:|---|---|---|---:|---:|---:|---:|")
            for m, info in methods.items():
                vs = info.get(f"vs_{ref}")
                if vs:
                    dval = vs.get("mean_diff", vs.get("diff", 0.0))
                    lo = vs.get("ci95_low")
                    hi = vs.get("ci95_high")
                    delta_str = f"{dval:+.3f} [{lo:+.3f}, {hi:+.3f}]" if (lo is not None and hi is not None) else f"{dval:+.3f}"
                    if binary:
                        p_str = f"{_fmt_p(vs.get('p_mcnemar', vs.get('p_value')))} / {_fmt_p(vs.get('p_holm'))}"
                    else:
                        p_str = f"{_fmt_p(vs.get('p_signflip'))} / {_fmt_p(vs.get('p_wilcoxon'))} / {_fmt_p(vs.get('p_holm'))}"
                else:
                    delta_str = "—"
                    p_str = "—"
                sec = info.get("secondary_metrics", {})
                diag_str = ", ".join(f"{k}={v:.2f}" for k, v in sec.items()) if sec else "—"
                live_mib = info["live_retained_bytes"] / float(1024**2)
                active_mib = info["active_read_bytes"] / float(1024**2)
                lines.append(
                    f"| `{m}` | {info['n_items']} | {info['primary_value']:.3f} | {delta_str} | "
                    f"{p_str} | {diag_str} | {live_mib:.2f} ({info['pct_full_kv']:.1f}%) | {active_mib:.2f} | "
                    f"{info['peak_vram_gib']:.2f} | {info['mean_ttft_sec']:.2f} / {info['mean_wall_sec']:.2f} |"
                )
        lines.append("")

    regs = summary.get("regressions", {})
    agg_regs = regs.get("aggregate_regressions", [])
    item_regs = regs.get("item_regressions", [])
    lines.append("## Regressions / What Got Worse")
    lines.append("")
    if not agg_regs and not item_regs:
        lines.append("- None detected: no target arm (`sparse_only`, `hybrid_*`, `fold_only`) underperformed any baseline or `sparse_only`.")
    else:
        lines.append(
            f"- Detected **{len(agg_regs)} aggregate regression(s)** and **{len(item_regs)} item-level regression(s)**."
        )
        if agg_regs:
            lines.append("")
            lines.append("| Task | Length | Target Arm | Beat By | Metric | Target | Reference | Delta |")
            lines.append("|---|---:|---|---|---|---:|---:|---:|")
            for r in agg_regs:
                lines.append(
                    f"| `{r['task']}` | {r['target_length']} | `{r['target_method']}` | `{r['reference_method']}` | "
                    f"`{r['metric']}` | {r['target_mean']:.4f} | {r['reference_mean']:.4f} | {r['delta']:+.4f} |"
                )
        if item_regs:
            lines.append("")
            lines.append(f"Sample item-level regressions (showing up to 15 of {len(item_regs)}):")
            for r in item_regs[:15]:
                lines.append(
                    f"- `{r['task']}@{r['target_length']}` `{r['item_id']}`: `{r['target_method']}` "
                    f"({r['target_value']:.4f}) worse than `{r['reference_method']}` ({r['reference_value']:.4f}, "
                    f"delta={r['delta']:+.4f})"
                )
    lines.append("")
    return "\n".join(lines)
