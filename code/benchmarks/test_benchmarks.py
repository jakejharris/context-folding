"""Comprehensive CPU-only verification suite for `benchmarks/`.

Covers:
  - Token-length exactness (±64 tokens) across all 8 tasks and {4K, 8K, 16K, 32K}
    on BOTH `Qwen/Qwen2.5-1.5B-Instruct` and `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
  - Task-specific structural invariants (page-boundary straddling, dense 256-tok page
    clustering, overflow M=48..96 records, 4-hop VT + distractors, TSU stale error rate,
    FWE Zipfian tiers, verbatim unseen QA passages, non-overlapping tail PPL windows).
  - Strictly disjoint `val` (seed=20261209) vs `test` (seed=20261210) splits + SHA-256
    digest determinism + Rule-12 tamper tests proving overlap detection fails when poisoned.
  - `stats.py` McNemar, paired bootstrap (n_boot=10,000), Wilcoxon, ΔPPL, Markdown/JSON
    formatters, and automated "Regressions / What Got Worse" Rule-12 checks.
  - `gpu_lock.py` mutual exclusion and Rule-12 VRAM limit enforcement (CPU-only mock).
  - `runner.py` `--dry-run-tasks` CLI smoke test.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from transformers import AutoTokenizer

from benchmarks.gpu_lock import DEFAULT_MAX_VRAM_GIB, DEFAULT_VRAM_LIMIT_BYTES, GpuLock
from benchmarks.runner import main as runner_main
from benchmarks.runner import resolve_geometry_for_length, resolve_live_memory_accounting
from benchmarks.stats import (
    detect_regressions,
    format_results_json,
    format_results_markdown,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap,
    paired_ppl_bootstrap,
    paired_sign_flip_test,
    summarize_experiment,
    wilcoxon_signed_rank,
)
from benchmarks.tasks import (
    ALL_TASKS,
    BLIND_QA_BANK,
    LENGTH_TOLERANCE_TOKENS,
    PPL_EVAL_TAIL_TOKENS,
    SUPPORTED_LENGTHS,
    TEST_QA_BANK,
    VAL_QA_BANK,
    compute_split_digest,
    generate_task_items,
    score_prediction,
    verify_split_disjointness,
)

MODEL_IDS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
)


@pytest.fixture(scope="module")
def tokenizers():
    return {
        mid: AutoTokenizer.from_pretrained(mid, local_files_only=True)
        for mid in MODEL_IDS
    }


_REQUIRES_LEGACY_VAL_BANK = pytest.mark.skipif(
    len(VAL_QA_BANK) == 0,
    reason="Legacy private val/test/blind QA and corpus banks stripped from public clean-room bundle (see README.md)",
)


# ---------------------------------------------------------------------------
# 1. Token-length exactness & dual-protocol integrity across ALL 8 tasks x 4 lengths x 2 tokenizers
# ---------------------------------------------------------------------------
@_REQUIRES_LEGACY_VAL_BANK
@pytest.mark.parametrize("model_id", MODEL_IDS)
@pytest.mark.parametrize("length", SUPPORTED_LENGTHS)
def test_all_8_tasks_hit_target_lengths_both_tokenizers(tokenizers, model_id, length):
    tok = tokenizers[model_id]
    for task in ALL_TASKS:
        items = generate_task_items(
            task=task,
            split="val",
            target_length=length,
            tokenizer=tok,
            n_items=2,
        )
        assert len(items) == 2, f"{task}@{length} on {model_id} produced {len(items)} items"
        for it in items:
            assert it.actual_length == len(it.full_ids)
            assert abs(it.actual_length - length) <= LENGTH_TOLERANCE_TOKENS, (
                f"{it.item_id} on {model_id}: actual={it.actual_length}, target={length}"
            )
            # Dual-protocol invariant: doc_ids + query_ids == full_ids
            assert it.doc_ids + it.query_ids == it.full_ids
            if task != "long_ppl":
                assert len(it.query_ids) > 5
                assert len(it.doc_ids) > 100
            else:
                assert it.query_ids == []
                assert it.metadata["eval_start"] == it.actual_length - PPL_EVAL_TAIL_TOKENS


# ---------------------------------------------------------------------------
# 2. Task-specific structural invariants & scorers (including ERNIE failure-mode diagnostics!)
# ---------------------------------------------------------------------------
def test_s_niah_depths_page_boundary_straddling_and_prefix_hallucination(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    items = generate_task_items("s_niah", "val", 8192, tok, n_items=10)
    depths_seen = {it.metadata["target_depth"] for it in items}
    assert depths_seen == {0.10, 0.25, 0.50, 0.75, 0.90}

    straddled = [it for it in items if it.metadata["straddle_boundary_requested"]]
    assert len(straddled) == 5
    for it in straddled:
        assert it.metadata["passkey_mod_128"] in {122, 123, 124, 125, 126, 127}, it.metadata
        assert it.metadata["passkey_mod_256"] in {250, 251, 252, 253, 254, 255}, it.metadata
        assert it.metadata["straddles_128"] is True
        assert it.metadata["straddles_256"] is True

    # Scorer tests: exact match vs ERNIE onset-only prefix hallucination vs total miss
    sample = items[0]
    exact_sc = score_prediction(sample, f"The passkey is {sample.answer['passkey']}.")
    assert exact_sc["exact_match"] == 1.0
    assert exact_sc["prefix_only_hallucination"] == 0.0

    halluc_sc = score_prediction(sample, f"{sample.answer['prefix']}-7741")
    assert halluc_sc["exact_match"] == 0.0
    assert halluc_sc["prefix_only_hallucination"] == 1.0

    miss_sc = score_prediction(sample, "I could not find the passkey.")
    assert miss_sc["exact_match"] == 0.0
    assert miss_sc["prefix_only_hallucination"] == 0.0


def test_mk_niah_dense_clustering_and_partial_recall_scoring(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    items = generate_task_items("mk_niah_dense", "val", 8192, tok, n_items=6)
    clustered = [it for it in items if it.metadata["clustered"]]
    spread = [it for it in items if not it.metadata["clustered"]]
    assert len(clustered) == 3 and len(spread) == 3
    for it in clustered:
        assert 4 <= it.metadata["n_needles"] <= 6
        assert 3 <= it.metadata["n_clustered_needles"] <= 4
        # 3-4 needles packed onto a single dense 256-token page (~50% density)
        assert 70 <= it.metadata["cluster_span_tokens"] <= 240

    sample = clustered[0]
    mapping = sample.answer["mapping"]
    full_lines = "\n".join(f"{f}: {c}" for f, c in mapping.items())
    full_sc = score_prediction(sample, full_lines)
    assert full_sc["needle_recall"] == 1.0 and full_sc["exact_all"] == 1.0

    half_items = list(mapping.items())[:2]
    half_lines = "\n".join(f"{f}: {c}" for f, c in half_items)
    half_sc = score_prediction(sample, half_lines)
    assert np.isclose(half_sc["needle_recall"], 2.0 / len(mapping))
    assert half_sc["exact_all"] == 0.0


def test_mk_niah_overflow_record_counts_and_submodes(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    items_8k = generate_task_items("mk_niah_overflow", "val", 8192, tok, n_items=4)
    items_32k = generate_task_items("mk_niah_overflow", "val", 32768, tok, n_items=2)
    assert all(it.metadata["m_records"] == 48 for it in items_8k)
    assert all(it.metadata["m_records"] == 96 for it in items_32k)
    submodes = {it.metadata["submode"] for it in items_8k}
    assert submodes == {"categorical_majority", "evicted_fact"}
    for it in items_8k:
        assert score_prediction(it, it.answer["expected"])["exact_match"] == 1.0
        assert score_prediction(it, "WRONG_ANSWER")["exact_match"] == 0.0


def test_vt_four_hop_chains_and_distractor_confusion(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    items = generate_task_items("vt", "val", 8192, tok, n_items=4)
    sample = items[0]
    assert sample.metadata["n_hops"] == 4
    assert sample.metadata["n_distractor_chains"] == 2
    assert len(sample.answer["chain"]) == 5

    ok = score_prediction(sample, sample.answer["value"])
    assert ok["exact_match"] == 1.0 and ok["distractor_confusion"] == 0.0

    dist = score_prediction(sample, sample.answer["distractor_values"][0])
    assert dist["exact_match"] == 0.0 and dist["distractor_confusion"] == 1.0


def test_tsu_chronological_overwrites_and_stale_error_rate(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    items = generate_task_items("tsu", "val", 8192, tok, n_items=4)
    sample = items[0]
    q0, q1 = sample.answer["queried"]
    act0, act1 = sample.answer["active"][q0], sample.answer["active"][q1]
    rev0, rev1 = sample.answer["revoked"][q0][0], sample.answer["revoked"][q1][0]

    # Exact current values -> 1.0 accuracy, 0.0 stale error
    ok = score_prediction(sample, f"{q0}: {act0}\n{q1}: {act1}")
    assert ok["exact_match"] == 1.0 and ok["register_acc"] == 1.0 and ok["stale_error_rate"] == 0.0

    # One active + one stale revoked value -> 0.5 acc, 0.5 stale_error_rate
    half_stale = score_prediction(sample, f"{q0}: {act0}\n{q1}: {rev1}")
    assert half_stale["exact_match"] == 0.0
    assert half_stale["register_acc"] == 0.5
    assert half_stale["stale_error_rate"] == 0.5

    # Both stale -> 0.0 acc, 1.0 stale_error_rate
    all_stale = score_prediction(sample, f"{q0}: {rev0}\n{q1}: {rev1}")
    assert all_stale["stale_error_rate"] == 1.0


def test_fwe_agg_zipfian_gap_and_ranking_metrics(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    items = generate_task_items("fwe_agg", "val", 8192, tok, n_items=4)
    sample = items[0]
    assert sample.metadata["vocab_size"] == 24
    c1, c2, c3 = sample.metadata["top3_counts"]
    assert c1 > c2 > c3 > sample.metadata["rank4_count"]
    assert c3 >= 35 and sample.metadata["rank4_count"] <= 15

    top3 = sample.answer["top3"]
    perfect = score_prediction(sample, ", ".join(top3))
    assert perfect["top1_exact"] == 1.0
    assert perfect["top3_f1"] == 1.0
    assert perfect["top3_jaccard"] == 1.0
    assert perfect["rank_corr"] == 1.0

    swapped = score_prediction(sample, f"{top3[1]}, {top3[0]}, {top3[2]}")
    assert swapped["top1_exact"] == 0.0
    assert swapped["top3_f1"] == 1.0
    assert np.isclose(swapped["rank_corr"], 1.0 / 3.0)


@_REQUIRES_LEGACY_VAL_BANK
def test_long_qa_and_long_ppl_use_real_unseen_docs(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    qa_val = generate_task_items("long_qa", "val", 8192, tok, n_items=8)
    qa_test = generate_task_items("long_qa", "test", 8192, tok, n_items=8)
    assert len(qa_val) == 8 and len(qa_test) == 8
    val_docs = {it.metadata["source_doc"] for it in qa_val}
    test_docs = {it.metadata["source_doc"] for it in qa_test}
    assert val_docs.isdisjoint(test_docs), f"Shared QA source docs: {val_docs & test_docs}"

    sc = score_prediction(qa_test[0], qa_test[0].answer["text"])
    assert sc["token_f1"] == 1.0 and sc["exact_containment"] == 1.0

    # long_ppl: unseen post-cutoff 2612.12029.txt must appear in test; jepa_prh.txt in val
    ppl_val = generate_task_items("long_ppl", "val", 8192, tok, n_items=8)
    ppl_test = generate_task_items("long_ppl", "test", 8192, tok, n_items=8)
    assert len(ppl_val) == 8 and len(ppl_test) == 8
    assert any("jepa_prh.txt" in it.metadata["source_docs"] for it in ppl_val)
    assert any("2612.12029.txt" in it.metadata["source_docs"] for it in ppl_test)
    # Non-overlapping windows within split
    offsets_test = [it.metadata["stream_offset"] for it in ppl_test]
    assert offsets_test == [i * 8192 for i in range(8)]


# ---------------------------------------------------------------------------
# 3. Strict val vs test disjointness, SHA-256 repeatability, and Rule-12 tamper checks
# ---------------------------------------------------------------------------
@_REQUIRES_LEGACY_VAL_BANK
def test_split_disjointness_digest_and_rule12_tamper_detection(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    val_items = []
    test_items = []
    for task in ALL_TASKS:
        val_items.extend(generate_task_items(task, "val", 4096, tok, n_items=4))
        test_items.extend(generate_task_items(task, "test", 4096, tok, n_items=4))

    # Clean check passes with zero overlaps
    report = verify_split_disjointness(val_items, test_items, raise_on_overlap=True)
    assert report["is_disjoint"] is True
    assert report["fingerprint_overlaps"] == []
    assert report["doc_overlaps"] == []
    assert report["val_digest"] != report["test_digest"]

    # Deterministic SHA-256 repeatability
    val_items_repeat = []
    for task in ALL_TASKS:
        val_items_repeat.extend(generate_task_items(task, "val", 4096, tok, n_items=4))
    assert compute_split_digest(val_items) == compute_split_digest(val_items_repeat)

    # Rule-12 Tamper Test A: poison test with a single val s_niah passkey fingerprint
    poisoned_a = copy.deepcopy(test_items)
    val_sniah = next(it for it in val_items if it.task == "s_niah")
    poisoned_a[0].fingerprints.append(val_sniah.fingerprints[0])
    with pytest.raises(ValueError, match="Split leakage detected"):
        verify_split_disjointness(val_items, poisoned_a, raise_on_overlap=True)

    # Rule-12 Tamper Test B: poison test with a single val long_qa question fingerprint
    poisoned_b = copy.deepcopy(test_items)
    val_qa = next(it for it in val_items if it.task == "long_qa")
    poisoned_b[-1].fingerprints.append(val_qa.fingerprints[0])
    with pytest.raises(ValueError, match="Split leakage detected"):
        verify_split_disjointness(val_items, poisoned_b, raise_on_overlap=True)

    # Rule-12 Tamper Test C: poison test with a single val long_ppl text window
    poisoned_c = copy.deepcopy(test_items)
    val_ppl = next(it for it in val_items if it.task == "long_ppl")
    poisoned_c[-1].doc_text = val_ppl.doc_text
    with pytest.raises(ValueError, match="Split leakage detected"):
        verify_split_disjointness(val_items, poisoned_c, raise_on_overlap=True)


# ---------------------------------------------------------------------------
# 4. stats.py tests + Rule-12 sanity & regression-detector tamper checks
# ---------------------------------------------------------------------------
def test_stats_mcnemar_bootstrap_wilcoxon_and_rule12():
    # Known exact McNemar case: 12 a_only, 0 b_only -> exact two-sided p = 2 * 0.5^12 = 1/2048
    a = [1] * 20
    b = [1] * 8 + [0] * 12
    mc = mcnemar_exact(a, b)
    assert mc["a_only"] == 12 and mc["b_only"] == 0
    assert np.isclose(mc["p_value"], 2.0 * (0.5**12), rtol=1e-9)
    assert np.isclose(mc["diff"], 0.60)

    # Rule-12 sanity check: breaking a to equal b MUST flip p_value to 1.0 and diff to 0.0
    mc_tie = mcnemar_exact(b, b)
    assert mc_tie["p_value"] == 1.0 and mc_tie["diff"] == 0.0

    # Paired bootstrap (n_boot=10,000, seeded) is strictly for 95% CIs (NO p_boot!)
    rng = np.random.default_rng(42)
    x_base = rng.normal(0.50, 0.05, size=30)
    x_better = x_base + 0.12
    boot1 = paired_bootstrap(x_better, x_base, n_boot=10_000, seed=20261209)
    boot2 = paired_bootstrap(x_better, x_base, n_boot=10_000, seed=20261209)
    assert boot1 == boot2  # Exact determinism
    assert "p_boot" not in boot1
    assert boot1["ci95_low"] > 0.0

    # Paired sign-flip permutation test: exact n=2 lower bound MUST be 0.5000!
    sf_n2 = paired_sign_flip_test([0.5, 0.8], [0.3, 0.5])
    assert sf_n2["exact"] is True
    assert sf_n2["n_perms"] == 4
    assert np.isclose(sf_n2["p_signflip"], 0.5, rtol=1e-12)

    # Paired sign-flip on n=30 (Monte-Carlo) + Wilcoxon
    sf_30 = paired_sign_flip_test(x_better, x_base, n_perms=10_000, seed=20261209)
    assert sf_30["exact"] is False and sf_30["p_signflip"] < 0.001
    w = wilcoxon_signed_rank(x_better, x_base)
    assert w["p_value"] < 0.001

    # Rule-12 sanity check: null shift -> p_signflip == 1.0, CI == [0, 0]
    boot_null = paired_bootstrap(x_base, x_base, n_boot=10_000, seed=20261209)
    assert boot_null["mean_diff"] == 0.0 and boot_null["ci95_low"] == 0.0
    assert paired_sign_flip_test(x_base, x_base)["p_signflip"] == 1.0

    # Exact step-down Holm-Bonferroni verification
    hb = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20})
    assert np.isclose(hb["a"], 0.04)  # 4 * 0.01
    assert np.isclose(hb["c"], 0.09)  # 3 * 0.03
    assert np.isclose(hb["b"], 0.09)  # max(0.09, 2 * 0.04 = 0.08) -> step-down monotonicity!
    assert np.isclose(hb["d"], 0.20)  # max(0.09, 1 * 0.20)

    # Document-level paired PPL inference (lower NLL is better; exact sign-flip for n_docs=8!)
    nll_sparse = np.array([2.40, 2.55, 2.30, 2.60, 2.45, 2.50, 2.38, 2.62])
    nll_hybrid = nll_sparse - 0.08
    ppl_res = paired_ppl_bootstrap(nll_hybrid, nll_sparse, n_boot=10_000, seed=20261209)
    assert "p_boot" not in ppl_res
    assert ppl_res["n_docs"] == 8
    assert ppl_res["delta_nll"] < 0.0 and ppl_res["delta_ppl"] < 0.0
    assert ppl_res["delta_ppl_ci95"][1] < 0.0
    assert np.isclose(ppl_res["p_signflip"], 2.0 / 256.0, rtol=1e-12)
    assert ppl_res["p_wilcoxon"] < 0.01


def test_regression_detector_and_markdown_json_formatter_rule12():
    # Clean synthetic experiment: hybrid_delta beats sparse_only & streaming_llm everywhere
    clean_records = []
    for i in range(4):
        iid = f"fwe_agg_val_L8192_{i:02d}"
        clean_records.append(
            {
                "item_id": iid, "task": "fwe_agg", "target_length": 8192, "method": "full_kv",
                "score": 1.0, "retained_budget_bytes": 16 * 1024**2, "peak_vram_bytes": 4 * 1024**3,
                "ttft_sec": 0.4, "wall_sec": 0.6,
            }
        )
        clean_records.append(
            {
                "item_id": iid, "task": "fwe_agg", "target_length": 8192, "method": "streaming_llm",
                "score": 0.33, "retained_budget_bytes": 2 * 1024**2, "peak_vram_bytes": 3.5 * 1024**3,
                "ttft_sec": 0.3, "wall_sec": 0.5,
            }
        )
        clean_records.append(
            {
                "item_id": iid, "task": "fwe_agg", "target_length": 8192, "method": "sparse_only",
                "score": 0.67, "retained_budget_bytes": 2 * 1024**2, "peak_vram_bytes": 3.5 * 1024**3,
                "ttft_sec": 0.3, "wall_sec": 0.5,
            }
        )
        clean_records.append(
            {
                "item_id": iid, "task": "fwe_agg", "target_length": 8192, "method": "hybrid_delta",
                "score": 1.0, "retained_budget_bytes": 2 * 1024**2, "peak_vram_bytes": 3.6 * 1024**3,
                "ttft_sec": 0.35, "wall_sec": 0.55,
            }
        )

    reg_clean = detect_regressions(clean_records)
    assert reg_clean["n_aggregate_regressions"] == 0
    assert reg_clean["n_item_regressions"] == 0

    # Rule-12 tamper test: degrade hybrid_delta below sparse_only -> detector MUST catch it!
    poisoned_records = copy.deepcopy(clean_records)
    for r in poisoned_records:
        if r["method"] == "hybrid_delta":
            r["score"] = 0.25
    reg_bad = detect_regressions(poisoned_records)
    assert reg_bad["n_aggregate_regressions"] >= 2  # loses to streaming_llm AND sparse_only
    assert reg_bad["n_item_regressions"] >= 8

    summary = summarize_experiment(
        records=poisoned_records,
        setup={"model": "Qwen/Qwen2.5-1.5B-Instruct", "split": "val", "protocol": "doc_then_query", "window": 512},
        reference_method="sparse_only",
        n_boot=1000,
    )
    md = format_results_markdown(summary)
    js = json.loads(format_results_json(summary))
    assert "## Regressions / What Got Worse" in md
    assert "Live Retained MiB (% Full)" in md
    assert "Active Read MiB" in md
    assert "p_holm" in md
    assert "p_boot" not in md
    assert "hybrid_delta" in md and "sparse_only" in md
    assert js["regressions"]["n_aggregate_regressions"] >= 2


# ---------------------------------------------------------------------------
# 5. gpu_lock.py mutual exclusion + Rule-12 VRAM guard check (CPU-only!)
# ---------------------------------------------------------------------------
def test_gpu_lock_mutual_exclusion_and_vram_guard(tmp_path):
    lock_file = tmp_path / ".test_gpu.lock"

    # 5a. Safe peak VRAM passes cleanly under 10.5 GiB default cap
    assert DEFAULT_MAX_VRAM_GIB == 10.5
    with GpuLock(
        lock_path=lock_file,
        use_cuda=False,
        vram_reader=lambda: (int(9.2 * 1024**3), int(9.8 * 1024**3)),
        label="safe_run",
    ) as m:
        time.sleep(0.02)
    assert m.wall_sec >= 0.015
    assert m.peak_vram_bytes < DEFAULT_VRAM_LIMIT_BYTES

    # 5b. Rule-12 failure test: peak VRAM above 10.5 GiB MUST raise RuntimeError!
    with pytest.raises(RuntimeError, match="exceeded hard guard"):
        with GpuLock(
            lock_path=lock_file,
            use_cuda=False,
            vram_reader=lambda: (int(10.6 * 1024**3), int(10.8 * 1024**3)),
            label="oom_guard_test",
        ):
            pass

    # 5c. Mutual exclusion across two concurrent holders (uses separate open file descriptions)
    events: list[str] = []
    waits: list[float] = []

    def holder(name: str, hold_sec: float):
        with GpuLock(lock_path=lock_file, use_cuda=False, label=name) as gm:
            events.append(f"enter:{name}")
            waits.append(gm.wait_sec)
            time.sleep(hold_sec)
            events.append(f"exit:{name}")

    t1 = threading.Thread(target=holder, args=("w1", 0.15))
    t2 = threading.Thread(target=holder, args=("w2", 0.05))
    t1.start()
    time.sleep(0.03)
    t2.start()
    t1.join()
    t2.join()

    # Non-overlapping critical sections: exit:w1 MUST precede enter:w2
    assert events == ["enter:w1", "exit:w1", "enter:w2", "exit:w2"]
    assert max(waits) >= 0.08

    # 5d. Outer `/usr/bin/flock <lock_file> python ...` must NOT self-deadlock!
    if Path("/usr/bin/flock").exists():
        proc = subprocess.run(
            [
                "/usr/bin/flock",
                str(lock_file),
                sys.executable,
                "-c",
                f"from benchmarks.gpu_lock import GpuLock\n"
                f"with GpuLock(lock_path={str(lock_file)!r}, use_cuda=False) as m:\n"
                f"    print('OK', m.wait_sec)\n",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 6. runner.py geometry resolution & --dry-run-tasks CLI smoke test
# ---------------------------------------------------------------------------
@_REQUIRES_LEGACY_VAL_BANK
def test_runner_geometry_and_dry_run_cli(tmp_path):
    g_stream = resolve_geometry_for_length("streaming_llm", 8192, 12.5, 16, 512, 128, 16, 1, None)
    g_sparse = resolve_geometry_for_length("sparse_only", 8192, 12.5, 16, 512, 128, 16, 1, None)
    assert g_stream["n_sink"] + g_stream["window"] == 1024
    assert g_sparse["n_sink"] + g_sparse["window"] + g_sparse["sparse_cap"] <= 1024
    assert g_sparse["sparse_cap"] % 16 == 0 and g_sparse["sparse_cap"] > 0

    out_json = tmp_path / "dry_run_val.json"
    rc = runner_main(
        [
            "--model", "Qwen/Qwen2.5-1.5B-Instruct",
            "--split", "val",
            "--tasks", "all",
            "--lengths", "4096",
            "--max-items", "2",
            "--dry-run-tasks",
            "--out", str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "dry_run_tasks"
    assert data["total_items"] == 16  # 8 tasks x 2 items
    assert len(data["split_digest"]) == 64
    assert all(m["max_abs_err"] <= LENGTH_TOLERANCE_TOKENS for m in data["manifest"])


def test_runner_src_config_strict_byte_budget_parity():
    """Verify runner's locked defaults and policy configs satisfy strict_byte_match against src/config.py."""
    from benchmarks.runner import build_arg_parser, build_policy_config
    from src.config import FoldPolicyConfig, compute_memory_budget

    args = build_arg_parser().parse_args([])
    # Verify locked R3/R4 CLI defaults match src/config.py FoldPolicyConfig
    assert args.page_size == 128
    assert args.span_len == 24
    assert args.spans_per_page == 3
    assert args.use_asymmetric_kernel is False
    assert args.boltz_num_prototypes == 0
    assert args.boltz_proto_fraction == pytest.approx(0.20)
    assert args.boltz_kv_dtype == "bfloat16"
    assert args.head_selection_mode == "model_consensus"
    assert args.consensus_surprisal_weight == pytest.approx(1.0)

    methods = [
        "streaming_llm",
        "streaming_rerotated",
        "h2o_online",
        "h2o_age_norm",
        "token_topk_surprise",
        "snapkv_pooled",
        "snapkv_maxpool5",
        "quest_fixed_block",
        "fixed_grid_ablation",
        "sparse_only",
        "fold_only",
        "hybrid_mean",
        "hybrid_stein",
        "hybrid_delta",
        "hybrid_novel",
    ]
    budgets = {}
    for m in methods:
        geom = resolve_geometry_for_length(
            m, 8192, 12.5, args.n_sink, args.window, args.page_size, args.span_len, args.spans_per_page, None
        )
        if m not in ("streaming_llm", "streaming_rerotated", "fold_only", "full_kv"):
            assert geom["sparse_cap"] % 24 == 0 and geom["sparse_cap"] > 0
        cfg = build_policy_config(FoldPolicyConfig, m, geom, args)
        b = compute_memory_budget(cfg, num_layers=28, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
        assert b["budget_satisfied"] is True, f"{m} violated byte budget: {b}"
        budgets[m] = b

    # Verify CLI ablation flags map cleanly to FoldPolicyConfig
    abl_args = build_arg_parser().parse_args(
        [
            "--span-selector", "greedy",
            "--no-global-sigma-ref",
            "--no-causal-envelope",
            "--no-page-stitch",
            "--no-atomic-compaction",
            "--age-slope", "1e-5",
            "--chat-template", "auto",
            "--boltz-proto-fraction", "0.25",
            "--boltz-kv-dtype", "float32",
            "--head-selection-mode", "per_kv_head",
            "--consensus-surprisal-weight", "0.5",
        ]
    )
    geom_sp = resolve_geometry_for_length("sparse_only", 8192, 12.5, 16, 512, 128, 24, 2, None)
    abl_cfg = build_policy_config(FoldPolicyConfig, "sparse_only", geom_sp, abl_args)
    assert abl_cfg.span_selector == "greedy"
    assert abl_cfg.use_global_sigma_ref is False
    assert abl_cfg.use_causal_envelope is False
    assert abl_cfg.use_page_stitch is False
    assert abl_cfg.atomic_compaction is False
    assert abl_cfg.age_slope == pytest.approx(1e-5)
    assert abl_cfg.boltz_proto_fraction == pytest.approx(0.25)
    assert abl_cfg.boltz_kv_dtype == "float32"
    assert abl_cfg.head_selection_mode == "per_kv_head"
    assert abl_cfg.consensus_surprisal_weight == pytest.approx(0.5)

    # Fair baseline check: token_topk_surprise must keep 72 tokens/page (same as sparse_only at B=128, K=3, S=24), not 1!
    assert budgets["token_topk_surprise"]["keep_per_page"] == 72
    assert budgets["sparse_only"]["keep_per_page"] == 72

    # Reviewer-proof fairness invariant: Hybrid* total bytes <= SparseOnly total bytes <= target
    sp_bytes = budgets["sparse_only"]["total_retained_bytes"]
    for hm in ("hybrid_mean", "hybrid_stein", "hybrid_delta", "hybrid_novel"):
        assert budgets[hm]["total_retained_bytes"] <= sp_bytes, (
            f"{hm} ({budgets[hm]['total_retained_bytes']}) exceeded sparse_only ({sp_bytes})"
        )
        assert budgets[hm]["folded_state_bytes"] > 0


@_REQUIRES_LEGACY_VAL_BANK
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_chat_template_exact_split_and_markdown_scorer_rule12(tokenizers, model_id):
    """Verify native chat-template wrapping preserves exact token concatenation and Markdown parsing."""
    tok = tokenizers[model_id]
    for task in ALL_TASKS:
        it = generate_task_items(task, "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
        # Exact token concatenation invariance: encode(doc_text) + encode(query_text) == encode(doc_text + query_text)
        assert it.doc_ids + it.query_ids == it.full_ids
        if task == "long_ppl":
            assert "<|im_start|>" not in it.doc_text
            assert it.query_text == ""
        else:
            assert it.metadata.get("chat_template_applied") is True
            assert "<|im_start|>assistant\n" in it.query_text
            reencoded = tok.encode(it.doc_text + it.query_text, add_special_tokens=False)
            assert reencoded == it.full_ids, f"BPE boundary mismatch on {model_id} {task}"

    # Markdown wrapper parser test + Rule-12 negative control
    sniah_it = generate_task_items("s_niah", "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
    pk = sniah_it.answer["passkey"]
    assert score_prediction(sniah_it, f"**`{pk}`**")["exact_match"] == 1.0
    assert score_prediction(sniah_it, f"**`{sniah_it.answer['prefix']}-0000`**")["exact_match"] == 0.0
    assert score_prediction(sniah_it, f"**`{sniah_it.answer['prefix']}-0000`**")["prefix_only_hallucination"] == 1.0

    tsu_it = generate_task_items("tsu", "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
    q0, q1 = tsu_it.answer["queried"]
    act0, act1 = tsu_it.answer["active"][q0], tsu_it.answer["active"][q1]
    rev1 = tsu_it.answer["revoked"][q1][0]
    md_ok = f"- **{q0}**: `{act0}`\n- **{q1}**: `{act1}`"
    assert score_prediction(tsu_it, md_ok)["exact_match"] == 1.0
    md_stale = f"- **{q0}**: `{act0}`\n- **{q1}**: `{rev1}`"
    assert score_prediction(tsu_it, md_stale)["stale_error_rate"] == 0.5


# ---------------------------------------------------------------------------
# 7. Rule-12 Adversarial Anti-Gaming Scorer Tests
# ---------------------------------------------------------------------------
def test_anti_gaming_scorers_reject_all_5_attacks_and_accept_valid(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]

    # 1. s_niah: multi-passkey guessing -> 0.0; unique passkey -> 1.0
    sn = generate_task_items("s_niah", "val", 4096, tok, n_items=1)[0]
    pk = sn.answer["passkey"]
    assert score_prediction(sn, f"The verification passkey is **{pk}**.")["exact_match"] == 1.0
    assert score_prediction(sn, f"{pk} or FALCON-123-4567")["exact_match"] == 0.0

    # 2. mk_niah_dense: swapped facility codes & unbound code dump -> 0.0; valid key-bound -> 1.0
    mk = generate_task_items("mk_niah_dense", "val", 4096, tok, n_items=1)[0]
    pairs = list(mk.answer["mapping"].items())
    # Valid key-bound (both formats Qwen produces)
    assert score_prediction(mk, "\n".join(f"{f}: {c}" for f, c in pairs))["exact_all"] == 1.0
    assert score_prediction(mk, "\n".join(f"FACILITY: {f}, CODE: {c}" for f, c in pairs))["exact_all"] == 1.0
    # Attack A: cyclic swap of all codes across facilities
    swapped = "\n".join(f"{pairs[i][0]}: {pairs[(i + 1) % len(pairs)][1]}" for i in range(len(pairs)))
    assert score_prediction(mk, swapped)["needle_recall"] == 0.0
    # Attack B: unbound code dump without facility names
    assert score_prediction(mk, "\n".join(c for _, c in pairs))["needle_recall"] == 0.0
    # Attack C: stuffing multiple codes onto one facility line
    spam = f"{pairs[0][0]}: {pairs[0][1]} {pairs[1][1]}"
    assert score_prediction(mk, spam)["needle_recall"] == 0.0

    # 3. mk_niah_overflow: listing all 4 categories OR multiple CAL- tags -> 0.0
    ov = generate_task_items("mk_niah_overflow", "val", 4096, tok, n_items=2)
    ov_maj = next(it for it in ov if it.answer["submode"] == "categorical_majority")
    ov_tag = next(it for it in ov if it.answer["submode"] == "evicted_fact")
    assert score_prediction(ov_maj, ov_maj.answer["expected"])["exact_match"] == 1.0
    all_cats_spam = ", ".join(ov_maj.answer["counts"].keys())
    assert score_prediction(ov_maj, all_cats_spam)["exact_match"] == 0.0
    assert score_prediction(ov_tag, ov_tag.answer["expected"])["exact_match"] == 1.0
    assert score_prediction(ov_tag, f"{ov_tag.answer['expected']} or CAL-9999")["exact_match"] == 0.0

    # 4. vt: multi-value guessing -> 0.0; valid single value & valid chain trace -> 1.0
    vt_it = generate_task_items("vt", "val", 4096, tok, n_items=1)[0]
    val = vt_it.answer["value"]
    dist = vt_it.answer["distractor_values"][0]
    chain = vt_it.answer["chain"]
    assert score_prediction(vt_it, val)["exact_match"] == 1.0
    valid_trace = f"{chain[0]} = {val} -> {chain[1]} = {chain[0]} -> {chain[-1]} = {val}\nAnswer: {val}"
    assert score_prediction(vt_it, valid_trace)["exact_match"] == 1.0
    assert score_prediction(vt_it, f"{val} or {dist}")["exact_match"] == 0.0
    assert score_prediction(vt_it, f"Target: {val}, Distractor: {dist}")["exact_match"] == 0.0
    assert score_prediction(vt_it, f"{dist}\n{val}")["exact_match"] == 0.0  # Bare dump without trace!

    # 5. tsu: swapped registers & active+revoked together -> 0.0; valid key-bound -> 1.0
    tsu_it = generate_task_items("tsu", "val", 4096, tok, n_items=1)[0]
    q0, q1 = tsu_it.answer["queried"]
    a0, a1 = tsu_it.answer["active"][q0], tsu_it.answer["active"][q1]
    r0 = tsu_it.answer["revoked"][q0][0]
    assert score_prediction(tsu_it, f"{q0}: {a0}\n{q1}: {a1}")["exact_match"] == 1.0
    # Swapped values across registers -> 0.0
    assert score_prediction(tsu_it, f"{q0}: {a1}\n{q1}: {a0}")["register_acc"] == 0.0
    # Active + revoked together on same register -> 0.0
    assert score_prediction(tsu_it, f"{q0}: {a0} (was {r0})\n{q1}: {a1}")["register_acc"] == 0.5
    # Unbound value dump -> 0.0
    assert score_prediction(tsu_it, f"{a0}\n{a1}")["register_acc"] == 0.0


# ---------------------------------------------------------------------------
# 8. 3-Split Pairwise 24-Word Shingle Disjointness & Blind Split
# ---------------------------------------------------------------------------
@_REQUIRES_LEGACY_VAL_BANK
def test_three_split_pairwise_24word_shingle_disjointness_and_tamper(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    assert len(VAL_QA_BANK) >= 12
    assert len(TEST_QA_BANK) == 24
    assert len(BLIND_QA_BANK) == 24

    by_split = {}
    for sp in ("val", "test", "blind_test"):
        items = []
        for task in ALL_TASKS:
            k = 12 if (task == "long_qa" and sp == "val") else (24 if task == "long_qa" else 3)
            items.extend(generate_task_items(task, sp, 4096, tok, n_items=k))
        by_split[sp] = items

    # Verify all 3 pairwise comparisons have strictly 0 fingerprint, doc, AND 24-word shingle overlaps!
    for a, b in (("val", "test"), ("val", "blind_test"), ("test", "blind_test")):
        rep = verify_split_disjointness(by_split[a], by_split[b], raise_on_overlap=True, check_24word_shingles=True)
        assert rep["is_disjoint"] is True
        assert rep["shingle_overlap_count"] == 0, f"{a} vs {b} leaked 24-word shingles!"
        assert rep["fingerprint_overlaps"] == []
        assert rep["doc_overlaps"] == []

    # Rule-12 24-word shingle tamper check: inject one 26-word prose slice from val into blind_test
    poisoned_blind = copy.deepcopy(by_split["blind_test"])
    val_ppl_words = by_split["val"][-1].doc_text.split()
    stolen_snippet = " ".join(val_ppl_words[100:130])
    poisoned_blind[0].doc_text = poisoned_blind[0].doc_text + "\n" + stolen_snippet + "\n"
    with pytest.raises(ValueError, match="shingle_24w_overlaps"):
        verify_split_disjointness(by_split["val"], poisoned_blind, raise_on_overlap=True, check_24word_shingles=True)


def test_live_retained_vs_active_read_memory_accounting():
    budget_12_5 = {"bytes_per_kv_token": 1024, "total_retained_bytes": 512 * 1024 * 28}
    m_full = resolve_live_memory_accounting("full_kv", 4096, {"retained_budget_bytes": 0}, budget_12_5, 28)
    assert m_full["live_retained_bytes"] == 4096 * 1024 * 28
    assert m_full["active_read_bytes"] == 4096 * 1024 * 28

    m_qa = resolve_live_memory_accounting("quest_query_aware", 4096, {"retained_budget_bytes": 512 * 1024 * 28}, budget_12_5, 28)
    assert m_qa["live_retained_bytes"] == 4096 * 1024 * 28  # True O(L) storage!
    assert m_qa["active_read_bytes"] == 512 * 1024 * 28     # 12.5% active read!

    m_snap = resolve_live_memory_accounting("snapkv_pooled", 4096, {"retained_budget_bytes": 512 * 1024 * 28}, budget_12_5, 28)
    assert m_snap["live_retained_bytes"] == 512 * 1024 * 28
    assert m_snap["peak_prefill_kv_bytes"] == 4096 * 1024 * 28



