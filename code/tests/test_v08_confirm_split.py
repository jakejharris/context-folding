"""Deterministic verification tests for the untouched `confirm_v08` confirmatory split & 16K `fwe_agg` fix.

CRITICAL SCIENTIFIC INTEGRITY:
  These tests ONLY inspect deterministic task generation, split disjointness, tokenized count
  invariants, identical target/distractor formatting, fail-closed cardinality, and digest
  reproducibility. They NEVER evaluate any compressed KV method on `confirm_v08`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from benchmarks.ruler import (
    RULER_TASKS,
    _get_cwe_word_pool,
    _get_niah_key_pool,
    _load_squad_splits,
    _SPLIT_NOISE_LINES,
)
from benchmarks.tasks import (
    BLIND_CATEGORIES,
    BLIND_CODEWORDS,
    BLIND_FACILITIES,
    BLIND_FWE_VOCAB,
    BLIND_OVERFLOW_DIVISIONS,
    BLIND_REGISTERS,
    BLIND_STATE_WORDS,
    BLIND_VAR_NAMES,
    CONFIRM_V08_CATEGORIES,
    CONFIRM_V08_CODEWORDS,
    CONFIRM_V08_FACILITIES,
    CONFIRM_V08_FWE_VOCAB,
    CONFIRM_V08_OVERFLOW_DIVISIONS,
    CONFIRM_V08_REGISTERS,
    CONFIRM_V08_STATE_WORDS,
    CONFIRM_V08_VAR_NAMES,
    TEST_CATEGORIES,
    TEST_CODEWORDS,
    TEST_FACILITIES,
    TEST_FWE_VOCAB,
    TEST_OVERFLOW_DIVISIONS,
    TEST_REGISTERS,
    TEST_STATE_WORDS,
    TEST_VAR_NAMES,
    VAL_CATEGORIES,
    VAL_CODEWORDS,
    VAL_FACILITIES,
    VAL_FWE_VOCAB,
    VAL_OVERFLOW_DIVISIONS,
    VAL_REGISTERS,
    VAL_STATE_WORDS,
    VAL_VAR_NAMES,
    VALID_SPLITS,
    _load_confirm_v08_long_ppl,
    _load_confirm_v08_long_qa,
    _strip_chat_system_header,
    compute_split_digest,
    generate_task_items,
    verify_split_disjointness,
)


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)


@pytest.fixture(scope="module")
def smol_tokenizer():
    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B-Instruct", local_files_only=True)


def test_confirm_v08_vocabularies_and_independent_sources_strictly_disjoint() -> None:
    assert "confirm_v08" in VALID_SPLITS

    # Core task vocabularies: 0% overlap with val, test (holdout), AND blind_test!
    pairs = [
        (CONFIRM_V08_CODEWORDS, VAL_CODEWORDS, TEST_CODEWORDS, BLIND_CODEWORDS),
        (CONFIRM_V08_FACILITIES, VAL_FACILITIES, TEST_FACILITIES, BLIND_FACILITIES),
        (CONFIRM_V08_OVERFLOW_DIVISIONS, VAL_OVERFLOW_DIVISIONS, TEST_OVERFLOW_DIVISIONS, BLIND_OVERFLOW_DIVISIONS),
        (CONFIRM_V08_CATEGORIES, VAL_CATEGORIES, TEST_CATEGORIES, BLIND_CATEGORIES),
        (CONFIRM_V08_VAR_NAMES, VAL_VAR_NAMES, TEST_VAR_NAMES, BLIND_VAR_NAMES),
        (CONFIRM_V08_REGISTERS, VAL_REGISTERS, TEST_REGISTERS, BLIND_REGISTERS),
        (CONFIRM_V08_STATE_WORDS, VAL_STATE_WORDS, TEST_STATE_WORDS, BLIND_STATE_WORDS),
        (CONFIRM_V08_FWE_VOCAB, VAL_FWE_VOCAB, TEST_FWE_VOCAB, BLIND_FWE_VOCAB),
    ]
    for conf_v, val_v, test_v, blind_v in pairs:
        cset = set(conf_v)
        assert cset.isdisjoint(set(val_v) | set(test_v)), f"confirm_v08 vocab overlapped val|test: {cset & (set(val_v) | set(test_v))}"
        assert cset.isdisjoint(set(blind_v)), f"confirm_v08 vocab overlapped blind_test: {cset & set(blind_v)}"

    # RULER vocabularies & noise lines: 0% overlap with val, test, AND blind_test!
    conf_noise_words = set(re.findall(r"[a-z]+", _SPLIT_NOISE_LINES["confirm_v08"].lower()))
    for sp in ("val", "test", "blind_test"):
        sp_words = set(re.findall(r"[a-z]+", _SPLIT_NOISE_LINES[sp].lower()))
        assert conf_noise_words.isdisjoint(sp_words), f"RULER noise words overlapped {sp}: {conf_noise_words & sp_words}"

    conf_niah = set(_get_niah_key_pool("confirm_v08"))
    conf_cwe = set(_get_cwe_word_pool("confirm_v08"))
    for sp in ("val", "test", "blind_test"):
        assert conf_niah.isdisjoint(set(_get_niah_key_pool(sp)))
        assert conf_cwe.isdisjoint(set(_get_cwe_word_pool(sp)))

    # RULER SQuAD articles & paragraphs strictly disjoint from val, test, AND blind_test!
    squad = _load_squad_splits()
    conf_rqa_arts = set(squad["confirm_v08"]["articles"])
    conf_rqa_docs = set(squad["confirm_v08"]["docs"])
    assert len(conf_rqa_arts) >= 200
    assert len(squad["confirm_v08"]["qas"]) >= 200
    for sp in ("val", "test", "blind_test"):
        assert conf_rqa_arts.isdisjoint(set(squad[sp]["articles"])), f"ruler_qa overlapped {sp} articles!"
        assert conf_rqa_docs.isdisjoint(set(squad[sp]["docs"])), f"ruler_qa overlapped {sp} paragraphs!"

    # confirm_v08 long_qa: >= 200 distinct articles, 0% overlap with ruler_qa AND val|test|blind_test!
    lqa_items, lqa_dist = _load_confirm_v08_long_qa()
    lqa_arts = set(x["article_title"] for x in lqa_items)
    assert len(lqa_items) >= 200
    assert len(lqa_arts) == len(lqa_items), "Every confirm_v08 long_qa item must come from a unique article!"
    assert lqa_arts.isdisjoint(conf_rqa_arts), "confirm_v08 long_qa and ruler_qa share an article!"
    for sp in ("val", "test", "blind_test"):
        assert lqa_arts.isdisjoint(set(squad[sp]["articles"]))
    assert len(lqa_dist) >= 400

    # confirm_v08 long_ppl: >= 128 independent 16K+ documents with verified registry!
    ppl_docs = _load_confirm_v08_long_ppl()
    assert len(ppl_docs) >= 128
    reg_path = Path("benchmarks/data/confirm_v08/source_registry.json")
    assert reg_path.exists()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["disjointness_verification"]["confirm_v08_vs_val_test_blind_shingle24_overlap"] == 0
    assert reg["disjointness_verification"]["long_qa_vs_ruler_qa_title_overlap"] == 0


_HAYSTACK_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "data" / "confirm_v08" / "haystack_confirm_v08.json.gz"
_REQUIRES_HAYSTACK = pytest.mark.skipif(
    not _HAYSTACK_PATH.exists(),
    reason="haystack_confirm_v08.json.gz withheld from public clean-room bundle (see README.md)",
)


@_REQUIRES_HAYSTACK
def test_confirm_v08_generates_all_core_and_ruler_tasks_and_is_disjoint(qwen_tokenizer) -> None:
    core_tasks = ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa", "long_ppl")
    all_checked_tasks = core_tasks + RULER_TASKS

    confirm_items = []
    val_items = []
    test_items = []
    blind_items = []
    for task in all_checked_tasks:
        c_it = generate_task_items(task=task, split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=3)
        v_it = generate_task_items(task=task, split="val", target_length=4096, tokenizer=qwen_tokenizer, n_items=3)
        t_it = generate_task_items(task=task, split="test", target_length=4096, tokenizer=qwen_tokenizer, n_items=3)
        b_it = generate_task_items(task=task, split="blind_test", target_length=4096, tokenizer=qwen_tokenizer, n_items=3)
        assert len(c_it) == 3, f"{task} generated {len(c_it)} items != 3"
        confirm_items.extend(c_it)
        val_items.extend(v_it)
        test_items.extend(t_it)
        blind_items.extend(b_it)

    for sp_name, other in (("val", val_items), ("test", test_items), ("blind_test", blind_items)):
        rep = verify_split_disjointness(other, confirm_items, raise_on_overlap=True, check_24word_shingles=True)
        assert rep["is_disjoint"] is True, f"Overlap vs {sp_name}"
        assert rep["shingle_overlap_count"] == 0, f"24-word shingle overlap vs {sp_name}"

    # Reproducible split_sha256 across repeated generation AND distinct from val/test/blind_test!
    confirm_items_repeat = []
    for task in all_checked_tasks:
        confirm_items_repeat.extend(
            generate_task_items(task=task, split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=3)
        )
    sha1 = compute_split_digest(confirm_items)
    sha2 = compute_split_digest(confirm_items_repeat)
    assert sha1 == sha2
    assert sha1 != compute_split_digest(val_items)
    assert sha1 != compute_split_digest(test_items)
    assert sha1 != compute_split_digest(blind_items)


def test_confirm_v08_long_qa_identical_target_distractor_formatting_and_fail_closed_cardinality(qwen_tokenizer) -> None:
    """Review P0-11: identical target/distractor formatting (no DOCUMENT EXCERPT shortcut) + fail-closed cardinality."""
    items = generate_task_items(task="long_qa", split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=12)
    assert len(items) == 12
    for it in items:
        assert "=== DOCUMENT EXCERPT" not in it.doc_text
        assert "=== END EXCERPT ===" not in it.doc_text
        assert it.metadata.get("identical_excerpt_format") is True
        src_doc = it.metadata["source_doc"]
        assert f"[DOCUMENT: {src_doc}]" in it.doc_text
        assert str(it.answer["text"]).lower() in it.doc_text.lower()
        # Multiple distractors also use the exact same [DOCUMENT: ...] format
        headers = re.findall(r"\[DOCUMENT: [^\]]+\]", it.doc_text)
        assert len(headers) >= 4

    # Fail-closed cardinality: requesting > available MUST raise ValueError (NEVER silently truncate!)
    with pytest.raises(ValueError, match="silent truncation forbidden"):
        generate_task_items(task="long_qa", split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=250)
    with pytest.raises(ValueError, match="silent truncation"):
        generate_task_items(task="ruler_qa", split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=250)
    with pytest.raises(ValueError, match="silent truncation forbidden"):
        generate_task_items(task="long_ppl", split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=150)


@_REQUIRES_HAYSTACK
def test_confirm_v08_exact_n128_non_truncated_qwen_4k_16k_and_smollm2_in_range(qwen_tokenizer, smol_tokenizer) -> None:
    """Verify exact N=128 non-truncated generation on Qwen2.5-3B (4K & 16K) and SmolLM2-1.7B (4K & 6K <= 8192)."""
    # 1. Qwen2.5-3B at 4K and 16K: all 5 core tasks + ruler_qa at exact N=128!
    for L in (4096, 16384):
        for task in ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa", "long_ppl", "ruler_qa"):
            items = generate_task_items(task=task, split="confirm_v08", target_length=L, tokenizer=qwen_tokenizer, n_items=128)
            assert len(items) == 128, f"Qwen L={L} {task} returned {len(items)} != 128"
            assert len({it.item_id for it in items}) == 128
            if task in ("long_qa", "ruler_qa"):
                # Every single item has a distinct Wikipedia article!
                if task == "long_qa":
                    arts = {it.metadata["source_doc"] for it in items}
                else:
                    arts = {it.metadata["article_title"] for it in items}
                assert len(arts) == 128, f"Qwen L={L} {task} had duplicate articles ({len(arts)}/128)"

    # 2. SmolLM2-1.7B strictly in-range <= 8,192 (4096 and 6144)!
    for L in (4096, 6144):
        assert L <= 8192
        for task in ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa", "long_ppl", "ruler_qa"):
            items = generate_task_items(task=task, split="confirm_v08", target_length=L, tokenizer=smol_tokenizer, n_items=128)
            assert len(items) == 128, f"SmolLM2 L={L} {task} returned {len(items)} != 128"
            assert all(it.actual_length <= 8192 - 64 for it in items), (
                f"SmolLM2 L={L} {task} exceeded in-range 8192-64 budget!"
            )


@_REQUIRES_HAYSTACK
@pytest.mark.parametrize("target_length", [4096, 16384])
def test_confirm_v08_fwe_agg_exact_tokenized_frequency_and_zero_filler_collision(qwen_tokenizer, target_length: int) -> None:
    """Verify confirm_v08 fwe_agg at 4K and 16K has exact tokenized counts, strict top-3 ordering,
    and zero non-vocab ALL-CAPS filler words competing with eligible codewords."""
    items = generate_task_items(
        task="fwe_agg",
        split="confirm_v08",
        target_length=target_length,
        tokenizer=qwen_tokenizer,
        n_items=8,
    )
    assert len(items) == 8
    vocab = list(CONFIRM_V08_FWE_VOCAB)
    vocab_set = set(vocab)

    for it in items:
        assert it.doc_ids + it.query_ids == it.full_ids
        decoded = _strip_chat_system_header(qwen_tokenizer.decode(it.doc_ids, skip_special_tokens=False))
        obs_counts = {
            w: len(re.findall(rf"\b{re.escape(w)}\b", decoded, flags=re.IGNORECASE)) for w in vocab
        }
        expected_counts = it.answer["counts"]
        assert obs_counts == expected_counts, f"{it.item_id}: tokenized counts != expected counts"

        top3 = it.answer["top3"]
        ranked = sorted(obs_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        assert [w for w, _ in ranked[:3]] == top3
        assert ranked[0][1] > ranked[1][1] > ranked[2][1] > ranked[3][1]
        assert ranked[2][1] >= 2 * ranked[3][1]

        caps = Counter(re.findall(r"\b[A-Z]{3,}\b", decoded))
        bad_caps = {w: c for w, c in caps.items() if w not in vocab_set and w not in ("TAG", "STREAM") and c >= 3}
        assert not bad_caps, f"{it.item_id}: unexpected ALL-CAPS filler tokens found: {bad_caps}"


@_REQUIRES_HAYSTACK
def test_p0_3_confirm_v08_portable_without_local_gsm8k_or_absolute_paths(
    qwen_tokenizer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review P0-3: confirm_v08 produces IDENTICAL split_sha256 even when local optional caches and host paths are missing."""
    import benchmarks.tasks as tasks_mod
    from benchmarks.runner import verify_items_against_manifest

    checked_tasks = ("s_niah", "mk_niah_overflow", "fwe_agg", "long_qa", "long_ppl") + RULER_TASKS

    # Baseline digest on current environment
    base_items_by_cell: dict[tuple[int, str], list] = {}
    base_all = []
    for task in checked_tasks:
        its = generate_task_items(task=task, split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=2)
        base_items_by_cell[(4096, task)] = its
        base_all.extend(its)
    base_sha = compute_split_digest(base_all)

    # Poison ALL local paths (GSM8K arrows + CONFIRM_V08_CORPUS_FILES) & flush caches
    monkeypatch.setattr(tasks_mod, "GSM8K_TRAIN_ARROW", Path("/nonexistent/hf_cache/gsm8k-train.arrow"))
    monkeypatch.setattr(tasks_mod, "GSM8K_TEST_ARROW", Path("/nonexistent/hf_cache/gsm8k-test.arrow"))
    monkeypatch.setattr(tasks_mod, "CONFIRM_V08_CORPUS_FILES", ("/nonexistent/doc1.md", "/nonexistent/doc2.md"))
    monkeypatch.setattr(tasks_mod, "_HAYSTACK_CACHE", {})
    monkeypatch.setattr(tasks_mod, "_CLEAN_FWE_FILLER_CACHE", {})
    monkeypatch.setattr(tasks_mod, "_GSM8K_CACHE", {})

    portable_all = []
    per_task_meta = {}
    for task in checked_tasks:
        its = generate_task_items(task=task, split="confirm_v08", target_length=4096, tokenizer=qwen_tokenizer, n_items=2)
        portable_all.extend(its)
        per_task_meta[task] = {
            "n_items": len(its),
            "task_sha256": compute_split_digest(its),
        }
    portable_sha = compute_split_digest(portable_all)
    assert portable_sha == base_sha, f"Portable confirm_v08 digest drifted: {portable_sha} != {base_sha}"

    # Verify haystack artifact is SHA-256 registered in source_registry.json
    reg = json.loads(Path("benchmarks/data/confirm_v08/source_registry.json").read_text(encoding="utf-8"))
    assert "haystack" in reg["datasets"]
    assert reg["datasets"]["haystack"]["path"] == "benchmarks/data/confirm_v08/haystack_confirm_v08.json.gz"

    # Pre-inference --verify-manifest digest guard passes on exact match and raises ValueError on any drift!
    manifest_p = tmp_path / "manifest.json"
    manifest_obj = {
        "schema": "phase_c_protocol_manifest_v1",
        "confirm_v08_split_digests_by_n": {
            "2": {
                "Qwen/Qwen2.5-3B-Instruct": {
                    "L4096_all": {
                        "target_length": 4096,
                        "n_items_per_task": 2,
                        "per_task": per_task_meta,
                    }
                }
            }
        },
    }
    manifest_p.write_text(json.dumps(manifest_obj), encoding="utf-8")

    ok = verify_items_against_manifest(
        manifest_p,
        model_name="Qwen/Qwen2.5-3B-Instruct",
        split="confirm_v08",
        items_by_cell=base_items_by_cell,
    )
    assert len(ok["verified_tasks"]) == len(checked_tasks)

    # Rule-12 negative control: tamper 1 task_sha256 -> MUST raise ValueError immediately!
    manifest_obj["confirm_v08_split_digests_by_n"]["2"]["Qwen/Qwen2.5-3B-Instruct"]["L4096_all"]["per_task"]["s_niah"][
        "task_sha256"
    ] = "0" * 64
    manifest_p.write_text(json.dumps(manifest_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="task_sha256 mismatch"):
        verify_items_against_manifest(
            manifest_p,
            model_name="Qwen/Qwen2.5-3B-Instruct",
            split="confirm_v08",
            items_by_cell=base_items_by_cell,
        )


def test_p1_2_runtime_smollm2_context_guard_rejects_8192_plus_64_and_accepts_4096_plus_128() -> None:
    """Review P1-2: SmolLM2 runtime guard rejects L=8192+64 > 8192 and accepts L=4096+128 <= 8192."""
    from benchmarks.runner import build_arg_parser, run_dry_tasks, validate_items_context_limit
    from benchmarks.tasks import BenchmarkItem

    def _dummy_item(length: int, task: str = "long_qa") -> BenchmarkItem:
        ids = [1] * length
        return BenchmarkItem(
            item_id=f"{task}_L{length}_0",
            task=task,
            split="confirm_v08",
            target_length=length,
            actual_length=length,
            doc_text="",
            query_text="",
            doc_ids=ids[:-16],
            query_ids=ids[-16:],
            full_ids=ids,
            answer={"text": "x"},
        )

    # Rejects SmolLM2 L=8192 + 64 = 8256 > 8192!
    with pytest.raises(ValueError, match="Runtime context limit exceeded"):
        validate_items_context_limit(
            {(8192, "long_qa"): [_dummy_item(8192, "long_qa")]},
            model_name="HuggingFaceTB/SmolLM2-1.7B-Instruct",
            max_position_embeddings=8192,
            base_max_new_tokens=64,
            allow_context_extrapolation=False,
        )

    # Accepts when explicit --allow-context-extrapolation is set!
    validate_items_context_limit(
        {(8192, "long_qa"): [_dummy_item(8192, "long_qa")]},
        model_name="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        max_position_embeddings=8192,
        base_max_new_tokens=64,
        allow_context_extrapolation=True,
    )

    # Accepts SmolLM2 L=4096 + 128 = 4224 <= 8192!
    validate_items_context_limit(
        {(4096, "long_qa"): [_dummy_item(4096, "long_qa")]},
        model_name="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        max_position_embeddings=8192,
        base_max_new_tokens=128,
        allow_context_extrapolation=False,
    )

    # CLI flag wiring check
    args = build_arg_parser().parse_args(["--allow-context-extrapolation", "--verify-manifest", "m.json"])
    assert args.allow_context_extrapolation is True
    assert args.verify_manifest == "m.json"

    # Real SmolLM2 dry-run check: rejects L=8192 (64 new tokens) and accepts L=4096 (128 new tokens)!
    with pytest.raises(ValueError, match="Runtime context limit exceeded"):
        run_dry_tasks(
            model_name="HuggingFaceTB/SmolLM2-1.7B-Instruct",
            split="confirm_v08",
            tasks=["long_qa"],
            lengths=[8192],
            max_items=1,
            out_path=None,
            base_max_new_tokens=64,
            allow_context_extrapolation=False,
        )
    ok_dry = run_dry_tasks(
        model_name="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        split="confirm_v08",
        tasks=["long_qa"],
        lengths=[4096],
        max_items=1,
        out_path=None,
        base_max_new_tokens=128,
        allow_context_extrapolation=False,
    )
    assert ok_dry["max_position_embeddings"] == 8192
    assert ok_dry["total_items"] == 1

