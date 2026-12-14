"""Comprehensive CPU-only verification suite for the 6-task RULER adapter (`benchmarks/ruler.py`).

Covers every Round 1 invariant and failure control:
  - All 6 RULER tasks dispatched through `generate_task_items()` and `score_prediction()`.
  - Same-seed determinism & digest stability, prefix stability under increasing `n_items`.
  - Pairwise 3-split disjointness (`val`, `test`, `blind_test`) with 24-word shingle audit + tamper control.
  - Chat template ON (`auto`) and OFF (`off`), verifying `doc_ids + query_ids == full_ids == encode(doc_text + query_text)`.
  - Both cached tokenizer fixtures (`Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`) across `{4096, 8192, 16384, 32768}`.
  - Independent verification from rendered text (NIAH uniqueness, VT chain execution, CWE recount & worked-example
    disjointness, FWE Zipf ranking ignoring dots, QA verbatim evidence + SQuAD checksum & article partitioning).
  - Dual scoring (published substring `score` vs strict `exact_match`) including 4/5 VT partial credit (`score=0.8,
    exact_match=0.0`), wrong QA alias failure, and answer-dump + distractor strict exact-match rejection.
  - Runner task expansion (`all` preserved as 8 tasks, `ruler` -> 6 tasks), `doc_then_query` validation before
    model load, `--dry-run-tasks`, and `stats.py` binary vs fractional classification.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter

import pytest
from transformers import AutoTokenizer

from benchmarks.ruler import (
    RULER_TASKS,
    RULER_UPSTREAM_REVISION,
    RULER_UPSTREAM_VARIANTS,
    SQUAD_DEV_GZ_PATH,
    SQUAD_DEV_GZ_SHA256,
    _load_squad_splits,
    format_ruler_aggregate_pct,
)
from benchmarks.runner import build_arg_parser, expand_tasks, main as runner_main, run_benchmark
from benchmarks.stats import _is_binary_task
from benchmarks.tasks import (
    ALL_TASKS,
    LENGTH_TOLERANCE_TOKENS,
    SUPPORTED_LENGTHS,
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


def test_squad_packaged_checksum_and_article_partitioning():
    assert SQUAD_DEV_GZ_PATH.exists()
    actual_sha = hashlib.sha256(SQUAD_DEV_GZ_PATH.read_bytes()).hexdigest()
    assert actual_sha == SQUAD_DEV_GZ_SHA256

    splits = _load_squad_splits()
    val_arts = set(splits["val"]["articles"])
    test_arts = set(splits["test"]["articles"])
    blind_arts = set(splits["blind_test"]["articles"])
    assert len(val_arts) + len(test_arts) + len(blind_arts) == 35
    assert val_arts.isdisjoint(test_arts)
    assert val_arts.isdisjoint(blind_arts)
    assert test_arts.isdisjoint(blind_arts)

    # Paragraph pools must also be strictly disjoint across all three splits
    val_docs = set(splits["val"]["docs"])
    test_docs = set(splits["test"]["docs"])
    blind_docs = set(splits["blind_test"]["docs"])
    assert val_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(blind_docs)
    assert test_docs.isdisjoint(blind_docs)


@pytest.mark.parametrize("model_id", MODEL_IDS)
@pytest.mark.parametrize("length", SUPPORTED_LENGTHS)
def test_all_6_ruler_tasks_hit_target_lengths_both_tokenizers(tokenizers, model_id, length):
    tok = tokenizers[model_id]
    for task in RULER_TASKS:
        items = generate_task_items(task, "val", length, tok, n_items=1, use_chat_template="auto")
        assert len(items) == 1
        it = items[0]
        assert it.actual_length == len(it.full_ids)
        assert abs(it.actual_length - length) <= LENGTH_TOLERANCE_TOKENS
        assert it.doc_ids + it.query_ids == it.full_ids
        assert tok.encode(it.doc_text + it.query_text, add_special_tokens=False) == it.full_ids
        assert it.metadata["upstream_variant"] == RULER_UPSTREAM_VARIANTS[task]
        assert it.metadata["upstream_revision"] == RULER_UPSTREAM_REVISION
        assert it.metadata["length_convention"] == "harness_prompt_tokens_pm64"
        assert len(it.metadata["item_fingerprint"]) == 64


@pytest.mark.parametrize("model_id", MODEL_IDS)
@pytest.mark.parametrize("chat_mode", ("auto", "off"))
def test_ruler_chat_on_and_off_exact_split_invariant(tokenizers, model_id, chat_mode):
    tok = tokenizers[model_id]
    for task in RULER_TASKS:
        it = generate_task_items(task, "val", 4096, tok, n_items=1, use_chat_template=chat_mode)[0]
        assert it.doc_ids + it.query_ids == it.full_ids
        assert tok.encode(it.doc_text + it.query_text, add_special_tokens=False) == it.full_ids
        assert abs(it.actual_length - 4096) <= LENGTH_TOLERANCE_TOKENS
        if chat_mode == "auto":
            assert it.metadata["chat_template_applied"] is True
            assert "<|im_start|>assistant\n" in it.query_text
        else:
            assert it.metadata["chat_template_applied"] is False
            assert "<|im_start|>" not in it.doc_text
            assert "<|im_start|>" not in it.query_text


def test_ruler_same_seed_determinism_and_prefix_stability(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    for task in RULER_TASKS:
        items_2a = generate_task_items(task, "val", 4096, tok, n_items=2, use_chat_template="auto")
        items_2b = generate_task_items(task, "val", 4096, tok, n_items=2, use_chat_template="auto")
        items_4 = generate_task_items(task, "val", 4096, tok, n_items=4, use_chat_template="auto")

        # Same-seed digest determinism
        assert compute_split_digest(items_2a) == compute_split_digest(items_2b)
        assert compute_split_digest(items_2a) == compute_split_digest(items_4[:2])

        # Prefix stability byte-for-byte when increasing n_items
        for a, b in zip(items_2a, items_4[:2]):
            assert a.item_id == b.item_id
            assert a.doc_text == b.doc_text
            assert a.query_text == b.query_text
            assert a.doc_ids == b.doc_ids
            assert a.query_ids == b.query_ids
            assert a.full_ids == b.full_ids
            assert a.answer == b.answer
            assert a.metadata["item_fingerprint"] == b.metadata["item_fingerprint"]


def test_ruler_pairwise_split_disjointness_and_tamper_control(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]
    by_split = {}
    for sp in ("val", "test", "blind_test"):
        items = []
        for task in RULER_TASKS:
            items.extend(generate_task_items(task, sp, 4096, tok, n_items=2, use_chat_template="auto"))
        by_split[sp] = items

    for a, b in (("val", "test"), ("val", "blind_test"), ("test", "blind_test")):
        rep = verify_split_disjointness(by_split[a], by_split[b], raise_on_overlap=True, check_24word_shingles=True)
        assert rep["is_disjoint"] is True
        assert rep["shingle_overlap_count"] == 0
        assert rep["fingerprint_overlaps"] == []
        assert rep["doc_overlaps"] == []

    # Rule-12 tamper check: inject a 30-word slice from val into test and assert overlap detection fails!
    poisoned_test = copy.deepcopy(by_split["test"])
    val_qa_words = [it for it in by_split["val"] if it.task == "ruler_qa"][0].doc_text.split()
    stolen = " ".join(val_qa_words[80:115])
    poisoned_test[0].doc_text = poisoned_test[0].doc_text + "\n" + stolen + "\n"
    with pytest.raises(ValueError, match="shingle_24w_overlaps"):
        verify_split_disjointness(by_split["val"], poisoned_test, raise_on_overlap=True, check_24word_shingles=True)


def test_ruler_independent_rendered_text_verification(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]

    # 1. ruler_niah_single: unique 7-digit value for key in rendered doc_text
    ns = generate_task_items("ruler_niah_single", "val", 4096, tok, n_items=2, use_chat_template="off")[0]
    key_ns = ns.answer["key"]
    found_ns = re.findall(rf"One of the special magic numbers for {re.escape(key_ns)} is:\s*(\d{{7}})\.", ns.doc_text)
    assert found_ns == ns.answer["gold"]

    # 2. ruler_niah_multikey: filled with distractor needles, target key uniquely bound to gold value
    mk = generate_task_items("ruler_niah_multikey", "val", 4096, tok, n_items=2, use_chat_template="off")[0]
    key_mk = mk.answer["key"]
    all_needles = re.findall(r"One of the special magic numbers for ([a-z\-]+) is:\s*(\d{7})\.", mk.doc_text)
    assert len(all_needles) > 50
    matching_mk = [val for k, val in all_needles if k == key_mk]
    assert matching_mk == mk.answer["gold"]

    # 3. ruler_vt: independently execute chain of 1 init + 4 ordered copies from rendered doc_text
    vt = generate_task_items("ruler_vt", "val", 4096, tok, n_items=2, use_chat_template="off")[0]
    env: dict[str, str] = {}
    stmts = list(re.finditer(r"VAR\s+([A-Z]{5})\s*=\s*(?:VAR\s+([A-Z]{5})|(\d{5}))\.", vt.doc_text))
    assert len(stmts) == 5
    for m in stmts:
        lhs, rhs_var, rhs_num = m.group(1), m.group(2), m.group(3)
        if rhs_num is not None:
            env[lhs] = rhs_num
        else:
            assert rhs_var in env, "Copy assignment appeared before source variable was assigned!"
            env[lhs] = env[rhs_var]
    solved_vt = [v for v, val in env.items() if val == vt.answer["value"]]
    assert solved_vt == vt.answer["gold"] and len(solved_vt) == 5

    # 4. ruler_cwe: recount scored list and prove worked example words are disjoint from scored list
    cwe = generate_task_items("ruler_cwe", "val", 4096, tok, n_items=2, use_chat_template="off")[0]
    # Split on the worked example's "Answer: ..." line
    parts = cwe.doc_text.split("Answer:")
    assert len(parts) == 2
    ex_section = parts[0]
    scored_section = parts[1].split("Below is a numbered list of words.", 1)[1]
    ex_words = set(re.findall(r"\b\d+\.\s+([a-z]+)\b", ex_section))
    scored_words = re.findall(r"\b\d+\.\s+([a-z]+)\b", scored_section)
    scored_counts = Counter(scored_words)
    assert ex_words.isdisjoint(scored_counts.keys())
    top10 = sorted(w for w, c in scored_counts.items() if c == 30)
    others = {c for w, c in scored_counts.items() if c != 30}
    assert len(top10) == 10
    assert others == {3}
    assert set(top10) == set(cwe.answer["gold"])

    # 5. ruler_fwe: recount coded words, confirm dots rank 1 and top 3 non-dot codes match gold
    fwe = generate_task_items("ruler_fwe", "val", 4096, tok, n_items=2, use_chat_template="off")[0]
    coded_line = fwe.doc_text.strip().splitlines()[-1]
    toks_fwe = coded_line.split()
    dot_cnt = sum(1 for x in toks_fwe if x == "...")
    code_cnts = Counter(x for x in toks_fwe if re.fullmatch(r"[a-z]{6}", x))
    top4 = code_cnts.most_common(4)
    assert dot_cnt > top4[0][1] > top4[1][1] > top4[2][1] > top4[3][1]
    assert [w for w, _ in top4[:3]] == fwe.answer["gold"]

    # 6. ruler_qa: locate verbatim evidence paragraph and confirm all aliases exist
    qa = generate_task_items("ruler_qa", "val", 4096, tok, n_items=2, use_chat_template="off")[0]
    splits = _load_squad_splits()
    qa_rec = next(q for q in splits["val"]["qas"] if q["qa_id"] == qa.metadata["qa_id"])
    ev_para = splits["val"]["docs"][qa_rec["evidence_idx"]]
    assert ev_para in qa.doc_text
    assert qa.answer["gold"] == qa_rec["answers"]
    assert qa.metadata["article_title"] in set(splits["val"]["articles"])


def test_ruler_scoring_published_vs_strict_exact_match_and_controls(tokenizers):
    tok = tokenizers["Qwen/Qwen2.5-1.5B-Instruct"]

    # VT: 4 of 5 correct -> score=0.8, exact_match=0.0; 5 of 5 -> 1.0/1.0; + distractor or dup -> 1.0/0.0
    vt = generate_task_items("ruler_vt", "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
    g_vt = vt.answer["gold"]
    s_4of5 = score_prediction(vt, ", ".join(g_vt[:4]))
    assert s_4of5["score"] == pytest.approx(0.8)
    assert s_4of5["exact_match"] == 0.0

    s_5of5 = score_prediction(vt, ", ".join(reversed(g_vt)))
    assert s_5of5["score"] == 1.0 and s_5of5["exact_match"] == 1.0

    s_dup = score_prediction(vt, ", ".join(g_vt + [g_vt[0]]))
    assert s_dup["score"] == 1.0 and s_dup["exact_match"] == 0.0

    s_dump_vt = score_prediction(vt, ", ".join(g_vt + ["ZZZZZ"]))
    assert s_dump_vt["score"] == 1.0 and s_dump_vt["exact_match"] == 0.0

    # CWE: numbered list exact match passes; answer dump with extra distractor fails strict exact match
    cwe = generate_task_items("ruler_cwe", "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
    g_cwe = cwe.answer["gold"]
    numbered_ok = " ".join(f"{i + 1}. {w}" for i, w in enumerate(g_cwe))
    assert score_prediction(cwe, numbered_ok)["score"] == 1.0
    assert score_prediction(cwe, numbered_ok)["exact_match"] == 1.0
    cwe_dump = score_prediction(cwe, ", ".join(g_cwe + ["extraword"]))
    assert cwe_dump["score"] == 1.0 and cwe_dump["exact_match"] == 0.0

    # FWE: control characters cleaned up; 3 exact passes; 3 + distractor fails exact_match
    fwe = generate_task_items("ruler_fwe", "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
    g_fwe = fwe.answer["gold"]
    assert score_prediction(fwe, f"\x00{g_fwe[0]}, {g_fwe[1]}, {g_fwe[2]}\x07")["exact_match"] == 1.0
    fwe_dump = score_prediction(fwe, f"{g_fwe[0]}, {g_fwe[1]}, {g_fwe[2]}, qqqqqq")
    assert fwe_dump["score"] == 1.0 and fwe_dump["exact_match"] == 0.0

    # NIAH single & multikey: exact scalar vs answer dump with extra number
    for t in ("ruler_niah_single", "ruler_niah_multikey"):
        it = generate_task_items(t, "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
        val = it.answer["gold"][0]
        assert score_prediction(it, f"{val}.")["exact_match"] == 1.0
        dump = score_prediction(it, f"{val} or 9999999")
        assert dump["score"] == 1.0 and dump["exact_match"] == 0.0
        wrong = score_prediction(it, "0000000")
        assert wrong["score"] == 0.0 and wrong["exact_match"] == 0.0

    # QA: valid alias passes, wrong alias fails, alias + extra distractor passes substring score but fails exact_match
    qa = generate_task_items("ruler_qa", "val", 4096, tok, n_items=1, use_chat_template="auto")[0]
    alias = qa.answer["gold"][0]
    assert score_prediction(qa, alias)["score"] == 1.0
    assert score_prediction(qa, alias)["exact_match"] == 1.0
    wrong_qa = score_prediction(qa, "COMPLETELY_WRONG_NONEXISTENT_ALIAS_XYZ")
    assert wrong_qa["score"] == 0.0 and wrong_qa["exact_match"] == 0.0
    dump_qa = score_prediction(qa, f"{alias} and ALSO_DISTRACTOR_PHRASE")
    assert dump_qa["score"] == 1.0 and dump_qa["exact_match"] == 0.0

    # Aggregate percentage rounding helper
    assert format_ruler_aggregate_pct([1.0, 0.8, 0.0]) == 60.0


def test_runner_task_expansion_protocol_validation_and_stats_classification(tmp_path):
    # Existing `--tasks all` expansion MUST remain the original 8 tasks!
    assert expand_tasks(["all"]) == list(ALL_TASKS)
    assert len(expand_tasks(["all"])) == 8
    assert expand_tasks(["ruler"]) == list(RULER_TASKS)
    assert len(expand_tasks(["ruler"])) == 6
    assert expand_tasks(["ruler_vt,ruler_qa"]) == ["ruler_vt", "ruler_qa"]

    # Validate doc_then_query for RULER BEFORE loading any model!
    parser = build_arg_parser()
    bad_args = parser.parse_args(
        ["--model", "NONEXISTENT/SHOULD_NOT_LOAD", "--tasks", "ruler", "--protocol", "single_pass"]
    )
    with pytest.raises(ValueError, match="doc_then_query"):
        run_benchmark(bad_args)

    # Dry-run CLI with --tasks ruler works cleanly on CPU
    out_json = tmp_path / "ruler_dry.json"
    rc = runner_main(
        [
            "--model", "Qwen/Qwen2.5-1.5B-Instruct",
            "--split", "val",
            "--tasks", "ruler",
            "--lengths", "4096",
            "--max-items", "1",
            "--dry-run-tasks",
            "--out", str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["tasks"] == list(RULER_TASKS)
    assert payload["total_items"] == 6

    # stats.py binary vs fractional classification
    for t in ("ruler_niah_single", "ruler_niah_multikey", "ruler_qa"):
        assert _is_binary_task(t) is True
    for t in ("ruler_vt", "ruler_cwe", "ruler_fwe"):
        assert _is_binary_task(t) is False
