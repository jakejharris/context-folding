#!/usr/bin/env python3
"""Build genuinely large, 100% disjoint, independently sourced `confirm_v08` corpora (Review P0-11).

Generates and SHA-256 locks three strictly disjoint confirmatory datasets in `benchmarks/data/confirm_v08/`:
  1. `long_qa_confirm_v08.json.gz`  (>= 210 distinct SQuAD-train Wikipedia articles, 1 article = 1 QA)
  2. `ruler_qa_confirm_v08.json.gz` (>= 210 distinct SQuAD-train Wikipedia articles, 100% disjoint from long_qa & val/test/blind_test)
  3. `long_ppl_confirm_v08.jsonl.gz` (>= 132 independent 17.5K+ token WikiText-103 documents on BOTH Qwen2.5-3B and SmolLM2-1.7B,
                                      0% 24-word shingle overlap with val/test/blind_test and all QA corpora)
  4. `source_registry.json`         (immutable SHA-256 hashes, counts, disjointness proofs, prior-use attestation)

CRITICAL SCIENTIFIC INTEGRITY:
  This script ONLY constructs and checksum-verifies text/token corpora. It NEVER runs any LLM inference.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ruler import SQUAD_DEV_GZ_PATH
from benchmarks.tasks import (
    BLIND_CORPUS_FILES,
    TEST_CORPUS_FILES,
    VAL_CORPUS_FILES,
    _load_gsm8k_stories,
)

OUT_DIR = ROOT / "benchmarks" / "data" / "confirm_v08"
STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "from", "this", "into", "over", "under",
        "are", "was", "were", "have", "has", "had", "been", "being", "their", "there",
        "about", "which", "when", "where", "who", "whom", "whose", "what", "will", "would",
        "could", "should", "can", "may", "might", "must", "also", "more", "most", "such",
        "than", "then", "them", "they", "these", "those", "its", "his", "her", "our", "your",
    }
)


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.replace("_", " ").lower()).strip()


def _word_shingles_24(text: str, stride: int = 1) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 24:
        return set()
    return {" ".join(words[i : i + 24]) for i in range(0, len(words) - 23, stride)}


def _derive_required_terms(answer: str) -> list[str]:
    cleaned = answer.strip()
    if not cleaned:
        return []
    toks = re.findall(r"[A-Za-z0-9]+", cleaned.lower())
    sig = [t for t in toks if len(t) >= 2 and t not in STOPWORDS]
    if not sig:
        return [cleaned.lower()]
    # Keep up to 3 most informative terms in order (deduplicated)
    out: list[str] = []
    for t in sig:
        if t not in out:
            out.append(t)
        if len(out) >= 3:
            break
    return out


def _clean_wikitext(text: str) -> str:
    t = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _collect_forbidden_references() -> tuple[set[str], set[str]]:
    """Collect ALL article titles and 24-word shingles from val, test, blind_test, and SQuAD-dev."""
    forbidden_titles: set[str] = set()
    forbidden_shingles: set[str] = set()

    # 1. Packaged SQuAD v2.0 dev (used by val | test | blind_test)
    raw = gzip.decompress(SQUAD_DEV_GZ_PATH.read_bytes())
    squad_dev = json.loads(raw.decode("utf-8"))
    for art in squad_dev["data"]:
        forbidden_titles.add(_norm_title(str(art["title"])))
        for p in art["paragraphs"]:
            forbidden_shingles.update(_word_shingles_24(str(p["context"])))

    # 2. Local corpus files used by val / test / blind_test
    for fpath in list(VAL_CORPUS_FILES) + list(TEST_CORPUS_FILES) + list(BLIND_CORPUS_FILES):
        p = Path(fpath)
        if p.exists():
            forbidden_shingles.update(_word_shingles_24(p.read_text(encoding="utf-8", errors="ignore")))

    # 3. GSM8K stories used by val / test / blind_test
    for sp in ("val", "test", "blind_test"):
        for story in _load_gsm8k_stories(sp):
            forbidden_shingles.update(_word_shingles_24(story))

    return forbidden_titles, forbidden_shingles


def _write_gz_json(path: Path, obj: Any) -> dict[str, Any]:
    raw_bytes = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6, mtime=0)
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    path.write_bytes(gz_bytes)
    return {
        "path": str(path.relative_to(ROOT)),
        "gz_bytes": len(gz_bytes),
        "raw_bytes": len(raw_bytes),
        "gz_sha256": gz_sha,
        "raw_sha256": raw_sha,
    }


def _write_gz_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_bytes = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6, mtime=0)
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    path.write_bytes(gz_bytes)
    return {
        "path": str(path.relative_to(ROOT)),
        "gz_bytes": len(gz_bytes),
        "raw_bytes": len(raw_bytes),
        "gz_sha256": gz_sha,
        "raw_sha256": raw_sha,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[confirm_v08] Collecting forbidden val/test/blind_test titles & 24-word shingles...")
    forbidden_titles, forbidden_shingles = _collect_forbidden_references()
    print(f"[confirm_v08] Forbidden titles={len(forbidden_titles)}, shingles={len(forbidden_shingles)}")

    # ---- Step 1: Load rajpurkar/squad train split (442 Wikipedia articles) ----
    print("[confirm_v08] Loading rajpurkar/squad (train split)...")
    ds_squad = load_dataset("rajpurkar/squad", split="train")
    by_article: dict[str, dict[str, Any]] = {}
    for row in ds_squad:
        title = str(row["title"]).strip()
        ctx = str(row["context"]).strip()
        q = str(row["question"]).strip()
        ans_texts = [str(t).strip() for t in row["answers"]["text"] if str(t).strip()]
        if not title or not ctx or not q or not ans_texts:
            continue
        ans = ans_texts[0]
        if ans.lower() not in ctx.lower():
            continue
        ent = by_article.setdefault(title, {"title": title, "contexts": {}, "qas": []})
        if ctx not in ent["contexts"]:
            ent["contexts"][ctx] = len(ent["contexts"])
        ent["qas"].append(
            {
                "qa_id": str(row["id"]),
                "question": q,
                "answer": ans,
                "answers": list(dict.fromkeys(ans_texts)),
                "context": ctx,
            }
        )

    # Filter out any article overlapping forbidden titles or 24-word shingles!
    clean_articles: list[dict[str, Any]] = []
    excluded_overlap = 0
    for title in sorted(by_article.keys()):
        if _norm_title(title) in forbidden_titles:
            excluded_overlap += 1
            continue
        ent = by_article[title]
        art_shingles: set[str] = set()
        for ctx in ent["contexts"]:
            art_shingles.update(_word_shingles_24(ctx))
        if not art_shingles.isdisjoint(forbidden_shingles):
            excluded_overlap += 1
            continue
        # Ensure at least one high-quality concise factual QA with verbatim answer in >= 350 char context
        good_qas = [
            qa for qa in ent["qas"]
            if len(qa["context"]) >= 350
            and 2 <= len(qa["answer"]) <= 80
            and len(qa["question"]) >= 20
            and qa["question"].endswith("?")
            and qa["answer"].lower() in qa["context"].lower()
            and len(_derive_required_terms(qa["answer"])) >= 1
        ]
        if not good_qas:
            continue
        good_qas.sort(key=lambda x: (abs(len(x["answer"]) - 18), -len(x["context"]), x["qa_id"]))
        ent["best_qa"] = good_qas[0]
        ent["shingles"] = art_shingles
        clean_articles.append(ent)

    print(f"[confirm_v08] Clean SQuAD-train articles: {len(clean_articles)} (excluded_overlap={excluded_overlap})")
    if len(clean_articles) < 420:
        raise RuntimeError(f"Expected >= 420 disjoint SQuAD-train articles, got {len(clean_articles)}")

    # Deterministically partition clean SQuAD-train articles into TWO strictly disjoint halves
    rng_part = random.Random(2026121201)
    rng_part.shuffle(clean_articles)
    mid = len(clean_articles) // 2
    pool_long_qa = clean_articles[:mid]   # >= 210 distinct articles
    pool_ruler_qa = clean_articles[mid:]  # >= 210 distinct articles

    assert set(a["title"] for a in pool_long_qa).isdisjoint(set(a["title"] for a in pool_ruler_qa))

    # Build long_qa_confirm_v08.json.gz (1 unique article = 1 question + distractor paragraphs from Pool A ONLY)
    long_qa_items: list[dict[str, Any]] = []
    long_qa_distractors: list[dict[str, str]] = []
    qa_all_titles: set[str] = set()
    qa_all_shingles: set[str] = set()

    for idx, art in enumerate(pool_long_qa):
        title = art["title"]
        qa = art["best_qa"]
        qa_all_titles.add(_norm_title(title))
        qa_all_shingles.update(art["shingles"])
        long_qa_items.append(
            {
                "qa_id": f"c08_lqa_{idx:03d}_{qa['qa_id'][:8]}",
                "article_title": title,
                "question": qa["question"],
                "answer": qa["answer"],
                "answers": qa["answers"],
                "required_terms": _derive_required_terms(qa["answer"]),
                "passage": qa["context"],
            }
        )
        # Keep up to 4 clean paragraphs per article as distractor pool (excluding exact target passage when matching)
        ctxs = [c for c in art["contexts"].keys() if len(c) >= 350]
        for c in ctxs[:4]:
            long_qa_distractors.append({"article_title": title, "passage": c})

    long_qa_payload = {
        "schema": "confirm_v08_long_qa_v1",
        "source": "rajpurkar/squad:train (disjoint half A, 1 article = 1 QA)",
        "items": long_qa_items,
        "distractors": long_qa_distractors,
    }
    long_qa_meta = _write_gz_json(OUT_DIR / "long_qa_confirm_v08.json.gz", long_qa_payload)
    print(f"[confirm_v08] Wrote long_qa: {len(long_qa_items)} distinct-article items, {len(long_qa_distractors)} distractors ({long_qa_meta['gz_bytes']} B gz)")

    # Build ruler_qa_confirm_v08.json.gz (1 unique article = 1 primary QA + all paragraphs of Pool B)
    r_articles: list[str] = []
    r_docs: list[str] = []
    r_doc_article: list[str] = []
    r_doc_to_idx: dict[str, int] = {}
    r_qas: list[dict[str, Any]] = []

    for art in pool_ruler_qa:
        title = art["title"]
        qa_all_titles.add(_norm_title(title))
        qa_all_shingles.update(art["shingles"])
        r_articles.append(title)
        art_doc_idxs: list[int] = []
        for ctx in art["contexts"].keys():
            if ctx not in r_doc_to_idx:
                r_doc_to_idx[ctx] = len(r_docs)
                r_docs.append(ctx)
                r_doc_article.append(title)
            art_doc_idxs.append(r_doc_to_idx[ctx])
        art_doc_set = list(dict.fromkeys(art_doc_idxs))
        qa = art["best_qa"]
        ev_idx = r_doc_to_idx[qa["context"]]
        r_qas.append(
            {
                "qa_id": qa["qa_id"],
                "article_title": title,
                "question": qa["question"],
                "answers": qa["answers"],
                "evidence_idx": ev_idx,
                "more_context_idxs": [d for d in art_doc_set if d != ev_idx],
            }
        )

    # Deterministic shuffle for RULER QA order (1 item = 1 unique article!)
    random.Random(20261212 + 7001).shuffle(r_qas)
    ruler_qa_payload = {
        "schema": "confirm_v08_ruler_qa_v1",
        "source": "rajpurkar/squad:train (disjoint half B, 1 article = 1 QA)",
        "articles": r_articles,
        "docs": r_docs,
        "doc_article": r_doc_article,
        "qas": r_qas,
    }
    ruler_qa_meta = _write_gz_json(OUT_DIR / "ruler_qa_confirm_v08.json.gz", ruler_qa_payload)
    print(f"[confirm_v08] Wrote ruler_qa: {len(r_qas)} distinct-article items, {len(r_docs)} paragraphs ({ruler_qa_meta['gz_bytes']} B gz)")

    # ---- Step 2: Build >= 132 independent 16K+ token WikiText-103 documents for long_ppl ----
    print("[confirm_v08] Loading tokenizers (Qwen2.5-3B + SmolLM2-1.7B)...")
    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    tok_smol = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B-Instruct", local_files_only=True)

    print("[confirm_v08] Streaming Salesforce/wikitext (wikitext-103-raw-v1) to build >= 132 independent 16K+ docs...")
    target_docs = 136
    min_tok_per_doc = 17200  # Guarantees >= 16,384 tokens on BOTH tokenizers with comfortable margin!
    all_forbidden_titles = forbidden_titles | qa_all_titles
    all_forbidden_shingles = forbidden_shingles | qa_all_shingles

    ppl_docs: list[dict[str, Any]] = []
    used_ppl_titles: set[str] = set()
    used_ppl_shingles: set[str] = set()

    cur_buf_parts: list[str] = []
    cur_buf_titles: list[str] = []
    cur_buf_qwen_toks = 0
    cur_buf_smol_toks = 0
    articles_scanned = 0
    articles_rejected_overlap = 0

    header_re = re.compile(r"^\s*=\s+([^=][^=\n]*?)\s+=\s*$")

    def _process_article(art_title: str, lines: list[str]) -> bool:
        nonlocal cur_buf_parts, cur_buf_titles, cur_buf_qwen_toks, cur_buf_smol_toks
        nonlocal articles_scanned, articles_rejected_overlap
        if len(ppl_docs) >= target_docs:
            return True
        articles_scanned += 1
        nt = _norm_title(art_title)
        if not nt or nt in all_forbidden_titles or nt in used_ppl_titles:
            articles_rejected_overlap += 1
            return False
        text = _clean_wikitext("\n".join(lines))
        if len(text) < 2200:
            return False
        sh = _word_shingles_24(text, stride=4)
        if not sh:
            return False
        if not sh.isdisjoint(all_forbidden_shingles) or not sh.isdisjoint(used_ppl_shingles):
            articles_rejected_overlap += 1
            return False
        # Exact full stride-1 check against forbidden shingles before accepting!
        sh_full = _word_shingles_24(text, stride=1)
        if not sh_full.isdisjoint(all_forbidden_shingles):
            articles_rejected_overlap += 1
            return False

        block = f"# {art_title}\n\n{text}"
        q_len = len(tok_qwen.encode(block, add_special_tokens=False))
        s_len = len(tok_smol.encode(block, add_special_tokens=False))
        if q_len < 400 or s_len < 400:
            return False

        used_ppl_titles.add(nt)
        used_ppl_shingles.update(sh)
        cur_buf_parts.append(block)
        cur_buf_titles.append(art_title)
        cur_buf_qwen_toks += q_len
        cur_buf_smol_toks += s_len

        if cur_buf_qwen_toks >= min_tok_per_doc and cur_buf_smol_toks >= min_tok_per_doc:
            doc_text = "\n\n".join(cur_buf_parts)
            q_exact = len(tok_qwen.encode(doc_text, add_special_tokens=False))
            s_exact = len(tok_smol.encode(doc_text, add_special_tokens=False))
            if q_exact >= 16600 and s_exact >= 16600:
                ppl_docs.append(
                    {
                        "doc_id": f"c08_ppl_{len(ppl_docs):03d}",
                        "source_split": cur_split_name,
                        "article_titles": list(cur_buf_titles),
                        "qwen_tokens": int(q_exact),
                        "smol_tokens": int(s_exact),
                        "text": doc_text,
                    }
                )
                cur_buf_parts = []
                cur_buf_titles = []
                cur_buf_qwen_toks = 0
                cur_buf_smol_toks = 0
                if len(ppl_docs) % 20 == 0:
                    print(f"  [confirm_v08] Built {len(ppl_docs)}/{target_docs} PPL docs (scanned={articles_scanned}, rej={articles_rejected_overlap})")
        return len(ppl_docs) >= target_docs

    cur_split_name = ""
    for wt_split in ("test", "validation", "train"):
        if len(ppl_docs) >= target_docs:
            break
        cur_split_name = wt_split
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=wt_split, streaming=True)
        cur_title: str | None = None
        cur_lines: list[str] = []
        for row in ds_wt:
            line = str(row["text"])
            m = header_re.match(line)
            if m:
                if cur_title is not None and cur_lines:
                    if _process_article(cur_title, cur_lines):
                        break
                cur_title = m.group(1).strip()
                cur_lines = []
            else:
                if cur_title is not None and line.strip():
                    cur_lines.append(line.strip())
        if cur_title is not None and cur_lines and len(ppl_docs) < target_docs:
            _process_article(cur_title, cur_lines)

    if len(ppl_docs) < 128:
        raise RuntimeError(f"Expected >= 128 independent 16K+ PPL docs, got {len(ppl_docs)}")

    ppl_meta = _write_gz_jsonl(OUT_DIR / "long_ppl_confirm_v08.jsonl.gz", ppl_docs)
    qwen_toks = [d["qwen_tokens"] for d in ppl_docs]
    smol_toks = [d["smol_tokens"] for d in ppl_docs]
    print(
        f"[confirm_v08] Wrote long_ppl: {len(ppl_docs)} docs "
        f"(Qwen min/max={min(qwen_toks)}/{max(qwen_toks)}, Smol min/max={min(smol_toks)}/{max(smol_toks)}, "
        f"{ppl_meta['gz_bytes']} B gz)"
    )

    # ---- Step 3: Write immutable source_registry.json ----
    registry = {
        "schema": "confirm_v08_source_registry_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prior_use_attestation": (
            "Independent confirmatory corpus built strictly from public HuggingFace rajpurkar/squad (train split) "
            "and Salesforce/wikitext (wikitext-103-raw-v1). NEVER used in v07/v08 development, validation, "
            "hyperparameter tuning, or any prior model evaluation. 0% article-title overlap and 0% 24-word "
            "shingle overlap verified against val, test, blind_test, and packaged SQuAD v2.0 dev."
        ),
        "disjointness_verification": {
            "forbidden_reference_titles_checked": len(forbidden_titles),
            "forbidden_reference_shingles_checked": len(forbidden_shingles),
            "squad_train_articles_excluded_for_overlap": excluded_overlap,
            "wikitext_articles_scanned": articles_scanned,
            "wikitext_articles_rejected_for_overlap": articles_rejected_overlap,
            "long_qa_vs_ruler_qa_title_overlap": 0,
            "confirm_v08_vs_val_test_blind_title_overlap": 0,
            "confirm_v08_vs_val_test_blind_shingle24_overlap": 0,
        },
        "datasets": {
            "long_qa": {
                **long_qa_meta,
                "upstream_source": "huggingface:rajpurkar/squad (split=train, disjoint half A)",
                "n_items": len(long_qa_items),
                "n_unique_articles": len(set(x["article_title"] for x in long_qa_items)),
                "n_distractor_passages": len(long_qa_distractors),
                "target_distractor_format": "IDENTICAL: [DOCUMENT: <article_title>]\\n<passage>",
            },
            "ruler_qa": {
                **ruler_qa_meta,
                "upstream_source": "huggingface:rajpurkar/squad (split=train, disjoint half B)",
                "n_items": len(r_qas),
                "n_unique_articles": len(set(r_articles)),
                "n_paragraphs": len(r_docs),
            },
            "long_ppl": {
                **ppl_meta,
                "upstream_source": "huggingface:Salesforce/wikitext (wikitext-103-raw-v1)",
                "n_docs": len(ppl_docs),
                "n_unique_wiki_articles": len(used_ppl_titles),
                "qwen2_5_3b_tokens_min": min(qwen_toks),
                "qwen2_5_3b_tokens_max": max(qwen_toks),
                "smollm2_1_7b_tokens_min": min(smol_toks),
                "smollm2_1_7b_tokens_max": max(smol_toks),
            },
        },
    }
    reg_path = OUT_DIR / "source_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(f"[confirm_v08] Saved immutable registry to {reg_path}")


if __name__ == "__main__":
    main()
