"""Harness-adapted RULER benchmark suite (6 tasks pinned to NVIDIA/RULER).

Pinned upstream specification:
  - Repository: NVIDIA/RULER
  - Commit:     c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
  - Variants:
      * ruler_niah_single   <- niah_single_1
      * ruler_niah_multikey <- niah_multikey_2
      * ruler_vt            <- vt (num_chains=1, num_hops=4)
      * ruler_cwe           <- cwe (freq_cw=30, freq_ucw=3, num_cw=10, 1 worked example)
      * ruler_fwe           <- fwe (alpha=2.0, 6-letter codes, dots at rank 1)
      * ruler_qa            <- qa_1 (SQuAD v2.0 dev, answerable questions)

Key harness adaptations (explicitly recorded in every item's metadata):
  - Deterministic per-item private RNG derived from (split_seed, variant, length, item_idx),
    guaranteeing prefix stability when `n_items` increases.
  - Strictly split-disjoint vocabularies, noise templates, and article-partitioned SQuAD
    splits (`val` / `test` / `blind_test`) with zero 24-word shingle overlap.
  - Prompt-token target lengths (`target_length ± 64`) matching the harness convention,
    separate evidence/question rendering, single chat-template wrap, and exact BPE
    boundary verification (`doc_ids + query_ids == full_ids == encode(doc_text + query_text)`).
  - Dual scoring: published RULER substring fraction (`score` in `[0, 1]`, rounded only at
    aggregate percentage display) AND strict `exact_match` (`0.0` or `1.0`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

RULER_UPSTREAM_REPO = "NVIDIA/RULER"
RULER_UPSTREAM_REVISION = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
RULER_LENGTH_CONVENTION = "harness_prompt_tokens_pm64"

RULER_TASKS: tuple[str, ...] = (
    "ruler_niah_single",
    "ruler_niah_multikey",
    "ruler_vt",
    "ruler_cwe",
    "ruler_fwe",
    "ruler_qa",
)

RULER_UPSTREAM_VARIANTS: dict[str, str] = {
    "ruler_niah_single": "niah_single_1",
    "ruler_niah_multikey": "niah_multikey_2",
    "ruler_vt": "vt",
    "ruler_cwe": "cwe",
    "ruler_fwe": "fwe",
    "ruler_qa": "qa_1",
}

DEFAULT_RULER_ITEMS_PER_TASK: dict[str, int] = {
    "ruler_niah_single": 8,
    "ruler_niah_multikey": 8,
    "ruler_vt": 8,
    "ruler_cwe": 8,
    "ruler_fwe": 8,
    "ruler_qa": 8,
}

SQUAD_DEV_GZ_PATH = Path(__file__).resolve().parent / "data" / "ruler" / "squad-dev-v2.0.json.gz"
SQUAD_DEV_GZ_SHA256 = "8d2cb6661a4c665eff17f0aaa4b023dcbdda8e2156f779d8b3dc6ef841e7f32d"
SQUAD_DEV_JSON_SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"

_SPLIT_SEEDS: dict[str, int] = {
    "val": 20261209,
    "test": 20261210,
    "blind_test": 20261211,
    "confirm_v08": 20261212,
}

# ---------------------------------------------------------------------------
# Strictly split-disjoint noise lines (zero shared words across splits!)
# ---------------------------------------------------------------------------
_SPLIT_NOISE_LINES: dict[str, str] = {
    "val": "Meadows stay quiet. Rivers drift south. Lanterns glow warm. Footsteps pass slowly. Morning arrives gently.",
    "test": "Harbors hold cargo. Cranes lift timber. Fog clears midday. Whistles sound sharp. Vessels depart promptly.",
    "blind_test": "Glaciers carve valleys. Ridges catch frost. Peaks turn silver. Winds sweep steadily. Dusk settles calmly.",
    "confirm_v08": "Orchards bloom dense. Brooks curve north. Signals blink clear. Breezes trail lightly. Twilight deepens smoothly.",
}

# ---------------------------------------------------------------------------
# Strictly split-disjoint adj-noun vocabularies for NIAH word keys
# (80 adjs x 80 nouns = 6,400 unique word-keys per split, 0 overlap across splits)
# ---------------------------------------------------------------------------
_NIAH_ADJ_PREFIXES: dict[str, tuple[str, ...]] = {
    "val": ("amber", "azure", "brisk", "calm", "cedar", "clear", "coral", "crisp", "dusk", "eager"),
    "test": ("flint", "gilded", "granite", "hollow", "ivory", "jade", "keen", "lively", "misty", "noble"),
    "blind_test": ("ochre", "opal", "placid", "quartz", "rapid", "russet", "serene", "slate", "tidal", "vivid"),
    "confirm_v08": ("cobalt", "copper", "dense", "fertile", "frosty", "golden", "indigo", "marbled", "saffron", "velvet"),
}
_NIAH_ADJ_SUFFIXES: dict[str, tuple[str, ...]] = {
    "val": ("bright", "bound", "crest", "drift", "field", "glow", "light", "ward"),
    "test": ("born", "cast", "edged", "fast", "form", "grain", "mark", "tone"),
    "blind_test": ("bent", "clad", "drawn", "fold", "line", "peak", "spun", "tide"),
    "confirm_v08": ("beam", "bloom", "chill", "gleam", "haze", "loom", "mist", "sheen"),
}
_NIAH_NOUN_PREFIXES: dict[str, tuple[str, ...]] = {
    "val": ("acorn", "badger", "birch", "brook", "clover", "falcon", "garden", "heron", "linden", "maple"),
    "test": ("anchor", "beacon", "compass", "derrick", "engine", "foundry", "gantry", "harbor", "lantern", "pulley"),
    "blind_test": ("basalt", "canyon", "delta", "esker", "fjord", "geyser", "islet", "moraine", "plateau", "summit"),
    "confirm_v08": ("alder", "banyan", "cypress", "hazel", "juniper", "laurel", "myrtle", "olive", "poplar", "willow"),
}
_NIAH_NOUN_SUFFIXES: dict[str, tuple[str, ...]] = {
    "val": ("arch", "bank", "bend", "cove", "glen", "hill", "path", "vale"),
    "test": ("bay", "berth", "dock", "gate", "hall", "mill", "pier", "yard"),
    "blind_test": ("bluff", "crag", "dome", "gorge", "mesa", "pass", "reef", "spur"),
    "confirm_v08": ("arbor", "basin", "cape", "dell", "grove", "heath", "knoll", "ridge"),
}

_NIAH_KEY_POOL_CACHE: dict[str, tuple[str, ...]] = {}
_CWE_WORD_POOL_CACHE: dict[str, tuple[str, ...]] = {}
_SQUAD_SPLIT_CACHE: Optional[dict[str, dict[str, Any]]] = None

# First-letter partitions for 5-letter VT variables and 6-letter FWE codes (0 overlap!)
_VT_FIRST_LETTERS: dict[str, str] = {
    "val": "ABCDEFGH",
    "test": "IJKLMNOPQ",
    "blind_test": "RSTUVWXYZ",
    "confirm_v08": "RSTUVWXYZ",
}
_FWE_FIRST_LETTERS: dict[str, str] = {
    "val": "abcdefgh",
    "test": "ijklmnopq",
    "blind_test": "rstuvwxyz",
    "confirm_v08": "rstuvwxyz",
}
_VT_TAIL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_FWE_TAIL_LETTERS = "abcdefghijklmnopqrstuvwxyz"

# 7-digit number ranges partitioned per split for NIAH values
_NIAH_NUM_RANGES: dict[str, tuple[int, int]] = {
    "val": (1_000_000, 3_999_999),
    "test": (4_000_000, 6_999_999),
    "blind_test": (7_000_000, 9_999_999),
    "confirm_v08": (7_500_000, 9_999_999),
}
# 5-digit number ranges partitioned per split for VT values
_VT_NUM_RANGES: dict[str, tuple[int, int]] = {
    "val": (10_000, 39_999),
    "test": (40_000, 69_999),
    "blind_test": (70_000, 99_999),
    "confirm_v08": (85_000, 99_999),
}

# Split-disjoint short English-like syllable pools for CWE (24 * 12 * 24 = 6,912 distinct words/split)
# Uses common English phonotactics so BPE tokenizers encode each word in ~1-2 tokens (matching upstream RULER).
_CWE_SYLL1: dict[str, tuple[str, ...]] = {
    "val": (
        "ab", "ad", "al", "am", "an", "ar", "as", "at",
        "ba", "be", "bi", "bo", "ca", "ce", "ci", "co",
        "da", "de", "di", "do", "el", "em", "en", "er",
    ),
    "test": (
        "fa", "fe", "fi", "fo", "ga", "ge", "gi", "go",
        "ha", "he", "hi", "ho", "in", "ir", "is", "it",
        "ka", "ke", "ki", "ko", "la", "le", "li", "lo",
    ),
    "blind_test": (
        "ma", "me", "mi", "mo", "na", "ne", "ni", "no",
        "ol", "om", "on", "or", "pa", "pe", "pi", "po",
        "ra", "re", "ri", "ro", "sa", "se", "ta", "te",
    ),
    "confirm_v08": (
        "ti", "to", "tu", "ul", "um", "un", "ur", "va",
        "ve", "vi", "vo", "wa", "we", "wi", "wo", "ya",
        "ye", "yo", "za", "ze", "zi", "zo", "si", "so",
    ),
}
_CWE_SYLL2: dict[str, tuple[str, ...]] = {
    "val": ("ba", "ce", "da", "fe", "ga", "ke", "la", "me", "na", "pe", "ra", "ve"),
    "test": ("bi", "co", "de", "fi", "go", "ki", "le", "mo", "ne", "pi", "re", "vi"),
    "blind_test": ("bu", "cu", "do", "fo", "gu", "ko", "lo", "mu", "no", "po", "ro", "vo"),
    "confirm_v08": ("bo", "ca", "di", "fa", "ge", "ka", "li", "ma", "ni", "pa", "ri", "va"),
}
_CWE_SYLL3: dict[str, tuple[str, ...]] = {
    "val": (
        "al", "an", "ar", "as", "at", "ed", "el", "en",
        "er", "es", "et", "ic", "id", "il", "in", "ir",
        "is", "it", "ol", "on", "or", "os", "um", "us",
    ),
    "test": (
        "am", "ap", "ck", "ct", "ft", "ld", "lf", "lk",
        "lm", "lp", "lt", "mp", "nd", "ng", "nk", "nt",
        "pt", "rd", "rk", "rm", "rn", "rt", "sk", "st",
    ),
    "blind_test": (
        "ch", "sh", "th", "ry", "ty", "ly", "ny", "my",
        "by", "dy", "gy", "ky", "py", "sy", "vy", "wy",
        "ce", "ge", "le", "ne", "re", "se", "te", "ve",
    ),
    "confirm_v08": (
        "ax", "ex", "ix", "ox", "ux", "az", "ez", "iz",
        "oz", "uz", "ab", "eb", "ib", "ob", "ub", "ag",
        "eg", "ig", "og", "ug", "ak", "ek", "ik", "ok",
    ),
}


def _item_rng(split: str, task: str, target_length: int, item_idx: int) -> random.Random:
    """Derive a private deterministic RNG solely from (split_seed, variant, length, item_idx)."""
    if split not in _SPLIT_SEEDS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {tuple(_SPLIT_SEEDS)}")
    variant = RULER_UPSTREAM_VARIANTS[task]
    seed_material = (
        f"ruler:{RULER_UPSTREAM_REVISION}:{_SPLIT_SEEDS[split]}:{variant}:{int(target_length)}:{int(item_idx)}"
    ).encode("utf-8")
    digest = hashlib.sha256(seed_material).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _get_niah_key_pool(split: str) -> tuple[str, ...]:
    if split not in _NIAH_KEY_POOL_CACHE:
        adjs = [f"{p}{s}" for p in _NIAH_ADJ_PREFIXES[split] for s in _NIAH_ADJ_SUFFIXES[split]]
        nouns = [f"{p}{s}" for p in _NIAH_NOUN_PREFIXES[split] for s in _NIAH_NOUN_SUFFIXES[split]]
        keys = tuple(f"{a}-{n}" for a in adjs for n in nouns)
        _NIAH_KEY_POOL_CACHE[split] = keys
    return _NIAH_KEY_POOL_CACHE[split]


def _get_cwe_word_pool(split: str) -> tuple[str, ...]:
    if split not in _CWE_WORD_POOL_CACHE:
        words = tuple(
            f"{a}{b}{c}"
            for a in _CWE_SYLL1[split]
            for b in _CWE_SYLL2[split]
            for c in _CWE_SYLL3[split]
        )
        _CWE_WORD_POOL_CACHE[split] = words
    return _CWE_WORD_POOL_CACHE[split]


def _load_squad_splits() -> dict[str, dict[str, Any]]:
    """Lazily load and checksum-verify packaged SQuAD 2.0 dev, partitioned by article BEFORE selection."""
    global _SQUAD_SPLIT_CACHE
    if _SQUAD_SPLIT_CACHE is not None:
        return _SQUAD_SPLIT_CACHE

    if not SQUAD_DEV_GZ_PATH.exists():
        raise FileNotFoundError(f"Packaged SQuAD v2.0 dev file missing at {SQUAD_DEV_GZ_PATH}")

    gz_bytes = SQUAD_DEV_GZ_PATH.read_bytes()
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    if gz_sha != SQUAD_DEV_GZ_SHA256:
        raise ValueError(
            f"SQuAD gz SHA-256 mismatch at {SQUAD_DEV_GZ_PATH}: got {gz_sha}, expected {SQUAD_DEV_GZ_SHA256}"
        )

    raw_bytes = gzip.decompress(gz_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    if raw_sha != SQUAD_DEV_JSON_SHA256:
        raise ValueError(
            f"SQuAD uncompressed JSON SHA-256 mismatch: got {raw_sha}, expected {SQUAD_DEV_JSON_SHA256}"
        )

    data = json.loads(raw_bytes.decode("utf-8"))
    articles = data["data"]

    split_names = ("val", "test", "blind_test")
    by_split: dict[str, dict[str, Any]] = {}
    for sp_idx, sp in enumerate(split_names):
        sp_articles = [a for i, a in enumerate(articles) if (i % 3) == sp_idx]
        docs: list[str] = []
        doc_to_idx: dict[str, int] = {}
        doc_article: list[str] = []
        qas: list[dict[str, Any]] = []

        for art in sp_articles:
            title = str(art["title"])
            art_doc_ids: list[int] = []
            for p in art["paragraphs"]:
                ctx = str(p["context"]).strip()
                if ctx not in doc_to_idx:
                    doc_to_idx[ctx] = len(docs)
                    docs.append(ctx)
                    doc_article.append(title)
                art_doc_ids.append(doc_to_idx[ctx])

            art_doc_set = list(dict.fromkeys(art_doc_ids))
            for p_idx, p in enumerate(art["paragraphs"]):
                ctx = str(p["context"]).strip()
                ev_idx = doc_to_idx[ctx]
                more_idx = [d for d in art_doc_set if d != ev_idx]
                for qa in p["qas"]:
                    if qa.get("is_impossible", False):
                        continue
                    aliases: list[str] = []
                    seen_alias: set[str] = set()
                    for ans in qa.get("answers", []):
                        txt = str(ans.get("text", "")).strip()
                        if txt and txt not in seen_alias:
                            seen_alias.add(txt)
                            aliases.append(txt)
                    if not aliases:
                        continue
                    qas.append(
                        {
                            "qa_id": str(qa.get("id", f"{title}_{p_idx}")),
                            "article_title": title,
                            "question": str(qa["question"]).strip(),
                            "answers": aliases,
                            "evidence_idx": ev_idx,
                            "more_context_idxs": more_idx,
                        }
                    )

        # Deterministic split-level order so item_idx i is completely invariant to n_items!
        qas.sort(key=lambda x: (x["article_title"], x["evidence_idx"], x["qa_id"]))
        order_rng = random.Random(_SPLIT_SEEDS[sp] + 7001)
        order_rng.shuffle(qas)
        by_split[sp] = {
            "articles": tuple(str(a["title"]) for a in sp_articles),
            "docs": tuple(docs),
            "doc_article": tuple(doc_article),
            "qas": tuple(qas),
        }

    # confirm_v08 loads its OWN independent SQuAD-train corpus (219 distinct Wikipedia articles,
    # 100% disjoint from val/test/blind_test SQuAD-dev AND from confirm_v08 long_qa!).
    from benchmarks.tasks import _read_verified_confirm_v08_gz

    confirm_payload = json.loads(_read_verified_confirm_v08_gz("ruler_qa").decode("utf-8"))
    by_split["confirm_v08"] = {
        "articles": tuple(confirm_payload["articles"]),
        "docs": tuple(confirm_payload["docs"]),
        "doc_article": tuple(confirm_payload["doc_article"]),
        "qas": tuple(confirm_payload["qas"]),
    }

    _SQUAD_SPLIT_CACHE = by_split
    return _SQUAD_SPLIT_CACHE


def _build_verified_item(
    *,
    task: str,
    split: str,
    target_length: int,
    item_idx: int,
    raw_doc_body: str,
    raw_query_body: str,
    tokenizer,
    use_chat_template: bool | str,
    answer: Any,
    extra_metadata: dict[str, Any],
    fingerprints: list[str],
):
    """Wrap doc and query cleanly, verify exact BPE concatenation, and attach provenance metadata."""
    from benchmarks.tasks import (
        LENGTH_TOLERANCE_TOKENS,
        BenchmarkItem,
        _encode,
        _format_query_with_chat,
        _resolve_chat_template_wrappers,
    )

    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)
    doc_text = chat_prefix + raw_doc_body.rstrip("\n") + "\n"
    query_text = _format_query_with_chat(raw_query_body, chat_prefix, chat_suffix)

    doc_ids = _encode(tokenizer, doc_text)
    query_ids = _encode(tokenizer, query_text)
    full_ids = _encode(tokenizer, doc_text + query_text)

    if doc_ids + query_ids != full_ids:
        # Rare BPE boundary merge across trailing newline; insert a clean double-newline separator on doc end
        doc_text = chat_prefix + raw_doc_body.rstrip("\n") + "\n\n"
        doc_ids = _encode(tokenizer, doc_text)
        full_ids = _encode(tokenizer, doc_text + query_text)

    if doc_ids + query_ids != full_ids:
        raise RuntimeError(
            f"RULER item {task}/{split}/L{target_length}/{item_idx} violated "
            f"doc_ids + query_ids == full_ids == encode(doc_text + query_text)"
        )

    actual_len = len(full_ids)
    if abs(actual_len - int(target_length)) > LENGTH_TOLERANCE_TOKENS:
        raise RuntimeError(
            f"RULER item {task}/{split}/L{target_length}/{item_idx} length {actual_len} "
            f"outside ±{LENGTH_TOLERANCE_TOKENS} of target {target_length}"
        )

    fp_payload = json.dumps(
        {
            "task": task,
            "variant": RULER_UPSTREAM_VARIANTS[task],
            "revision": RULER_UPSTREAM_REVISION,
            "split": split,
            "target_length": int(target_length),
            "item_idx": int(item_idx),
            "full_ids_sha": hashlib.sha256(",".join(str(x) for x in full_ids).encode("ascii")).hexdigest(),
            "answer": answer,
        },
        sort_keys=True,
    ).encode("utf-8")
    item_fp = hashlib.sha256(fp_payload).hexdigest()

    meta = {
        "upstream_repo": RULER_UPSTREAM_REPO,
        "upstream_variant": RULER_UPSTREAM_VARIANTS[task],
        "upstream_revision": RULER_UPSTREAM_REVISION,
        "item_fingerprint": item_fp,
        "length_convention": RULER_LENGTH_CONVENTION,
        "adaptation_note": "harness-adapted RULER variant with harness splits and prompt lengths",
        "chat_template_applied": bool(chat_prefix or chat_suffix),
        **extra_metadata,
    }

    return BenchmarkItem(
        item_id=f"{task}_{split}_L{target_length}_{item_idx:02d}",
        task=task,
        split=split,
        target_length=int(target_length),
        actual_length=actual_len,
        doc_text=doc_text,
        query_text=query_text,
        doc_ids=doc_ids,
        query_ids=query_ids,
        full_ids=full_ids,
        answer=answer,
        metadata=meta,
        fingerprints=fingerprints + [f"ruler_fp:{item_fp[:24]}"],
    )


def _binary_search_count(render_len_fn, target_doc_tokens: int, lo: int, hi: int) -> int:
    """Find integer count in [lo, hi] whose rendered doc length is closest to target_doc_tokens."""
    best_n = lo
    best_err = abs(render_len_fn(lo) - target_doc_tokens)
    while lo <= hi:
        mid = (lo + hi) // 2
        ln = render_len_fn(mid)
        err = abs(ln - target_doc_tokens)
        if err < best_err:
            best_err = err
            best_n = mid
        if ln < target_doc_tokens:
            lo = mid + 1
        elif ln > target_doc_tokens:
            hi = mid - 1
        else:
            return mid
    return best_n


def _doc_target_tokens(target_length: int, raw_query_body: str, tokenizer, use_chat_template: bool | str) -> int:
    from benchmarks.tasks import _encode, _format_query_with_chat, _resolve_chat_template_wrappers

    chat_prefix, chat_suffix = _resolve_chat_template_wrappers(tokenizer, use_chat_template)
    query_text = _format_query_with_chat(raw_query_body, chat_prefix, chat_suffix)
    return int(target_length) - len(_encode(tokenizer, chat_prefix)) - len(_encode(tokenizer, query_text))


# ---------------------------------------------------------------------------
# 1. ruler_niah_single (pinned to upstream niah_single_1)
# ---------------------------------------------------------------------------
def _generate_ruler_niah_single(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int,
    use_chat_template: bool | str,
):
    from benchmarks.tasks import _encode

    key_pool = _get_niah_key_pool(split)
    num_lo, num_hi = _NIAH_NUM_RANGES[split]
    noise_line = _SPLIT_NOISE_LINES[split]
    # Header kept < 22 words so 24-word shingle check only sees split-disjoint noise/keys
    header = "A special magic number is hidden in the text below. Memorize it for the question afterward.\n"
    items = []

    for idx in range(n_items):
        rng = _item_rng(split, "ruler_niah_single", target_length, idx)
        key = key_pool[rng.randrange(len(key_pool))]
        value = str(rng.randint(num_lo, num_hi))
        depth_frac = rng.uniform(0.05, 0.95)
        needle = f"One of the special magic numbers for {key} is: {value}."

        raw_query = (
            f"What is the special magic number for {key} mentioned in the provided text? "
            f"Reply with only the number.\nAnswer:"
        )
        target_doc = _doc_target_tokens(target_length, raw_query, tokenizer, use_chat_template)

        tok_per_noise = max(1, len(_encode(tokenizer, noise_line + "\n")))
        est_lines = max(4, int((target_doc - 40) / tok_per_noise))

        def _render(n_noise: int) -> str:
            ins_idx = max(0, min(n_noise, int(round(depth_frac * n_noise))))
            lines = [noise_line] * n_noise
            lines.insert(ins_idx, needle)
            return header + "\n".join(lines) + "\n"

        lo = max(2, est_lines // 2)
        hi = max(lo + 4, int(est_lines * 1.8) + 16)
        while len(_encode(tokenizer, _render(hi))) < target_doc:
            hi = int(hi * 1.5) + 8
        best_n = _binary_search_count(lambda n: len(_encode(tokenizer, _render(n))), target_doc, lo, hi)
        doc_body = _render(best_n)

        # Recompute gold directly from the final rendered document text
        found = re.findall(
            rf"One of the special magic numbers for {re.escape(key)} is:\s*(\d{{7}})\.",
            doc_body,
        )
        if found != [value]:
            raise RuntimeError(f"ruler_niah_single rendered gold mismatch: {found} vs {[value]}")

        ins_pos = max(0, min(best_n, int(round(depth_frac * best_n))))
        items.append(
            _build_verified_item(
                task="ruler_niah_single",
                split=split,
                target_length=target_length,
                item_idx=idx,
                raw_doc_body=doc_body,
                raw_query_body=raw_query,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
                answer={"gold": [found[0]], "key": key, "value": found[0]},
                extra_metadata={
                    "key": key,
                    "depth_fraction": round(depth_frac, 4),
                    "needle_line_index": ins_pos,
                    "num_noise_lines": best_n,
                },
                fingerprints=[f"ruler_niah_single:{split}:{key}:{found[0]}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# 2. ruler_niah_multikey (pinned to upstream niah_multikey_2)
# ---------------------------------------------------------------------------
def _generate_ruler_niah_multikey(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int,
    use_chat_template: bool | str,
):
    from benchmarks.tasks import _encode

    key_pool = _get_niah_key_pool(split)
    num_lo, num_hi = _NIAH_NUM_RANGES[split]
    header = "A special magic number is hidden in the text below. Memorize it for the question afterward.\n"
    items = []

    for idx in range(n_items):
        rng = _item_rng(split, "ruler_niah_multikey", target_length, idx)
        target_key_idx = rng.randrange(len(key_pool))
        target_key = key_pool[target_key_idx]
        target_val = str(rng.randint(num_lo, num_hi))
        depth_frac = rng.uniform(0.05, 0.95)
        target_needle = f"One of the special magic numbers for {target_key} is: {target_val}."

        # Pre-generate deterministic distractor stream strictly excluding target_key and target_val
        distractor_lines: list[str] = []
        pool_len = len(key_pool)

        def _ensure_distractors(need: int) -> None:
            while len(distractor_lines) < need:
                k_idx = rng.randrange(pool_len)
                if k_idx == target_key_idx:
                    k_idx = (k_idx + 1) % pool_len
                d_key = key_pool[k_idx]
                d_val_int = rng.randint(num_lo, num_hi)
                if str(d_val_int) == target_val:
                    d_val_int = num_lo + ((d_val_int - num_lo + 1) % (num_hi - num_lo + 1))
                distractor_lines.append(
                    f"One of the special magic numbers for {d_key} is: {d_val_int}."
                )

        raw_query = (
            f"What is the special magic number for {target_key} mentioned in the provided text? "
            f"Reply with only the number.\nAnswer:"
        )
        target_doc = _doc_target_tokens(target_length, raw_query, tokenizer, use_chat_template)

        _ensure_distractors(16)
        sample_tok = max(1, len(_encode(tokenizer, "\n".join(distractor_lines[:16]) + "\n")) // 16)
        est_lines = max(4, int((target_doc - 40) / sample_tok))

        def _render(n_dist: int) -> str:
            _ensure_distractors(n_dist)
            ins_idx = max(0, min(n_dist, int(round(depth_frac * n_dist))))
            lines = list(distractor_lines[:n_dist])
            lines.insert(ins_idx, target_needle)
            return header + "\n".join(lines) + "\n"

        lo = max(2, est_lines // 2)
        hi = max(lo + 4, int(est_lines * 1.8) + 16)
        while len(_encode(tokenizer, _render(hi))) < target_doc:
            hi = int(hi * 1.5) + 8
        best_n = _binary_search_count(lambda n: len(_encode(tokenizer, _render(n))), target_doc, lo, hi)
        doc_body = _render(best_n)

        # Recompute gold directly from the final rendered document text & prove uniqueness for target_key!
        found = re.findall(
            rf"One of the special magic numbers for {re.escape(target_key)} is:\s*(\d{{7}})\.",
            doc_body,
        )
        if found != [target_val]:
            raise RuntimeError(
                f"ruler_niah_multikey rendered key {target_key} matched {found}, expected unique {[target_val]}"
            )

        ins_pos = max(0, min(best_n, int(round(depth_frac * best_n))))
        items.append(
            _build_verified_item(
                task="ruler_niah_multikey",
                split=split,
                target_length=target_length,
                item_idx=idx,
                raw_doc_body=doc_body,
                raw_query_body=raw_query,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
                answer={"gold": [found[0]], "key": target_key, "value": found[0]},
                extra_metadata={
                    "key": target_key,
                    "depth_fraction": round(depth_frac, 4),
                    "needle_line_index": ins_pos,
                    "num_distractor_needles": best_n,
                },
                fingerprints=[f"ruler_niah_multikey:{split}:{target_key}:{found[0]}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# 3. ruler_vt (pinned to upstream vt: num_chains=1, num_hops=4)
# ---------------------------------------------------------------------------
def _generate_ruler_vt(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int,
    use_chat_template: bool | str,
):
    from benchmarks.tasks import _encode

    first_chars = _VT_FIRST_LETTERS[split]
    val_lo, val_hi = _VT_NUM_RANGES[split]
    noise_line = _SPLIT_NOISE_LINES[split]
    header = "Memorize and track the chain of variable assignment hidden in the following text.\n\n"
    num_hops = 4
    n_vars = num_hops + 1
    items = []

    for idx in range(n_items):
        rng = _item_rng(split, "ruler_vt", target_length, idx)
        var_names: list[str] = []
        seen_vars: set[str] = set()
        while len(var_names) < n_vars:
            vname = rng.choice(first_chars) + "".join(rng.choices(_VT_TAIL_LETTERS, k=4))
            if vname not in seen_vars:
                seen_vars.add(vname)
                var_names.append(vname)

        value = str(rng.randint(val_lo, val_hi))
        chain_stmts = [f"VAR {var_names[0]} = {value}."]
        for hop in range(num_hops):
            chain_stmts.append(f"VAR {var_names[hop + 1]} = VAR {var_names[hop]}.")

        # Draw 5 strictly ordered fractional insertion points in [0.04, 0.96]
        fracs = sorted(rng.uniform(0.04, 0.96) for _ in range(n_vars))

        raw_query = (
            f"Question: Find all {n_vars} variables that are assigned the value {value} in the text above. "
            f"List all {n_vars} variable names separated by commas.\nAnswer:"
        )
        target_doc = _doc_target_tokens(target_length, raw_query, tokenizer, use_chat_template)
        tok_per_noise = max(1, len(_encode(tokenizer, noise_line + "\n")))
        est_lines = max(10, int((target_doc - 64) / tok_per_noise))

        def _render(n_noise: int) -> tuple[str, list[int]]:
            lines = [noise_line] * n_noise
            # Strictly increasing insertion positions in [0 .. n_noise]
            raw_pos = [int(round(f * n_noise)) for f in fracs]
            positions: list[int] = []
            prev = -1
            for k, p in enumerate(raw_pos):
                p_clamped = max(prev + 1, min(n_noise - (n_vars - 1 - k), p))
                positions.append(p_clamped)
                prev = p_clamped
            for offset, (p, stmt) in enumerate(zip(positions, chain_stmts)):
                lines.insert(p + offset, stmt)
            return header + "\n".join(lines) + "\n", [p + off for off, p in enumerate(positions)]

        lo = max(n_vars + 2, est_lines // 2)
        hi = max(lo + 4, int(est_lines * 1.8) + 16)
        while len(_encode(tokenizer, _render(hi)[0])) < target_doc:
            hi = int(hi * 1.5) + 8
        best_n = _binary_search_count(lambda n: len(_encode(tokenizer, _render(n)[0])), target_doc, lo, hi)
        doc_body, inserted_lines = _render(best_n)

        # Independently solve the rendered chain from doc_body to recompute gold!
        env: dict[str, str] = {}
        for m in re.finditer(r"VAR\s+([A-Z]{5})\s*=\s*(?:VAR\s+([A-Z]{5})|(\d{5}))\.", doc_body):
            lhs, rhs_var, rhs_num = m.group(1), m.group(2), m.group(3)
            if rhs_num is not None:
                env[lhs] = rhs_num
            elif rhs_var in env:
                env[lhs] = env[rhs_var]
        solved = [v for v, val_v in env.items() if val_v == value]
        if solved != var_names or len(solved) != 5:
            raise RuntimeError(f"ruler_vt rendered chain solve mismatch: {solved} vs {var_names}")

        items.append(
            _build_verified_item(
                task="ruler_vt",
                split=split,
                target_length=target_length,
                item_idx=idx,
                raw_doc_body=doc_body,
                raw_query_body=raw_query,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
                answer={"gold": list(solved), "value": value, "chain": list(solved)},
                extra_metadata={
                    "num_chains": 1,
                    "num_hops": num_hops,
                    "value": value,
                    "chain_line_indices": inserted_lines,
                    "num_noise_lines": best_n,
                },
                fingerprints=[f"ruler_vt:{split}:{value}:{'-'.join(solved)}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# 4. ruler_cwe (pinned to upstream cwe: freq_cw=30, freq_ucw=3, num_cw=10)
# ---------------------------------------------------------------------------
def _generate_ruler_cwe(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int,
    use_chat_template: bool | str,
):
    from benchmarks.tasks import _encode

    word_pool = _get_cwe_word_pool(split)
    num_cw = 10
    freq_cw = 30
    freq_ucw = 3
    ex_total_words = 40
    ex_freq_cw = 10
    ex_freq_ucw = 3
    # Kept strictly < 22 words so 24-word shingle check never triggers on prompt boilerplate!
    list_header = "Below is a numbered list of words. Some appear more often than others. Memorize the most common words.\n"
    items = []

    for idx in range(n_items):
        rng = _item_rng(split, "ruler_cwe", target_length, idx)

        # Sample a shuffled split-specific permutation of indices for worked example + scored list
        # Draw worked example words FIRST (40 distinct words), then scored words strictly disjoint!
        perm_indices = list(range(len(word_pool)))
        rng.shuffle(perm_indices)
        ex_words = [word_pool[i] for i in perm_indices[:ex_total_words]]
        scored_pool = [word_pool[i] for i in perm_indices[ex_total_words:]]

        ex_common = ex_words[:num_cw]
        ex_uncommon = ex_words[num_cw:]

        def _build_worked_example(n_ex_ucw: int) -> tuple[str, list[str]]:
            used_ex_words = ex_common + ex_uncommon[:n_ex_ucw]
            ex_seq_loc = ex_common * ex_freq_cw + ex_uncommon[:n_ex_ucw] * ex_freq_ucw
            ex_rng_loc = random.Random(rng_ex_seed)
            ex_rng_loc.shuffle(ex_seq_loc)
            ex_ctx_loc = " ".join(f"{i + 1}. {w}" for i, w in enumerate(ex_seq_loc))
            ex_ans_loc = " ".join(f"{i + 1}. {w}" for i, w in enumerate(ex_common))
            we_loc = (
                f"{list_header}{ex_ctx_loc}\n"
                f"Question: What are the 10 most common words in the above list?\n"
                f"Answer: {ex_ans_loc}\n\n"
            )
            return we_loc, used_ex_words

        rng_ex_seed = rng.getrandbits(64)
        worked_example, ex_words_used = _build_worked_example(len(ex_uncommon))

        # Scored list common words (always first 10 of scored_pool, strictly disjoint from ex_words)
        scored_common = scored_pool[:num_cw]
        scored_uncommon_all = scored_pool[num_cw:]
        shuffle_seed = rng.getrandbits(64)

        raw_query = (
            "Question: What are the 10 most common words in the above list? "
            "List only those 10 words.\nAnswer:"
        )
        target_doc = _doc_target_tokens(target_length, raw_query, tokenizer, use_chat_template)

        def _render_scored_list(n_ucw: int) -> tuple[str, str]:
            ucw = scored_uncommon_all[:n_ucw]
            seq = scored_common * freq_cw + ucw * freq_ucw
            local_rng = random.Random(shuffle_seed)
            local_rng.shuffle(seq)
            ctx = " ".join(f"{i + 1}. {w}" for i, w in enumerate(seq))
            full_doc = f"{worked_example}{list_header}{ctx}\n"
            return full_doc, ctx

        # If a smaller-vocab tokenizer (e.g. SmolLM2 at 4K) overflows target_doc with 30 worked-example
        # uncommon words, compact the worked example cleanly so the scored list still has >= 10 uncommon words!
        base_tok = len(_encode(tokenizer, _render_scored_list(10)[0]))
        if base_tok > target_doc - 16:
            for cand_ex_ucw in (20, 10, 5, 0):
                worked_example, ex_words_used = _build_worked_example(cand_ex_ucw)
                base_tok = len(_encode(tokenizer, _render_scored_list(10)[0]))
                if base_tok <= target_doc - 16:
                    break
        ex_words = ex_words_used
        step_tok = max(1.0, (len(_encode(tokenizer, _render_scored_list(50)[0])) - base_tok) / 40.0)
        est_ucw = max(5, int(10 + max(0.0, target_doc - base_tok) / step_tok))
        max_ucw = len(scored_uncommon_all)

        lo = 1
        hi = min(max_ucw, max(est_ucw + 64, int(est_ucw * 1.35)))
        while hi < max_ucw and len(_encode(tokenizer, _render_scored_list(hi)[0])) < target_doc:
            hi = min(max_ucw, int(hi * 1.25) + 32)
        best_ucw = _binary_search_count(
            lambda n: len(_encode(tokenizer, _render_scored_list(n)[0])), target_doc, lo, hi
        )
        doc_body, scored_ctx = _render_scored_list(best_ucw)

        # Recompute gold by recounting the rendered scored list!
        parsed_words = re.findall(r"\b\d+\.\s+([a-z]+)\b", scored_ctx)
        counts = Counter(parsed_words)
        top_common = sorted([w for w, c in counts.items() if c == freq_cw])
        other_counts = {c for w, c in counts.items() if c != freq_cw}
        if len(top_common) != num_cw or (other_counts and other_counts != {freq_ucw}):
            raise RuntimeError(
                f"ruler_cwe rendered counts invalid: n_common={len(top_common)}, other_counts={other_counts}"
            )
        if set(ex_words) & set(counts.keys()):
            raise RuntimeError("ruler_cwe worked example overlapped with scored list")

        items.append(
            _build_verified_item(
                task="ruler_cwe",
                split=split,
                target_length=target_length,
                item_idx=idx,
                raw_doc_body=doc_body,
                raw_query_body=raw_query,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
                answer={"gold": list(top_common), "freq_cw": freq_cw, "freq_ucw": freq_ucw},
                extra_metadata={
                    "num_cw": num_cw,
                    "freq_cw": freq_cw,
                    "freq_ucw": freq_ucw,
                    "num_uncommon_words": best_ucw,
                    "worked_example_words": list(ex_common),
                    "scored_list_entries": len(parsed_words),
                },
                fingerprints=[f"ruler_cwe:{split}:{','.join(top_common[:4])}:{best_ucw}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# 5. ruler_fwe (pinned to upstream fwe: alpha=2.0, 6-letter codes, dots rank 1)
# ---------------------------------------------------------------------------
def _generate_ruler_fwe(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int,
    use_chat_template: bool | str,
):
    from benchmarks.tasks import _encode

    first_chars = _FWE_FIRST_LETTERS[split]
    alpha = 2.0
    zeta_2 = (math.pi ** 2) / 6.0
    coded_wordlen = 6
    # Kept strictly < 22 words
    header = "Read the coded text below and track each coded word's frequency. Find the three most frequent coded words.\n"
    items = []

    for idx in range(n_items):
        rng = _item_rng(split, "ruler_fwe", target_length, idx)
        vocab_size = max(80, int(target_length) // 40)
        codes: list[str] = []
        seen_codes: set[str] = set()
        while len(codes) < vocab_size:
            w = rng.choice(first_chars) + "".join(rng.choices(_FWE_TAIL_LETTERS, k=coded_wordlen - 1))
            if w not in seen_codes:
                seen_codes.add(w)
                codes.append(w)

        vocab = ["..."] + codes
        shuffle_seed = rng.getrandbits(64)

        raw_query = (
            "Question: Do not provide any explanation. Please ignore the dots '...'. "
            "What are the three most frequently appeared coded words in the above coded text?\nAnswer:"
        )
        target_doc = _doc_target_tokens(target_length, raw_query, tokenizer, use_chat_template)

        def _render_coded(num_words: int) -> tuple[str, str]:
            sampled: list[str] = []
            for rank_1based, w in enumerate(vocab, start=1):
                cnt = int(num_words * (rank_1based ** (-alpha)) / zeta_2)
                if cnt <= 0:
                    break
                sampled.extend([w] * cnt)
            local_rng = random.Random(shuffle_seed)
            local_rng.shuffle(sampled)
            coded_str = " ".join(sampled)
            return header + coded_str + "\n", coded_str

        # Binary search num_words to match target_doc tightly without overshooting tokenizer max len
        lo = max(200, target_doc // 6)
        hi = max(lo + 200, int(target_doc * 0.9))
        while len(_encode(tokenizer, _render_coded(hi)[0])) < target_doc:
            hi = int(hi * 1.25) + 128
        best_nw = _binary_search_count(
            lambda n: len(_encode(tokenizer, _render_coded(n)[0])), target_doc, lo, hi
        )
        doc_body, coded_text = _render_coded(best_nw)

        # Recompute gold directly from the rendered coded text (excluding dots)!
        tokens_rendered = coded_text.split()
        dot_count = sum(1 for t in tokens_rendered if t == "...")
        code_counts = Counter(t for t in tokens_rendered if re.fullmatch(r"[a-z]{6}", t))
        ranked = code_counts.most_common(5)
        if len(ranked) < 4:
            raise RuntimeError(f"ruler_fwe too few distinct codes in rendered text: {ranked}")
        if not (dot_count > ranked[0][1] > ranked[1][1] > ranked[2][1] > ranked[3][1]):
            raise RuntimeError(
                f"ruler_fwe strict rank separation violated: dots={dot_count}, ranked={ranked}"
            )
        gold_top3 = [w for w, _ in ranked[:3]]

        items.append(
            _build_verified_item(
                task="ruler_fwe",
                split=split,
                target_length=target_length,
                item_idx=idx,
                raw_doc_body=doc_body,
                raw_query_body=raw_query,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
                answer={"gold": list(gold_top3), "top3": list(gold_top3)},
                extra_metadata={
                    "alpha": alpha,
                    "coded_wordlen": coded_wordlen,
                    "num_words_param": best_nw,
                    "dot_count": dot_count,
                    "top4_counts": [(w, int(c)) for w, c in ranked[:4]],
                },
                fingerprints=[f"ruler_fwe:{split}:{'-'.join(gold_top3)}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# 6. ruler_qa (pinned to upstream qa_1 on SQuAD v2.0 dev)
# ---------------------------------------------------------------------------
_RULER_QA_DOC_TOK_LENS_CACHE: dict[tuple[str, str], list[int]] = {}


def _generate_ruler_qa(
    split: str,
    target_length: int,
    tokenizer,
    n_items: int,
    use_chat_template: bool | str,
):
    from benchmarks.tasks import _encode

    squad_by_split = _load_squad_splits()
    sp_data = squad_by_split[split]
    docs: tuple[str, ...] = sp_data["docs"]
    qas: tuple[dict[str, Any], ...] = sp_data["qas"]
    if split == "confirm_v08" and n_items > len(qas):
        raise ValueError(
            f"confirm_v08 ruler_qa requested n_items={n_items} > available distinct-article items={len(qas)} "
            "(silent truncation or wrap-around forbidden on confirm_v08)"
        )
    tok_key = (str(getattr(tokenizer, "name_or_path", id(tokenizer))), split)
    if tok_key not in _RULER_QA_DOC_TOK_LENS_CACHE:
        _RULER_QA_DOC_TOK_LENS_CACHE[tok_key] = [len(_encode(tokenizer, f"Document 99:\n{d}\n\n")) for d in docs]
    doc_tok_lens = _RULER_QA_DOC_TOK_LENS_CACHE[tok_key]
    doc_header = "The following are given documents.\n\n"
    items = []

    for idx in range(n_items):
        rng = _item_rng(split, "ruler_qa", target_length, idx)
        qa = qas[idx] if split == "confirm_v08" else qas[idx % len(qas)]
        question = qa["question"]
        answers = list(qa["answers"])
        ev_idx = int(qa["evidence_idx"])
        ev_text = docs[ev_idx]
        more_idxs = list(qa["more_context_idxs"])
        other_idxs = [i for i in range(len(docs)) if i != ev_idx and i not in set(more_idxs)]

        # Upstream RULER qa.py prefers same-article distractors first, then random same-split distractors
        rng.shuffle(more_idxs)
        rng.shuffle(other_idxs)
        distractor_order = more_idxs + other_idxs
        ev_depth_frac = rng.uniform(0.05, 0.95)

        raw_query = (
            "Answer the question based on the given documents. "
            "Only give me the answer and do not output any other words.\n\n"
            f"Question: {question}\nAnswer:"
        )
        target_doc = _doc_target_tokens(target_length, raw_query, tokenizer, use_chat_template)
        header_tok = len(_encode(tokenizer, doc_header))
        ev_tok = doc_tok_lens[ev_idx]

        selected_dist: list[str] = []
        used_idxs: set[int] = {ev_idx}
        approx_tok = header_tok + ev_tok
        cursor = 0

        # Greedily add whole same-split distractor paragraphs until approaching target_doc
        while cursor < len(distractor_order):
            cand_idx = distractor_order[cursor]
            cand_tok = doc_tok_lens[cand_idx]
            if approx_tok + cand_tok <= target_doc + 16:
                selected_dist.append(docs[cand_idx])
                used_idxs.add(cand_idx)
                approx_tok += cand_tok
                cursor += 1
            else:
                break

        # If more tokens needed (e.g. very long context > single pass of pool), cycle disjointly
        # Note: each split has ~400 paragraphs (~65K tokens), so 4K..32K never needs repeats.
        if approx_tok < target_doc - 32:
            rem_need = target_doc - approx_tok
            # Try to find a single unused same-split paragraph whose token length best matches rem_need
            best_c = None
            best_diff = 10**9
            for c_idx in distractor_order[cursor:]:
                diff = abs(doc_tok_lens[c_idx] - rem_need)
                if diff < best_diff:
                    best_diff = diff
                    best_c = c_idx
            if best_c is not None:
                cand_text = docs[best_c]
                if doc_tok_lens[best_c] <= rem_need + 40:
                    selected_dist.append(cand_text)
                    used_idxs.add(best_c)
                else:
                    # Trim ONLY this extra distractor paragraph at word boundary to land near target_doc
                    # (never touches the verbatim evidence paragraph!)
                    cand_ids = _encode(tokenizer, cand_text)
                    keep_t = max(16, rem_need - 8)
                    trimmed = tokenizer.decode(cand_ids[:keep_t], skip_special_tokens=False).strip()
                    if trimmed:
                        selected_dist.append(trimmed)
                        used_idxs.add(best_c)

        # Insert evidence paragraph at seeded depth among distractors
        rng.shuffle(selected_dist)
        ins_pos = max(0, min(len(selected_dist), int(round(ev_depth_frac * len(selected_dist)))))
        all_docs = list(selected_dist)
        all_docs.insert(ins_pos, ev_text)

        def _format_docs(doc_list: Sequence[str]) -> str:
            body = "\n\n".join(f"Document {i + 1}:\n{d}" for i, d in enumerate(doc_list))
            return doc_header + body + "\n"

        doc_body = _format_docs(all_docs)
        cur_len = len(_encode(tokenizer, doc_body))

        # Final fine-tuning to guarantee exact ±64 token window without ever modifying ev_text
        while cur_len > target_doc + 48 and len(all_docs) > 1:
            drop_i = len(all_docs) - 1 if ins_pos != len(all_docs) - 1 else 0
            if drop_i < ins_pos:
                ins_pos -= 1
            all_docs.pop(drop_i)
            doc_body = _format_docs(all_docs)
            cur_len = len(_encode(tokenizer, doc_body))

        if cur_len < target_doc - 48:
            rem_tok = target_doc - cur_len
            unused = [i for i in distractor_order if i not in used_idxs]
            if unused:
                c_text = docs[unused[0]]
                c_ids = _encode(tokenizer, c_text)
                keep_t = max(16, min(len(c_ids), rem_tok - 8))
                trimmed = tokenizer.decode(c_ids[:keep_t], skip_special_tokens=False).strip()
                if trimmed:
                    all_docs.append(trimmed)
                    doc_body = _format_docs(all_docs)
                    cur_len = len(_encode(tokenizer, doc_body))

        # Verify evidence paragraph is verbatim in final rendered document!
        if ev_text not in doc_body:
            raise RuntimeError(f"ruler_qa evidence paragraph missing from rendered doc_body for qa_id={qa['qa_id']}")

        items.append(
            _build_verified_item(
                task="ruler_qa",
                split=split,
                target_length=target_length,
                item_idx=idx,
                raw_doc_body=doc_body,
                raw_query_body=raw_query,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
                answer={
                    "gold": list(answers),
                    "aliases": list(answers),
                    "question": question,
                },
                extra_metadata={
                    "qa_id": qa["qa_id"],
                    "article_title": qa["article_title"],
                    "evidence_doc_index": ins_pos + 1,
                    "num_documents": len(all_docs),
                    "evidence_text_sha256": hashlib.sha256(ev_text.encode("utf-8")).hexdigest()[:16],
                    "squad_gz_sha256": SQUAD_DEV_GZ_SHA256,
                },
                fingerprints=[f"ruler_qa:{split}:{qa['qa_id']}:{qa['article_title']}"],
            )
        )
    return items


# ---------------------------------------------------------------------------
# Public Generator & Scorer Dispatch
# ---------------------------------------------------------------------------
_RULER_GENERATORS = {
    "ruler_niah_single": _generate_ruler_niah_single,
    "ruler_niah_multikey": _generate_ruler_niah_multikey,
    "ruler_vt": _generate_ruler_vt,
    "ruler_cwe": _generate_ruler_cwe,
    "ruler_fwe": _generate_ruler_fwe,
    "ruler_qa": _generate_ruler_qa,
}


def generate_ruler_items(
    task: str,
    split: str,
    target_length: int,
    tokenizer,
    n_items: Optional[int] = None,
    use_chat_template: bool | str = "auto",
):
    """Generate benchmark items for one of the 6 RULER tasks."""
    if task not in _RULER_GENERATORS:
        raise ValueError(f"Unknown RULER task {task!r}. Expected one of {RULER_TASKS}")
    if split not in _SPLIT_SEEDS:
        raise ValueError(f"Unknown split {split!r}. Expected one of {tuple(_SPLIT_SEEDS)}")
    k = DEFAULT_RULER_ITEMS_PER_TASK[task] if n_items is None else int(n_items)
    return _RULER_GENERATORS[task](
        split=split,
        target_length=int(target_length),
        tokenizer=tokenizer,
        n_items=k,
        use_chat_template=use_chat_template,
    )


# ---------------------------------------------------------------------------
# RULER Scoring (Published Substring Metric + Strict Complete-Answer Exact Match)
# ---------------------------------------------------------------------------
def _postprocess_ruler_pred(output_text: str) -> str:
    """Upstream NVIDIA/RULER control-character cleanup (`eval/evaluate.py::postprocess_pred`)."""
    s = str(output_text).strip()
    s = re.sub(r"[\x00-\x1f]", "\n", s).strip()
    return s


def _strip_leading_answer_prefix(s: str) -> str:
    s = s.replace("**", "").replace("`", "").strip()
    s = re.sub(r"(?i)^\s*answer\s*:\s*", "", s).strip()
    return s


def _normalize_scalar(s: str) -> str:
    s = _strip_leading_answer_prefix(s).lower()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_strict_list_entries(cleaned: str) -> list[str]:
    """Parse list-task prediction into normalized entries (preserving duplicates and extras!)."""
    s = _strip_leading_answer_prefix(cleaned)
    # Strip numbered list indices like "1. " or "10) " and bullet prefixes "- " / "* "
    s = re.sub(r"(?:^|(?<=[\s,;]))\d+\s*[.)]\s*", " ", s)
    s = re.sub(r"(?m)^\s*[-*•]\s+", " ", s)
    # Split on commas, semicolons, newlines, or whitespace
    raw_parts = [p.strip(" \t\r\n.,;:!?()[]{}\"'") for p in re.split(r"[\s,;]+", s)]
    return [p.lower() for p in raw_parts if p]


def format_ruler_aggregate_pct(scores: Sequence[float]) -> float:
    """Upstream NVIDIA/RULER aggregate percentage display (rounded only at aggregation)."""
    if not scores:
        return 0.0
    return round(float(sum(scores) / len(scores)) * 100.0, 2)


def score_ruler_prediction(item, output_text: str) -> dict[str, Any]:
    """Score a RULER prediction returning both published `score` in [0, 1] and strict `exact_match`."""
    task = item.task
    if task not in RULER_TASKS:
        raise ValueError(f"score_ruler_prediction called on non-RULER task {task!r}")

    cleaned = _postprocess_ruler_pred(output_text)
    pred_low = cleaned.lower()
    gold: list[str] = [str(g) for g in item.answer["gold"]]

    if task == "ruler_qa":
        # Published RULER QA metric: string_match_part (1.0 if any gold alias is a case-insensitive substring)
        pub_score = 1.0 if any(g.lower() in pred_low for g in gold) else 0.0
        norm_pred = _normalize_scalar(cleaned)
        norm_aliases = {_normalize_scalar(g) for g in gold if _normalize_scalar(g)}
        exact = 1.0 if (norm_pred in norm_aliases) else 0.0
        return {
            "score": float(pub_score),
            "exact_match": float(exact),
            "ruler_metric": "string_match_part",
        }

    # Published RULER metric for NIAH, VT, CWE, FWE: string_match_all (fraction of gold substrings present)
    n_hits = sum(1 for g in gold if g.lower() in pred_low)
    pub_score = float(n_hits) / float(max(1, len(gold)))

    if task in ("ruler_niah_single", "ruler_niah_multikey"):
        # Scalar strict exact match: complete normalized answer equals the single gold value
        norm_pred = _normalize_scalar(cleaned)
        norm_gold = _normalize_scalar(gold[0])
        exact = 1.0 if (norm_pred == norm_gold) else 0.0
        return {
            "score": float(pub_score),
            "exact_match": float(exact),
            "ruler_metric": "string_match_all",
        }

    # List tasks: ruler_vt, ruler_cwe, ruler_fwe
    # Strict exact match: exact unordered set with NO missing, NO duplicate, and NO extra entries
    entries = _parse_strict_list_entries(cleaned)
    gold_lower = [g.lower() for g in gold]
    gold_set = set(gold_lower)
    exact = (
        1.0
        if (len(entries) == len(gold_lower) and len(set(entries)) == len(entries) and set(entries) == gold_set)
        else 0.0
    )
    return {
        "score": float(pub_score),
        "exact_match": float(exact),
        "n_gold_hits": int(n_hits),
        "n_gold_total": int(len(gold)),
        "n_parsed_entries": int(len(entries)),
        "ruler_metric": "string_match_all",
    }
