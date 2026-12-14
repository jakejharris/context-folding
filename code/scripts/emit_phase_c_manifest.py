#!/usr/bin/env python3
"""Emit immutable `results_v08_track1/PHASE_C_PROTOCOL_MANIFEST.json` (Review P0-12 / P0-14).

CRITICAL SCIENTIFIC INTEGRITY:
  Runs strictly CPU-only deterministic tokenization & SHA-256 hashing of `confirm_v08` items.
  NEVER loads model weights or runs ANY inference on `confirm_v08`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.analyze_phase_c import (
    CORE_M4C_TASKS,
    DEFAULT_N_BOOT,
    DEFAULT_PHASE_C_HYPOTHESES,
    FROZEN_BOOTSTRAP_SEED,
    FROZEN_CELL_SPECS,
    RULER_MACRO6_TASKS,
)
from benchmarks.tasks import compute_split_digest, generate_task_items
from src.config import STRICT_PHYSICAL_BYTE_METHODS

CORE5_TASKS = CORE_M4C_TASKS + ("long_ppl",)


def _git_info() -> dict[str, Any]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return {"branch": branch, "git_sha": sha, "working_tree_dirty": dirty}


def _digest_cell(tokenizer, tasks: tuple[str, ...], length: int, n_items: int) -> dict[str, Any]:
    all_items = []
    per_task: dict[str, dict[str, Any]] = {}
    for t in tasks:
        items = generate_task_items(
            task=t,
            split="confirm_v08",
            target_length=length,
            tokenizer=tokenizer,
            n_items=n_items,
            use_chat_template=True,
        )
        if len(items) != n_items:
            raise ValueError(f"Cardinality mismatch on {t} L={length}: {len(items)} != {n_items}")
        all_items.extend(items)
        lens = [it.actual_length for it in items]
        per_task[t] = {
            "n_items": len(items),
            "min_tokens": min(lens),
            "max_tokens": max(lens),
            "task_sha256": compute_split_digest(items),
        }
    return {
        "target_length": int(length),
        "n_items_per_task": int(n_items),
        "total_items": len(all_items),
        "split_sha256": compute_split_digest(all_items),
        "per_task": per_task,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results_v08_track1/PHASE_C_PROTOCOL_MANIFEST.json")
    p.add_argument("--n-items", type=int, default=128)
    p.add_argument(
        "--power-tiers",
        default="64,128",
        help="Comma-separated power tiers (N per task) whose exact confirm_v08 digests are frozen into the manifest",
    )
    args = p.parse_args()

    reg_path = ROOT / "benchmarks" / "data" / "confirm_v08" / "source_registry.json"
    reg_bytes = reg_path.read_bytes()
    source_registry = json.loads(reg_bytes.decode("utf-8"))
    source_registry_sha256 = hashlib.sha256(reg_bytes).hexdigest()
    if "haystack" not in source_registry.get("datasets", {}):
        raise ValueError("source_registry.json missing required portable 'haystack' dataset entry")

    qwen_name = "Qwen/Qwen2.5-3B-Instruct"
    smol_name = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    tok_qwen = AutoTokenizer.from_pretrained(qwen_name, local_files_only=True)
    tok_smol = AutoTokenizer.from_pretrained(smol_name, local_files_only=True)
    cfg_qwen = AutoConfig.from_pretrained(qwen_name, local_files_only=True)
    cfg_smol = AutoConfig.from_pretrained(smol_name, local_files_only=True)

    smol_max_pos = int(getattr(cfg_smol, "max_position_embeddings", 8192))
    qwen_max_pos = int(getattr(cfg_qwen, "max_position_embeddings", 32768))
    if smol_max_pos != 8192:
        raise ValueError(f"Unexpected SmolLM2 max_position_embeddings={smol_max_pos} != 8192")

    n = int(args.n_items)
    tiers = sorted({int(x.strip()) for x in str(args.power_tiers).split(",") if x.strip()} | {n})
    print(f"[manifest] Computing immutable confirm_v08 split_sha256 digests for power tiers {tiers} across Qwen2.5-3B & SmolLM2-1.7B...")

    digests_by_n: dict[str, dict[str, Any]] = {}
    for tier_n in tiers:
        qwen_cells_t = {
            "L4096_core5": _digest_cell(tok_qwen, CORE5_TASKS, 4096, tier_n),
            "L16384_core5": _digest_cell(tok_qwen, CORE5_TASKS, 16384, tier_n),
            "L16384_ruler6": _digest_cell(tok_qwen, RULER_MACRO6_TASKS, 16384, tier_n),
        }
        smol_cells_t = {
            "L4096_core5": _digest_cell(tok_smol, CORE5_TASKS, 4096, tier_n),
            "L4096_ruler6": _digest_cell(tok_smol, RULER_MACRO6_TASKS, 4096, tier_n),
            "L6144_core5": _digest_cell(tok_smol, CORE5_TASKS, 6144, tier_n),
        }
        # Verify SmolLM2 <= 8,192 in-range guard on EVERY generated SmolLM2 item in EVERY tier!
        for cname, cdata in smol_cells_t.items():
            for tname, tmeta in cdata["per_task"].items():
                if int(tmeta["max_tokens"]) + 128 > smol_max_pos:
                    raise ValueError(
                        f"SmolLM2 in-range guard violated on N={tier_n} {cname}/{tname}: "
                        f"max_tokens={tmeta['max_tokens']} + 128 > {smol_max_pos}"
                    )
        digests_by_n[str(tier_n)] = {
            qwen_name: qwen_cells_t,
            smol_name: smol_cells_t,
        }

    qwen_cells = digests_by_n[str(n)][qwen_name]
    smol_cells = digests_by_n[str(n)][smol_name]

    cell_specs = {
        ck: {
            "model": str(spec["model"]),
            "split": str(spec["split"]),
            "target_length": int(spec["target_length"]),
            "budget_pct": float(spec["budget_pct"]),
            "expected_n_per_task": n,
            "expected_n_docs": n,
        }
        for ck, spec in FROZEN_CELL_SPECS.items()
    }

    manifest: dict[str, Any] = {
        "schema": "phase_c_protocol_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": _git_info(),
        "scientific_integrity": {
            "confirm_v08_prior_model_evaluations": 0,
            "fail_closed_cardinality_enforced": True,
            "silent_truncation_forbidden": True,
            "identical_long_qa_excerpt_morphology": True,
            "item_fingerprint_complete_pairing_required": True,
            "source_registry_path": "benchmarks/data/confirm_v08/source_registry.json",
            "source_registry_sha256": source_registry_sha256,
            "portable_haystack_artifact": {
                "path": source_registry["datasets"]["haystack"]["path"],
                "gz_sha256": source_registry["datasets"]["haystack"]["gz_sha256"],
                "raw_sha256": source_registry["datasets"]["haystack"]["raw_sha256"],
                "n_haystack_paragraphs": source_registry["datasets"]["haystack"]["n_haystack_paragraphs"],
                "n_gsm8k_stories": source_registry["datasets"]["haystack"]["n_gsm8k_stories"],
            },
            "disjointness_summary": source_registry["disjointness_verification"],
            "corpus_capacities": {
                "long_qa_distinct_articles": source_registry["datasets"]["long_qa"]["n_items"],
                "ruler_qa_distinct_articles": source_registry["datasets"]["ruler_qa"]["n_items"],
                "long_ppl_independent_16k_docs": source_registry["datasets"]["long_ppl"]["n_docs"],
            },
        },
        "models_and_context_guards": {
            qwen_name: {
                "vocab_size": len(tok_qwen),
                "max_position_embeddings": qwen_max_pos,
                "approved_confirmatory_lengths": [4096, 16384],
            },
            smol_name: {
                "vocab_size": len(tok_smol),
                "max_position_embeddings": smol_max_pos,
                "in_range_guard": "All SmolLM2-1.7B confirmatory cells MUST satisfy target_length + max_new_tokens <= 8192 (zero unscaled RoPE extrapolation).",
                "approved_confirmatory_lengths": [4096, 6144],
            },
        },
        "cell_specs": cell_specs,
        "confirm_v08_split_digests": {
            qwen_name: qwen_cells,
            smol_name: smol_cells,
        },
        "confirm_v08_split_digests_by_n": digests_by_n,
        "strict_physical_byte_methods": list(STRICT_PHYSICAL_BYTE_METHODS),
        "primary_endpoint": {
            "name": "M4C",
            "formula": "0.25 * (s_niah_EM + mk_niah_overflow_EM + fwe_agg_F1 + long_qa_exact_containment)",
            "secondary_endpoints": [
                "Macro4-F1",
                "long_qa_token_f1",
                "per_task_scores",
                "overflow_subtypes (categorical_majority, evicted_fact)",
                "leave_one_task_out_M4C (all 4 drops)",
                "long_ppl_document_paired_mean_NLL",
                "RULER_macro6",
                "replay_coverage_and_invariants",
                "TTFT_decode_wall_and_peak_memory",
            ],
        },
        "statistical_protocol": {
            "analyzer_entrypoint": "benchmarks/analyze_phase_c.py",
            "bootstrap_resamples": DEFAULT_N_BOOT,
            "bootstrap_seed": FROZEN_BOOTSTRAP_SEED,
            "ci_level": 0.95,
            "paired_test": "exact 2^k sign-flip enumeration (k <= 18) else Monte Carlo 100,000 sign-flips",
            "binary_task_test": "exact two-sided McNemar test",
            "multiplicity_correction": "Holm-Bonferroni step-down across H1-H6 (familywise alpha = 0.05)",
            "missing_data_policy": "Fail closed (ValueError) on any missing item, duplicate item, or item_fingerprint mismatch",
        },
        "sample_sizes": {
            "confirmatory_n_per_task_verified_in_manifest": n,
            "verified_power_tiers": tiers,
            "available_independent_ceiling": {
                "synthetic_core_and_ruler_tasks": "unbounded (deterministic unique seeds)",
                "long_qa": source_registry["datasets"]["long_qa"]["n_items"],
                "ruler_qa": source_registry["datasets"]["ruler_qa"]["n_items"],
                "long_ppl": source_registry["datasets"]["long_ppl"]["n_docs"],
            },
        },
        "hypotheses": [
            {
                "id": h.hid,
                "description": h.description,
                "method_a": h.method_a,
                "method_b": h.method_b,
                "cell_key": h.cell_key,
                "endpoint": h.endpoint,
                "tasks": list(h.tasks),
            }
            for h in DEFAULT_PHASE_C_HYPOTHESES
        ],
        "phase_promotion_rule": {
            "provisional_default_arm": "cf2_c2c_countonly_realloc",
            "candidate_arm": "cf2_c2c_calibrated",
            "hypothesis_id": "H4",
            "promote_phase_only_if_all_hold": [
                "H4 clears Holm-Bonferroni adjusted two-sided superiority (p_holm < 0.05 and M4C_diff > 0)",
                "H4 M4C gain >= +2.0 pp (+0.020) meaningful service margin",
                "Zero critical QA containment regression (long_qa_diff >= -2.0 pp)",
                "Zero critical PPL regression (paired delta_nll <= +0.05 nats)",
                "Latency overhead remains within 2.0x of cf2_c2c_countonly_realloc under matched hardware",
            ],
            "note": "A nonsignificant H4 difference establishes neither equivalence nor noninferiority; CF-Count-Realloc remains the default equal-cap deployment system.",
        },
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[manifest] Wrote {out_path} ({out_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
