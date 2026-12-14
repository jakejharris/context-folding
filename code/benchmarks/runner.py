"""Modular, GPU-serialized CLI benchmark runner for the Context Folding study.

Supports:
  - Both `doc_then_query` and `single_pass` evaluation protocols.
  - All 8 long-context task families (`s_niah`, `mk_niah_dense`, `mk_niah_overflow`,
    `vt`, `tsu`, `fwe_agg`, `long_qa`, `long_ppl`).
  - Strictly matched byte budgets (`strict_byte_match=True`) via `src.config`.
  - Exclusive RTX 3060 serialization via `benchmarks.gpu_lock.GpuLock`.
  - CPU-only `--dry-run-tasks` mode to validate task generation, token lengths,
    and split digests even before GPU execution.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from benchmarks.gpu_lock import DEFAULT_LOCK_PATH, GpuLock, cleanup_cuda
from benchmarks.ruler import RULER_TASKS
from benchmarks.stats import (
    DEFAULT_N_BOOT,
    format_results_json,
    format_results_markdown,
    summarize_experiment,
)
from benchmarks.tasks import (
    ALL_TASKS,
    BenchmarkItem,
    compute_split_digest,
    generate_task_items,
    score_prediction,
)
from src.config import STRICT_PHYSICAL_BYTE_METHODS

logger = logging.getLogger("benchmarks.runner")


def compute_item_fingerprint(item: BenchmarkItem) -> str:
    """Deterministic SHA-256 fingerprint over item identity, exact token IDs, and gold answer."""
    payload = {
        "item_id": str(item.item_id),
        "task": str(item.task),
        "split": str(item.split),
        "target_length": int(item.target_length),
        "doc_ids": [int(x) for x in item.doc_ids],
        "query_ids": [int(x) for x in item.query_ids],
        "full_ids": [int(x) for x in item.full_ids],
        "answer": item.answer,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def expand_tasks(raw_tasks: Sequence[str] | str) -> list[str]:
    """Expand task selectors (`all`, `ruler`, or individual task names) identically for dry and live runs."""
    tokens = _parse_csv_list(raw_tasks)
    valid = set(ALL_TASKS) | set(RULER_TASKS)
    expanded: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok == "all":
            cand = list(ALL_TASKS)
        elif tok == "ruler":
            cand = list(RULER_TASKS)
        elif tok in valid:
            cand = [tok]
        else:
            raise ValueError(f"Unknown task {tok!r}. Expected 'all', 'ruler', or one of {ALL_TASKS + RULER_TASKS}")
        for name in cand:
            if name not in seen:
                seen.add(name)
                expanded.append(name)
    return expanded


def _parse_csv_list(raw: Sequence[str] | str) -> list[str]:
    if isinstance(raw, str):
        items = [raw]
    else:
        items = list(raw)
    out: list[str] = []
    for entry in items:
        for part in str(entry).split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def _try_import_src():
    """Gracefully import `FoldPolicyConfig`, `compute_memory_budget`, `ContextFoldingRunner`."""
    try:
        from src.config import FoldPolicyConfig, compute_memory_budget  # type: ignore
        from src.hf_patch import ContextFoldingRunner  # type: ignore

        return FoldPolicyConfig, compute_memory_budget, ContextFoldingRunner
    except Exception as exc:
        try:
            import src  # type: ignore

            return (
                getattr(src, "FoldPolicyConfig"),
                getattr(src, "compute_memory_budget"),
                getattr(src, "ContextFoldingRunner"),
            )
        except Exception:
            return None, None, exc


def resolve_geometry_for_length(
    method: str,
    target_length: int,
    budget_pct: float,
    n_sink: int,
    window: int,
    page_size: int,
    span_len: int,
    spans_per_page: int,
    sparse_cap_override: Optional[int],
) -> dict[str, Any]:
    """Compute fair, matched-budget geometry for `(method, target_length)`."""
    if method == "full_kv":
        return {
            "n_sink": n_sink,
            "window": target_length,
            "page_size": page_size,
            "span_len": span_len,
            "spans_per_page": spans_per_page,
            "sparse_cap": 0,
            "target_budget_tokens": target_length,
        }

    target_budget = max(n_sink + page_size + span_len, int(round(target_length * (budget_pct / 100.0))))

    if method in ("streaming_llm", "streaming_rerotated"):
        # Fair non-strawman StreamingLLM: gets the ENTIRE token budget as sinks + local window!
        eff_window = max(page_size, target_budget - n_sink)
        return {
            "n_sink": n_sink,
            "window": eff_window,
            "page_size": page_size,
            "span_len": span_len,
            "spans_per_page": 0,
            "sparse_cap": 0,
            "target_budget_tokens": target_budget,
        }

    if method == "fold_only":
        eff_window = min(window, max(page_size, ((target_budget - n_sink) // page_size) * page_size))
        return {
            "n_sink": n_sink,
            "window": eff_window,
            "page_size": page_size,
            "span_len": span_len,
            "spans_per_page": 0,
            "sparse_cap": 0,
            "target_budget_tokens": target_budget,
        }

    # Sparse / Hybrid / Eviction arms: reserve W_local (clamped so sparse gets >= 25% of budget)
    max_window_for_budget = max(page_size, (((target_budget - n_sink) * 3 // 4) // page_size) * page_size)
    eff_window = min(window, max_window_for_budget)
    if eff_window < page_size:
        eff_window = page_size

    if sparse_cap_override is not None:
        eff_sparse = int(sparse_cap_override)
    else:
        raw_sp = max(span_len, target_budget - n_sink - eff_window)
        eff_sparse = max(span_len, (raw_sp // span_len) * span_len)

    return {
        "n_sink": n_sink,
        "window": eff_window,
        "page_size": page_size,
        "span_len": span_len,
        "spans_per_page": spans_per_page,
        "sparse_cap": eff_sparse,
        "target_budget_tokens": target_budget,
        "target_length": int(target_length),
    }


def build_policy_config(
    FoldPolicyConfig_cls,
    method: str,
    geom: dict[str, Any],
    args: argparse.Namespace,
):
    """Instantiate `FoldPolicyConfig` safely filtering optional fields via `dataclasses.fields`."""
    kwargs: dict[str, Any] = {
        "method": method,
        "n_sink": geom["n_sink"],
        "window": geom["window"],
        "page_size": geom["page_size"],
        # Keep geom["span_len"] for token_topk_surprise because src/config.py uses
        # spans_per_page * span_len as keep_per_page while forcing effective_span_len=1.
        "span_len": geom["span_len"],
        "spans_per_page": geom["spans_per_page"],
        "sparse_cap": geom["sparse_cap"],
        "strict_byte_match": bool(args.strict_byte_match),
        "target_budget_tokens": geom["target_budget_tokens"],
        "use_global_sigma_ref": bool(args.use_global_sigma_ref),
        "use_causal_envelope": bool(args.use_causal_envelope),
        "use_asymmetric_kernel": bool(args.use_asymmetric_kernel),
        "use_page_stitch": bool(args.use_page_stitch),
        "span_selector": str(args.span_selector),
        "atomic_compaction": bool(args.atomic_compaction),
        "age_slope": float(args.age_slope),
        "alpha": float(args.alpha),
        "beta": float(args.beta),
        "gamma_fold": 0.0 if method == "sparse_only" else float(args.gamma_fold),
        "kappa_tail": float(args.kappa_tail),
        "sharp_gate": float(args.sharp_gate),
        "n_lse_cap": args.n_lse_cap,
        "state_dtype": str(args.state_dtype),
        "novel_variant": str(args.novel_variant),
        "boltz_num_prototypes": int(args.boltz_num_prototypes),
        "boltz_proto_fraction": float(args.boltz_proto_fraction),
        "boltz_kv_dtype": str(args.boltz_kv_dtype),
        "head_selection_mode": str(args.head_selection_mode),
        "consensus_surprisal_weight": float(args.consensus_surprisal_weight),
        "surprise_scorer": str(args.surprise_scorer),
        "snapkv_pool_type": getattr(args, "snapkv_pool_type", None),
        "snapkv_pool_kernel": getattr(args, "snapkv_pool_kernel", None),
        "quest_skip_first_k_layers": getattr(args, "quest_skip_first_k_layers", None),
        "v2_use_op_ward": getattr(args, "v2_use_op_ward", None),
        "v2_surprisal_mode": getattr(args, "v2_surprisal_mode", None),
        "v2_protect_layer0_bf16": getattr(args, "v2_protect_layer0_bf16", None),
        "v2_window_hot": getattr(args, "v2_window_hot", None),
        "v2_replay_max_pages": getattr(args, "v2_replay_max_pages", None),
        "v2_replay_warmup": getattr(args, "v2_replay_warmup", None),
        "cf2_tape_tokens": getattr(args, "cf2_tape_tokens", None),
        "cf2_window_tokens": getattr(args, "cf2_window_tokens", None),
        "cf2_page_reserve_tokens": getattr(args, "cf2_page_reserve_tokens", None),
        "cf2_num_protos": getattr(args, "cf2_num_protos", None),
        "cf2_dynamic_n_coh": getattr(args, "cf2_dynamic_n_coh", None),
        "turboquant_mse_bits": getattr(args, "turboquant_mse_bits", 2),
        "turboquant_overflow": (
            "fifo" if method in ("turboquant_fifo", "turboquant_l0_bf16_fifo") else getattr(args, "turboquant_overflow", "error")
        ),
        "turboquant_seed": getattr(args, "turboquant_seed", 20261210),
        "am_profile": getattr(args, "am_profile", "repeat_box_v3"),
        "am_ref_source": getattr(args, "am_ref_source", None),
        "am_mass_shift": getattr(args, "am_mass_shift", None),
        "am_prefix_tokens": int(geom.get("am_prefix_tokens", 0)),
        "am_live_tail_window": getattr(args, "am_live_tail_window", 160),
        "am_max_doc_tokens": max(4160, int(geom.get("target_length", 4096) or 4096) + 64),
        "am_fit_tile_size": getattr(args, "am_fit_tile_size", 512),
    }
    if method in ("quest_fixed_block", "fixed_grid_ablation"):
        kwargs["span_selector"] = "fixed_grid"
        kwargs["use_page_stitch"] = False
    if method in (
        "cf2_q4_unified",
        "cf2_q4_ward_heavy",
        "cf2_int8_pure_ward",
        "cf2_c2a_elastic",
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
        "h2o_q4_replay",
    ):
        # Ensure uint24 TokenTape covers max(4096, context_len) cleanly across 4K..32K
        ctx_len = int(geom.get("target_length", 0) or 0)
        base_tape = int(kwargs.get("cf2_tape_tokens") or 4096)
        kwargs["cf2_tape_tokens"] = max(4096, base_tape, ctx_len)
        if method in (
            "cf2_c2a_elastic",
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
        ):
            kwargs["alpha"] = 1.0
        if method in (
            "cf2_c2a_elastic",
            "cf2_c2b_unified",
            "cf2_c2c_calibrated",
            "cf2_c2c_surp",
            "cf2_c2c_logn_only",
            "cf2_c2c_countonly",
            "cf2_c2c_countonly_realloc",
            "cf3_count_witness_l0",
            "cf3_count_witness_l0_value",
            "cf2_replay_only",
            "h2o_q4_replay",
        ) and ctx_len > 0:
            kwargs["cf2_max_seq_len"] = max(4096, ctx_len)

    # Gracefully pass only fields supported by the currently landed FoldPolicyConfig
    valid_fields = {f.name for f in dataclasses.fields(FoldPolicyConfig_cls)}
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields and v is not None}
    # Preserve explicit None for optional fields like n_lse_cap if supported
    if "n_lse_cap" in valid_fields:
        filtered["n_lse_cap"] = args.n_lse_cap
    return FoldPolicyConfig_cls(**filtered)


def resolve_live_memory_accounting(
    method: str,
    actual_length: int,
    out: dict[str, Any],
    budget_info: dict[str, Any],
    num_layers: int,
) -> dict[str, Any]:
    """Separate live retained storage bytes from active read bytes and peak prefill KV bytes.

    Guarantees:
    - `full_kv` NEVER reports 0 retained or active-read bytes.
    - `quest_query_aware` NEVER reports its 12.5% active-read bytes as retained O(L) storage.
    - `snapkv_pooled` records peak_prefill_kv_bytes alongside post-compression retained bytes.
    """
    full_kv_bytes = int(actual_length) * int(budget_info["bytes_per_kv_token"]) * int(num_layers)
    budget_bytes = int(budget_info.get("total_retained_bytes", 0))

    raw_live_retained = int(out.get("live_retained_bytes") or 0)
    live_retained = raw_live_retained
    active_read = int(out.get("active_read_bytes") or 0)
    peak_prefill = int(out.get("peak_prefill_kv_bytes") or 0)
    legacy_ret = int(out.get("retained_budget_bytes") or 0)

    if method == "full_kv":
        if live_retained <= 0:
            live_retained = full_kv_bytes
        if active_read <= 0:
            active_read = full_kv_bytes
        if peak_prefill <= 0:
            peak_prefill = full_kv_bytes
    elif method == "quest_query_aware":
        # O(L) buffered KV storage + sparse active-read budget
        if live_retained <= 0:
            live_retained = full_kv_bytes
        if active_read <= 0:
            active_read = legacy_ret if legacy_ret > 0 else budget_bytes
        if peak_prefill <= 0:
            peak_prefill = full_kv_bytes
    elif method in ("snapkv_pooled", "snapkv_maxpool5"):
        # O(L) prefill peak, compressed to O(budget) post-document
        if live_retained <= 0:
            live_retained = legacy_ret if legacy_ret > 0 else budget_bytes
        if active_read <= 0:
            active_read = live_retained
        if peak_prefill <= 0:
            peak_prefill = full_kv_bytes
    elif method in STRICT_PHYSICAL_BYTE_METHODS:
        # Fail closed: require positive measurements and live == unique <= runtime_ledger == exported_ledger <= target!
        if raw_live_retained <= 0:
            raise RuntimeError(
                f"Strict runtime byte measurement missing for {method}: live_retained_bytes={raw_live_retained}"
            )
        diag = out.get("diagnostics", {})
        if not isinstance(diag, dict) or diag.get("budget_satisfied") is not True:
            raise RuntimeError(
                f"Strict runtime budget check failed for {method}: diagnostics.budget_satisfied={diag.get('budget_satisfied') if isinstance(diag, dict) else None}"
            )
        unique_b = int(diag.get("live_unique_storage_bytes") or 0)
        runtime_ledger = int(diag.get("ledger_budget_bytes") or 0)
        exported_ledger = int(budget_info.get("total_retained_bytes") or 0)
        target_b = budget_info.get("target_budget_bytes")
        if unique_b <= 0 or runtime_ledger <= 0 or exported_ledger <= 0 or target_b is None or int(target_b) <= 0:
            raise RuntimeError(
                f"Strict runtime byte export missing positive fields for {method}: "
                f"live={raw_live_retained}, unique={unique_b}, runtime_ledger={runtime_ledger}, "
                f"exported_ledger={exported_ledger}, target={target_b}"
            )
        if runtime_ledger != exported_ledger:
            raise RuntimeError(
                f"Strict runtime ledger mismatch for {method}: runtime_ledger={runtime_ledger} != exported_ledger={exported_ledger}"
            )
        if unique_b != raw_live_retained:
            raise RuntimeError(
                f"Strict runtime physical byte mismatch for {method}: live={raw_live_retained} != unique={unique_b}"
            )
        if raw_live_retained > runtime_ledger or runtime_ledger > int(target_b):
            raise RuntimeError(
                f"Strict runtime budget chain violated for {method}: "
                f"live={raw_live_retained}, unique={unique_b}, ledger={runtime_ledger}, target={int(target_b)}"
            )
        if active_read <= 0:
            active_read = live_retained
        if peak_prefill <= 0:
            peak_prefill = live_retained
    else:
        if live_retained <= 0:
            live_retained = legacy_ret if legacy_ret > 0 else budget_bytes
        if active_read <= 0:
            active_read = live_retained
        if peak_prefill <= 0:
            peak_prefill = live_retained

    diag_d = out.get("diagnostics") if isinstance(out.get("diagnostics"), dict) else {}
    router_static_b = int(diag_d.get("router_static_bytes", 0) or 0)
    return {
        "retained_budget_bytes": live_retained,
        "live_retained_bytes": live_retained,
        "kv_and_tape_retained_bytes": live_retained,
        "router_static_bytes": router_static_b,
        "kv_tape_plus_router_bytes": live_retained + router_static_b,
        "live_retained_bytes_measured": bool(raw_live_retained > 0),
        "active_read_bytes": active_read,
        "peak_prefill_kv_bytes": peak_prefill,
    }


def _get_model_kv_geometry(model) -> tuple[int, int, int]:
    cfg = model.config
    num_layers = int(getattr(cfg, "num_hidden_layers")) * int(getattr(cfg, "num_loops", 1))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads")))
    head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "hidden_size") // getattr(cfg, "num_attention_heads")))
    return num_layers, num_kv_heads, head_dim


def _resolve_local_files_only(allow_download: bool = False) -> bool:
    import os

    if os.environ.get("HF_HUB_OFFLINE", "0") == "1":
        return True
    if allow_download or os.environ.get("CFOLD_ALLOW_HF_DOWNLOAD", "0") == "1":
        return False
    return True


def effective_max_new_tokens_for_task(task: str, base_max_new_tokens: int) -> int:
    """Resolve exact per-task decode allowance used during generation."""
    if task == "long_ppl":
        return 0
    task_max_toks = int(base_max_new_tokens)
    if task == "mk_niah_dense":
        task_max_toks = max(task_max_toks, 144)
    elif task == "ruler_cwe":
        task_max_toks = max(task_max_toks, 120)
    elif task == "vt":
        task_max_toks = max(task_max_toks, 96)
    elif task in ("ruler_vt", "ruler_fwe"):
        task_max_toks = max(task_max_toks, 48)
    elif task == "ruler_qa":
        task_max_toks = min(task_max_toks, 48)
    elif task in ("s_niah", "mk_niah_overflow", "fwe_agg", "ruler_niah_single", "ruler_niah_multikey"):
        task_max_toks = min(task_max_toks, 36)
    return task_max_toks


def resolve_max_position_embeddings(model_name: str, model_config: Any = None) -> Optional[int]:
    """Return effective in-range context ceiling (with explicit 8,192 cap for SmolLM2)."""
    raw = getattr(model_config, "max_position_embeddings", None) if model_config is not None else None
    max_pos: Optional[int] = int(raw) if (raw is not None and int(raw) > 0) else None
    if "smollm2" in str(model_name).lower():
        max_pos = min(max_pos, 8192) if max_pos is not None else 8192
    return max_pos


def validate_items_context_limit(
    items_by_cell: dict[tuple[int, str], Sequence[BenchmarkItem]],
    *,
    model_name: str,
    max_position_embeddings: Optional[int],
    base_max_new_tokens: int,
    allow_context_extrapolation: bool = False,
) -> Optional[int]:
    """Fail-closed runtime context guard (Review P1-2).

    Rejects any item where `len(item.full_ids) + effective_max_new_tokens > max_position_embeddings`
    unless `allow_context_extrapolation=True`.
    """
    eff_cap = max_position_embeddings
    if "smollm2" in str(model_name).lower():
        eff_cap = min(int(eff_cap), 8192) if eff_cap is not None else 8192
    if eff_cap is None or allow_context_extrapolation:
        return eff_cap

    for (length, task), items in items_by_cell.items():
        eff_new = effective_max_new_tokens_for_task(task, base_max_new_tokens)
        for item in items:
            total_pos = len(item.full_ids) + eff_new
            if total_pos > eff_cap:
                raise ValueError(
                    f"Runtime context limit exceeded for model={model_name!r} task={task!r} L={length} "
                    f"item={item.item_id!r}: len(full_ids)={len(item.full_ids)} + "
                    f"effective_max_new_tokens={eff_new} = {total_pos} > max_position_embeddings={eff_cap} "
                    f"(pass --allow-context-extrapolation to override)"
                )
    return eff_cap


def verify_items_against_manifest(
    manifest_path: str | Path,
    *,
    model_name: str,
    split: str,
    items_by_cell: dict[tuple[int, str], Sequence[BenchmarkItem]],
) -> dict[str, Any]:
    """Pre-inference digest guard verifying exact `task_sha256` against a frozen protocol manifest (Review P0-3)."""
    if split != "confirm_v08":
        raise ValueError(f"--verify-manifest requires split='confirm_v08', got split={split!r}")
    m_path = Path(manifest_path)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    by_n = manifest.get("confirm_v08_split_digests_by_n", {})
    default_digests = manifest.get("confirm_v08_split_digests", {})

    verified: dict[str, dict[str, Any]] = {}
    for (length, task), items in items_by_cell.items():
        n_items = len(items)
        # Prefer exact power-tier table `confirm_v08_split_digests_by_n[str(n_items)]`, else default digests table
        model_cells: dict[str, Any] = {}
        tier_entry = by_n.get(str(n_items)) if isinstance(by_n, dict) else None
        if isinstance(tier_entry, dict) and model_name in tier_entry:
            model_cells = tier_entry[model_name]
        elif model_name in default_digests:
            model_cells = default_digests[model_name]
        else:
            raise ValueError(
                f"Manifest {m_path} has no confirm_v08_split_digests for model={model_name!r} (N={n_items})"
            )

        matched_meta: Optional[dict[str, Any]] = None
        for cname, cdata in model_cells.items():
            if int(cdata.get("target_length", -1)) != int(length):
                continue
            if int(cdata.get("n_items_per_task", -1)) != int(n_items):
                continue
            per_task = cdata.get("per_task", {})
            if task in per_task:
                matched_meta = per_task[task]
                break

        if matched_meta is None:
            raise ValueError(
                f"Manifest {m_path} contains no frozen digest for model={model_name!r} "
                f"L={length} task={task!r} N={n_items}"
            )
        expected_n = int(matched_meta["n_items"])
        expected_sha = str(matched_meta["task_sha256"])
        actual_sha = compute_split_digest(items)
        if n_items != expected_n:
            raise ValueError(
                f"Manifest cardinality mismatch for model={model_name!r} L={length} task={task!r}: "
                f"got {n_items} != expected {expected_n}"
            )
        if actual_sha != expected_sha:
            raise ValueError(
                f"Manifest task_sha256 mismatch for model={model_name!r} L={length} task={task!r} N={n_items}: "
                f"actual={actual_sha} != expected={expected_sha}"
            )
        verified[f"L{length}:{task}"] = {
            "n_items": n_items,
            "task_sha256": actual_sha,
        }
    return {
        "manifest_path": str(m_path),
        "verified_tasks": verified,
    }


def run_dry_tasks(
    model_name: str,
    split: str,
    tasks: Sequence[str],
    lengths: Sequence[int],
    max_items: Optional[int],
    out_path: Optional[Path],
    chat_template: str = "auto",
    allow_download: bool = False,
    verify_manifest: Optional[str | Path] = None,
    base_max_new_tokens: int = 64,
    allow_context_extrapolation: bool = False,
) -> dict[str, Any]:
    """CPU-only dry run validating task generation, token lengths, and SHA-256 split digest."""
    from transformers import AutoConfig, AutoTokenizer

    local_only = _resolve_local_files_only(allow_download)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only, trust_remote_code=True)
    try:
        model_cfg = AutoConfig.from_pretrained(model_name, local_files_only=local_only, trust_remote_code=True)
    except Exception:
        model_cfg = None
    max_pos = resolve_max_position_embeddings(model_name, model_cfg)
    all_items: list[BenchmarkItem] = []
    items_by_cell: dict[tuple[int, str], list[BenchmarkItem]] = {}
    manifest: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for length in lengths:
        for task in tasks:
            items = generate_task_items(
                task=task,
                split=split,
                target_length=length,
                tokenizer=tokenizer,
                n_items=max_items,
                use_chat_template=chat_template,
            )
            if split == "confirm_v08" and max_items is not None and len(items) != int(max_items):
                raise ValueError(
                    f"Fail-closed confirm_v08 cardinality violation for task={task} L={length}: "
                    f"generated {len(items)} != requested {max_items}"
                )
            items_by_cell[(length, task)] = items
            all_items.extend(items)
            lens = [it.actual_length for it in items]
            manifest.append(
                {
                    "task": task,
                    "target_length": length,
                    "n_items": len(items),
                    "min_len": min(lens) if lens else 0,
                    "max_len": max(lens) if lens else 0,
                    "max_abs_err": max((abs(x - length) for x in lens), default=0),
                    "sample_item_id": items[0].item_id if items else None,
                    "task_sha256": compute_split_digest(items),
                }
            )
    validate_items_context_limit(
        items_by_cell,
        model_name=model_name,
        max_position_embeddings=max_pos,
        base_max_new_tokens=base_max_new_tokens,
        allow_context_extrapolation=allow_context_extrapolation,
    )
    manifest_check: Optional[dict[str, Any]] = None
    if verify_manifest is not None:
        manifest_check = verify_items_against_manifest(
            verify_manifest,
            model_name=model_name,
            split=split,
            items_by_cell=items_by_cell,
        )
    elapsed = time.perf_counter() - t0
    digest = compute_split_digest(all_items)

    payload = {
        "mode": "dry_run_tasks",
        "model": model_name,
        "split": split,
        "tasks": list(tasks),
        "lengths": list(lengths),
        "total_items": len(all_items),
        "split_digest": digest,
        "max_position_embeddings": max_pos,
        "manifest_verified": manifest_check,
        "wall_sec": round(elapsed, 3),
        "manifest": manifest,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute either `--dry-run-tasks` (CPU) or full serialized RTX 3060 evaluation."""
    tasks = expand_tasks(args.tasks)
    if any(t in RULER_TASKS for t in tasks) and args.protocol != "doc_then_query":
        raise ValueError(
            f"RULER tasks require --protocol doc_then_query (got --protocol {args.protocol!r})"
        )
    lengths = [int(x) for x in _parse_csv_list(args.lengths)]
    methods = _parse_csv_list(args.methods)
    if "attention_matching" in methods:
        if args.protocol != "doc_then_query":
            raise ValueError(
                f"attention_matching requires --protocol doc_then_query (got --protocol {args.protocol!r})"
            )
        if "long_ppl" in tasks:
            raise ValueError("attention_matching does not support streaming perplexity task 'long_ppl'")
    out_path = Path(args.out) if args.out else None

    if args.dry_run_tasks:
        res = run_dry_tasks(
            model_name=args.model,
            split=args.split,
            tasks=tasks,
            lengths=lengths,
            max_items=args.max_items,
            out_path=out_path,
            chat_template=args.chat_template,
            allow_download=bool(getattr(args, "allow_download", False)),
            verify_manifest=getattr(args, "verify_manifest", None),
            base_max_new_tokens=int(args.max_new_tokens),
            allow_context_extrapolation=bool(getattr(args, "allow_context_extrapolation", False)),
        )
        print(json.dumps(res, indent=2))
        return res

    FoldPolicyConfig_cls, compute_memory_budget_fn, ContextFoldingRunner_or_err = _try_import_src()
    if FoldPolicyConfig_cls is None:
        raise RuntimeError(
            f"Cannot run live GPU evaluation because `src/` (`FoldPolicyConfig`, `compute_memory_budget`, "
            f"`ContextFoldingRunner`) is not importable yet: {ContextFoldingRunner_or_err}. "
            f"Use `--dry-run-tasks` for CPU-only benchmark verification."
        )
    ContextFoldingRunner_cls = ContextFoldingRunner_or_err

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    # Pre-generate all tasks on CPU BEFORE acquiring the GPU lock!
    local_only = _resolve_local_files_only(bool(getattr(args, "allow_download", False)))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only, trust_remote_code=True)
    try:
        pre_model_cfg = AutoConfig.from_pretrained(args.model, local_files_only=local_only, trust_remote_code=True)
    except Exception:
        pre_model_cfg = None
    items_by_cell: dict[tuple[int, str], list[BenchmarkItem]] = {}
    all_items: list[BenchmarkItem] = []
    for length in lengths:
        for task in tasks:
            items = generate_task_items(
                task=task,
                split=args.split,
                target_length=length,
                tokenizer=tokenizer,
                n_items=args.max_items,
                use_chat_template=args.chat_template,
            )
            if args.split == "confirm_v08" and args.max_items is not None and len(items) != int(args.max_items):
                raise ValueError(
                    f"Fail-closed confirm_v08 cardinality violation for task={task} L={length}: "
                    f"generated {len(items)} != requested {args.max_items}"
                )
            items_by_cell[(length, task)] = items
            all_items.extend(items)
    split_digest = compute_split_digest(all_items)

    # Pre-inference fail-closed guards (BEFORE loading model weights or touching GPU!):
    # 1. Runtime context-length guard (e.g. SmolLM2 <= 8,192 including effective_max_new_tokens).
    validate_items_context_limit(
        items_by_cell,
        model_name=args.model,
        max_position_embeddings=resolve_max_position_embeddings(args.model, pre_model_cfg),
        base_max_new_tokens=int(args.max_new_tokens),
        allow_context_extrapolation=bool(getattr(args, "allow_context_extrapolation", False)),
    )
    # 2. Pre-inference manifest task_sha256 digest guard (whenever --verify-manifest is passed).
    manifest_verified: Optional[dict[str, Any]] = None
    if getattr(args, "verify_manifest", None) is not None:
        manifest_verified = verify_items_against_manifest(
            args.verify_manifest,
            model_name=args.model,
            split=args.split,
            items_by_cell=items_by_cell,
        )

    records: list[dict[str, Any]] = []
    budget_ledger: dict[str, Any] = {}
    stop_ids = None  # Delegate to ContextFoldingRunner._default_stop_ids (tokenizer + generation_config EOS IDs)
    device_name = "cpu"

    with GpuLock(lock_path=args.lock_path, label=f"bench:{Path(args.model).name}:{args.split}") as gpu_metrics:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            local_files_only=local_only,
            trust_remote_code=True,
        ).to("cuda")
        model.eval()
        # Re-verify against loaded model.config.max_position_embeddings before any forward!
        validate_items_context_limit(
            items_by_cell,
            model_name=args.model,
            max_position_embeddings=resolve_max_position_embeddings(args.model, model.config),
            base_max_new_tokens=int(args.max_new_tokens),
            allow_context_extrapolation=bool(getattr(args, "allow_context_extrapolation", False)),
        )
        device_name = (
            str(torch.cuda.get_device_name(model.device))
            if torch.cuda.is_available() and model.device.type == "cuda"
            else str(model.device)
        )
        num_layers, num_kv_heads, head_dim = _get_model_kv_geometry(model)

        try:
            for length in lengths:
                for method in methods:
                    geom = resolve_geometry_for_length(
                        method=method,
                        target_length=length,
                        budget_pct=float(args.budget_pct),
                        n_sink=int(args.n_sink),
                        window=int(args.window),
                        page_size=int(args.page_size),
                        span_len=int(args.span_len),
                        spans_per_page=int(args.spans_per_page),
                        sparse_cap_override=args.sparse_cap,
                    )
                    if method == "attention_matching":
                        am_prof = getattr(args, "am_profile", "repeat_box_v3")
                        if am_prof == "repeat_box_v3":
                            from src.hf_patch import resolve_am_chat_prefix_and_repeat

                            pref_ids, _ = resolve_am_chat_prefix_and_repeat(tokenizer, args.chat_template)
                            geom["am_prefix_tokens"] = len(pref_ids)
                        else:
                            geom["am_prefix_tokens"] = 0
                    policy_cfg = build_policy_config(FoldPolicyConfig_cls, method, geom, args)
                    budget_info = compute_memory_budget_fn(
                        policy_cfg,
                        num_layers=num_layers,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        kv_dtype_bytes=2,
                        hidden_size=int(getattr(model.config, "hidden_size", 0)) or None,
                        num_q_heads=int(getattr(model.config, "num_attention_heads", num_kv_heads)),
                    )
                    if args.method_label and len(methods) == 1:
                        method_label = args.method_label
                    elif method == "turboquant" and getattr(policy_cfg, "turboquant_overflow", "error") == "fifo":
                        method_label = "turboquant_fifo"
                    elif method == "turboquant_l0_bf16" and getattr(policy_cfg, "turboquant_overflow", "error") == "fifo":
                        method_label = "turboquant_l0_bf16_fifo"
                    else:
                        method_label = method
                    budget_ledger[f"L{length}:{method_label}"] = {
                        "method": method,
                        "method_label": method_label,
                        "model": args.model,
                        "budget_pct": float(args.budget_pct),
                        "chunk_size": int(args.chunk_size),
                        "geometry": geom,
                        "memory_budget": budget_info,
                    }

                    runner = ContextFoldingRunner_cls(model, tokenizer, policy_cfg)

                    # One short untimed warmup pass to eliminate cold cuBLAS/JIT skew
                    with torch.inference_mode():
                        dummy_id = int(tokenizer.eos_token_id or 1)
                        if method == "attention_matching":
                            warm_doc = torch.full((1, 64), dummy_id, dtype=torch.long, device=model.device)
                            warm_q = torch.full((1, 8), dummy_id, dtype=torch.long, device=model.device)
                            runner.prefill_doc_then_query(warm_doc, warm_q, max_new_tokens=1, chunk_size=64)
                        else:
                            warm_len = min(128, int(budget_info.get("turboquant_capacity", 128)))
                            warmup_ids = torch.full((1, max(1, warm_len)), dummy_id, dtype=torch.long, device=model.device)
                            runner.generate_from_ids(warmup_ids, max_new_tokens=1, chunk_size=min(128, max(1, warm_len)))
                        runner.reset_cache()

                    for task in tasks:
                        cell_items = items_by_cell[(length, task)]
                        for item in cell_items:
                            runner.reset_cache()
                            t_item = time.perf_counter()
                            with torch.inference_mode():
                                if task == "long_ppl":
                                    inp = torch.tensor([item.full_ids], dtype=torch.long, device=model.device)
                                    eval_start = int(item.metadata["eval_start"])
                                    out = runner.evaluate_perplexity(
                                        inp,
                                        eval_start=eval_start,
                                        chunk_size=int(args.ppl_chunk_size),
                                    )
                                    wall = time.perf_counter() - t_item
                                    mem = resolve_live_memory_accounting(
                                        method, item.actual_length, out, budget_info, num_layers
                                    )
                                    records.append(
                                        {
                                            "item_id": item.item_id,
                                            "item_fingerprint": compute_item_fingerprint(item),
                                            "task": task,
                                            "split": args.split,
                                            "target_length": length,
                                            "actual_length": item.actual_length,
                                            "method": method_label,
                                            "base_method": method,
                                            "model": args.model,
                                            "budget_pct": float(args.budget_pct),
                                            "device_name": device_name,
                                            "protocol": args.protocol,
                                            "ppl": float(out["ppl"]),
                                            "mean_nll": float(out["mean_nll"]),
                                            "token_nlls": [round(float(x), 5) for x in out.get("token_nlls", [])],
                                            "num_eval_tokens": int(out["num_eval_tokens"]),
                                            **mem,
                                            "peak_vram_bytes": int(out.get("peak_vram_bytes", 0)),
                                            "ttft_sec": 0.0,
                                            "wall_sec": float(out.get("wall_sec", wall)),
                                            "diagnostics": out.get("diagnostics", {}),
                                        }
                                    )
                                else:
                                    task_max_toks = effective_max_new_tokens_for_task(task, int(args.max_new_tokens))
                                    if args.protocol == "doc_then_query":
                                        d_ids = torch.tensor([item.doc_ids], dtype=torch.long, device=model.device)
                                        q_ids = torch.tensor([item.query_ids], dtype=torch.long, device=model.device)
                                        out = runner.prefill_doc_then_query(
                                            d_ids,
                                            q_ids,
                                            max_new_tokens=task_max_toks,
                                            chunk_size=int(args.chunk_size),
                                            stop_token_ids=stop_ids,
                                        )
                                    else:
                                        f_ids = torch.tensor([item.full_ids], dtype=torch.long, device=model.device)
                                        out = runner.generate_from_ids(
                                            f_ids,
                                            max_new_tokens=task_max_toks,
                                            chunk_size=int(args.chunk_size),
                                            stop_token_ids=stop_ids,
                                        )
                                    wall = time.perf_counter() - t_item
                                    scored = score_prediction(item, str(out["output_text"]))
                                    mem = resolve_live_memory_accounting(
                                        method, item.actual_length, out, budget_info, num_layers
                                    )
                                    rec = {
                                        "item_id": item.item_id,
                                        "item_fingerprint": compute_item_fingerprint(item),
                                        "task": task,
                                        "split": args.split,
                                        "target_length": length,
                                        "actual_length": item.actual_length,
                                        "method": method_label,
                                        "base_method": method,
                                        "model": args.model,
                                        "budget_pct": float(args.budget_pct),
                                        "device_name": device_name,
                                        "turboquant_mse_bits": int(args.turboquant_mse_bits),
                                        "turboquant_overflow": (
                                            "fifo"
                                            if method in ("turboquant_fifo", "turboquant_l0_bf16_fifo")
                                            else str(args.turboquant_overflow)
                                        ),
                                        "am_profile": str(getattr(policy_cfg, "am_profile", "")) if method == "attention_matching" else "",
                                        "am_ref_source": str(getattr(policy_cfg, "am_ref_source", "")) if method == "attention_matching" else "",
                                        "am_mass_shift": str(getattr(policy_cfg, "am_mass_shift", "")) if method == "attention_matching" else "",
                                        "protocol": args.protocol,
                                        "chunk_size": int(args.chunk_size),
                                        "output_text": str(out["output_text"]),
                                        "prompt_len": int(out.get("prompt_len", item.actual_length)),
                                        "gen_len": int(out.get("gen_len", 0)),
                                        "ttft_sec": float(out.get("ttft_sec", 0.0)),
                                        "decode_sec": float(out.get("decode_sec", 0.0)),
                                        "wall_sec": float(wall),
                                        "peak_vram_bytes": int(out.get("peak_vram_bytes", 0)),
                                        **mem,
                                        "peak_kv_tokens_per_layer": int(out.get("peak_kv_tokens_per_layer", 0)),
                                        "diagnostics": out.get("diagnostics", {}),
                                    }
                                    rec.update(scored)
                                    records.append(rec)
                            runner.reset_cache()
                    runner.close()
                    del runner
                    cleanup_cuda()
        finally:
            del model
            cleanup_cuda()

    setup = {
        "model": args.model,
        "split": args.split,
        "split_digest": split_digest,
        "device_name": device_name,
        "manifest_verified": manifest_verified,
        "protocol": args.protocol,
        "chunk_size": int(args.chunk_size),
        "chat_template": args.chat_template,
        "tasks": tasks,
        "lengths": lengths,
        "methods": methods,
        "budget_pct": float(args.budget_pct),
        "turboquant_mse_bits": int(args.turboquant_mse_bits),
        "turboquant_overflow": str(args.turboquant_overflow),
        "am_profile": str(getattr(args, "am_profile", "repeat_box_v3")),
        "am_ref_source": getattr(args, "am_ref_source", None),
        "am_mass_shift": getattr(args, "am_mass_shift", None),
        "n_sink": int(args.n_sink),
        "window": int(args.window),
        "page_size": int(args.page_size),
        "span_len": int(args.span_len),
        "spans_per_page": int(args.spans_per_page),
        "sparse_cap": args.sparse_cap,
        "strict_byte_match": bool(args.strict_byte_match),
        "span_selector": str(args.span_selector),
        "use_global_sigma_ref": bool(args.use_global_sigma_ref),
        "use_causal_envelope": bool(args.use_causal_envelope),
        "use_asymmetric_kernel": bool(args.use_asymmetric_kernel),
        "use_page_stitch": bool(args.use_page_stitch),
        "atomic_compaction": bool(args.atomic_compaction),
        "age_slope": float(args.age_slope),
        "alpha": float(args.alpha),
        "beta": float(args.beta),
        "gamma_fold": float(args.gamma_fold),
        "kappa_tail": float(args.kappa_tail),
        "sharp_gate": float(args.sharp_gate),
        "n_lse_cap": args.n_lse_cap,
        "state_dtype": str(args.state_dtype),
        "novel_variant": str(args.novel_variant),
        "boltz_num_prototypes": int(args.boltz_num_prototypes),
        "boltz_proto_fraction": float(args.boltz_proto_fraction),
        "boltz_kv_dtype": str(args.boltz_kv_dtype),
        "head_selection_mode": str(args.head_selection_mode),
        "consensus_surprisal_weight": float(args.consensus_surprisal_weight),
        "surprise_scorer": str(args.surprise_scorer),
        "gpu_metrics": gpu_metrics.to_dict(),
    }

    summary = summarize_experiment(
        records=records,
        setup=setup,
        reference_method=args.reference_method,
        n_boot=int(args.n_boot),
    )
    artifact = {
        "summary": summary,
        "budget_ledger": budget_ledger,
        "records": records,
    }
    md_report = format_results_markdown(summary)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(format_results_json(artifact), encoding="utf-8")
        md_path = out_path.with_suffix(".md")
        md_path.write_text(md_report, encoding="utf-8")
        logger.info("Saved JSON -> %s and Markdown -> %s", out_path, md_path)

    print(md_report)
    return artifact


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Context Folding Long-Context Benchmark Runner")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="Local HF model repo ID")
    p.add_argument("--split", choices=("val", "test", "blind_test", "confirm_v08"), default="val")
    p.add_argument("--tasks", nargs="+", default=["all"], help="Task names or 'all' (comma or space separated)")
    p.add_argument("--lengths", nargs="+", default=["4096", "8192"], help="Target token lengths")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["full_kv", "streaming_llm", "token_topk_surprise", "quest_fixed_block", "sparse_only", "hybrid_delta"],
        help="Methods from FoldPolicyConfig",
    )
    p.add_argument("--budget-pct", type=float, default=12.5, help="Target KV budget as %% of L")
    p.add_argument("--protocol", choices=("doc_then_query", "single_pass"), default="doc_then_query")
    p.add_argument("--chat-template", choices=("auto", "off"), default="auto", help="Native Instruct chat template for QA/retrieval tasks")
    p.add_argument("--n-sink", type=int, default=16)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--page-size", type=int, default=128)
    p.add_argument("--span-len", type=int, default=24)
    p.add_argument("--spans-per-page", type=int, default=3)
    p.add_argument("--sparse-cap", type=int, default=None)
    p.add_argument("--strict-byte-match", action=argparse.BooleanOptionalAction, default=True)
    # Pillar 1 component ablation switches
    p.add_argument("--span-selector", choices=("dp", "greedy", "fixed_grid"), default="dp")
    p.add_argument("--global-sigma-ref", dest="use_global_sigma_ref", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--causal-envelope", dest="use_causal_envelope", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--asymmetric-kernel", dest="use_asymmetric_kernel", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--page-stitch", dest="use_page_stitch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--atomic-compaction", dest="atomic_compaction", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--age-slope", type=float, default=1e-7)
    # Folded state knobs
    p.add_argument("--alpha", type=float, default=0.9999)
    p.add_argument("--beta", type=float, default=0.25)
    p.add_argument("--gamma-fold", type=float, default=1.0)
    p.add_argument("--kappa-tail", type=float, default=0.50)
    p.add_argument("--sharp-gate", type=float, default=0.0)
    p.add_argument("--n-lse-cap", type=float, default=None)
    p.add_argument("--state-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--novel-variant", type=str, default="default")
    p.add_argument("--boltz-num-prototypes", type=int, default=0)
    p.add_argument("--boltz-proto-fraction", type=float, default=0.20)
    p.add_argument("--boltz-kv-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--head-selection-mode", choices=("model_consensus", "per_kv_head", "layer_shared"), default="model_consensus")
    p.add_argument("--consensus-surprisal-weight", type=float, default=1.0)
    p.add_argument("--surprise-scorer", type=str, default="auto")
    p.add_argument("--snapkv-pool-type", type=str, default=None)
    p.add_argument("--snapkv-pool-kernel", type=int, default=None)
    p.add_argument("--quest-skip-first-k-layers", type=int, default=None)
    p.add_argument("--v2-use-op-ward", dest="v2_use_op_ward", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--v2-surprisal-mode", choices=("proxy_b2", "exact"), default="proxy_b2")
    p.add_argument("--v2-protect-layer0-bf16", dest="v2_protect_layer0_bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--v2-window-hot", type=int, default=128)
    p.add_argument("--v2-replay-max-pages", type=int, default=2)
    p.add_argument("--v2-replay-warmup", type=int, default=64)
    p.add_argument("--cf2-tape-tokens", type=int, default=4096)
    p.add_argument("--cf2-window-tokens", type=int, default=256)
    p.add_argument("--cf2-page-reserve-tokens", type=int, default=107)
    p.add_argument("--cf2-num-protos", type=int, default=125)
    p.add_argument("--cf2-dynamic-n-coh", dest="cf2_dynamic_n_coh", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--turboquant-mse-bits", type=int, choices=(2, 3), default=2, help="TurboQuant base MSE width b in {2,3}")
    p.add_argument("--turboquant-overflow", choices=("error", "fifo"), default="error", help="TurboQuant overflow policy")
    p.add_argument("--turboquant-seed", type=int, default=20261210, help="Deterministic seed for TurboQuant R and S tables")
    p.add_argument("--am-profile", choices=("repeat_box_v3", "context_nnls_v2"), default="repeat_box_v3", help="Attention Matching comparator profile")
    p.add_argument("--am-ref-source", choices=("repeat", "context"), default=None, help="Override AM reference query source")
    p.add_argument("--am-mass-shift", choices=("per_row", "global"), default=None, help="Override AM mass-fit logit shift")
    p.add_argument("--am-live-tail-window", type=int, default=160, help="Attention Matching exact live-tail window W")
    p.add_argument("--am-fit-tile-size", type=int, default=512, help="Attention Matching streaming fit tile size")
    p.add_argument("--allow-download", action="store_true", help="Allow HF Hub model downloads (for Colab VMs)")
    p.add_argument(
        "--verify-manifest",
        type=str,
        default=None,
        help="Path to frozen PHASE_C_PROTOCOL_MANIFEST.json; verifies exact per-task SHA-256 before inference",
    )
    p.add_argument(
        "--allow-context-extrapolation",
        action="store_true",
        help="Override fail-closed runtime context-length guard (len(full_ids) + effective_max_new_tokens <= max_position_embeddings)",
    )
    p.add_argument("--method-label", type=str, default=None, help="Custom arm label when running a single ablation variant")
    p.add_argument("--reference-method", type=str, default="sparse_only")
    p.add_argument("--max-items", type=int, default=None, help="Cap items per (task, length)")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--ppl-chunk-size", type=int, default=256)
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--dry-run-tasks", action="store_true", help="CPU-only task & split verification")
    p.add_argument("--lock-path", type=str, default=str(DEFAULT_LOCK_PATH))
    p.add_argument("--out", type=str, default=None, help="Output JSON path (also writes .md)")
    return p


def _record_integrity_signature(rec: dict[str, Any], file_setup: dict[str, Any]) -> dict[str, Any]:
    """Canonical setup/content signature used to detect incompatible or conflicting duplicates during merge."""
    diag = rec.get("diagnostics", {}) if isinstance(rec.get("diagnostics"), dict) else {}
    return {
        "model": str(rec.get("model") or file_setup.get("model") or ""),
        "split": str(rec.get("split") or file_setup.get("split") or ""),
        "protocol": str(rec.get("protocol") or file_setup.get("protocol") or ""),
        "budget_pct": float(rec.get("budget_pct") if rec.get("budget_pct") is not None else file_setup.get("budget_pct", 0.0)),
        "base_method": str(rec.get("base_method") or rec.get("method") or ""),
        "turboquant_mse_bits": int(
            rec.get("turboquant_mse_bits")
            if rec.get("turboquant_mse_bits") is not None
            else diag.get("turboquant_mse_bits", file_setup.get("turboquant_mse_bits", 0))
        ),
        "am_profile": str(rec.get("am_profile") or diag.get("am_profile") or ""),
        "item_fingerprint": str(rec.get("item_fingerprint") or ""),
    }


def merge_result_artifacts(
    input_paths: Sequence[str | Path],
    out_json_path: str | Path,
    reference_method: str = "sparse_only",
    n_boot: int = DEFAULT_N_BOOT,
    expected_fingerprints: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Merge modular GPU run JSON artifacts into one unified JSON + Markdown report.

    Enforces result integrity:
      - Rejects incompatible setups across merged files (different model, split, protocol,
        chat_template, or budget_pct).
      - Rejects item token/answer drift when `item_fingerprint` disagrees for the same item_id
        or against `expected_fingerprints`.
      - Rejects conflicting duplicates under the same `(item_id, target_length, method)` key
        (e.g. different model, cap, AM profile, TurboQuant bitwidth, fingerprint, or output)
        instead of silently dropping a cell.
    """
    merged_records: list[dict[str, Any]] = []
    merged_budget_ledger: dict[str, Any] = {}
    base_setup: dict[str, Any] = {}
    all_methods: list[str] = []
    all_tasks: list[str] = []
    all_lengths: list[int] = []
    seen_records: dict[tuple[str, int, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    item_fingerprints: dict[tuple[str, int], str] = {}

    for p in input_paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        file_setup = dict(data["summary"]["setup"])
        if not base_setup:
            base_setup = dict(file_setup)
        else:
            for field in ("model", "split", "protocol", "chat_template", "budget_pct"):
                v_base = base_setup.get(field)
                v_cur = file_setup.get(field)
                if v_base is not None and v_cur is not None and v_base != v_cur:
                    raise ValueError(
                        f"Incompatible setup field {field!r} when merging {p}: "
                        f"expected {v_base!r}, got {v_cur!r}"
                    )
        for t in file_setup.get("tasks", []):
            if str(t) not in all_tasks:
                all_tasks.append(str(t))
        for ln in file_setup.get("lengths", []):
            if int(ln) not in all_lengths:
                all_lengths.append(int(ln))

        for lk, lv in data.get("budget_ledger", {}).items():
            if lk in merged_budget_ledger:
                prev_mb = merged_budget_ledger[lk].get("memory_budget", {})
                cur_mb = lv.get("memory_budget", {})
                if (
                    merged_budget_ledger[lk].get("model") != lv.get("model")
                    or merged_budget_ledger[lk].get("budget_pct") != lv.get("budget_pct")
                    or prev_mb.get("total_retained_bytes") != cur_mb.get("total_retained_bytes")
                    or prev_mb.get("turboquant_mse_bits") != cur_mb.get("turboquant_mse_bits")
                    or prev_mb.get("am_profile") != cur_mb.get("am_profile")
                ):
                    raise ValueError(f"Conflicting budget_ledger entry for {lk!r} while merging {p}")
            merged_budget_ledger[lk] = lv

        for rec in data.get("records", []):
            sig = _record_integrity_signature(rec, file_setup)
            if base_setup.get("model") and sig["model"] and sig["model"] != base_setup["model"]:
                raise ValueError(
                    f"Record model mismatch for {rec['item_id']} in {p}: {sig['model']!r} != {base_setup['model']!r}"
                )
            if base_setup.get("budget_pct") is not None and abs(sig["budget_pct"] - float(base_setup["budget_pct"])) > 1e-6:
                raise ValueError(
                    f"Record budget_pct mismatch for {rec['item_id']} in {p}: "
                    f"{sig['budget_pct']} != {base_setup['budget_pct']}"
                )

            item_key = (str(rec["item_id"]), int(rec["target_length"]))
            fp = sig["item_fingerprint"]
            if expected_fingerprints and str(rec["item_id"]) in expected_fingerprints:
                exp_fp = str(expected_fingerprints[str(rec["item_id"])])
                if fp and fp != exp_fp:
                    raise ValueError(
                        f"Item fingerprint mismatch for {rec['item_id']} in {p}: {fp} != expected {exp_fp}"
                    )
            if fp:
                if item_key in item_fingerprints and item_fingerprints[item_key] != fp:
                    raise ValueError(
                        f"Conflicting item_fingerprint for {item_key} in {p}: "
                        f"{fp} != {item_fingerprints[item_key]}"
                    )
                item_fingerprints[item_key] = fp

            key = (str(rec["item_id"]), int(rec["target_length"]), str(rec["method"]))
            if key in seen_records:
                prev_rec, prev_sig = seen_records[key]
                same_sig = prev_sig == sig
                same_out = (
                    prev_rec.get("output_text") == rec.get("output_text")
                    and prev_rec.get("score") == rec.get("score")
                    and prev_rec.get("live_retained_bytes") == rec.get("live_retained_bytes")
                )
                if not (same_sig and same_out):
                    raise ValueError(
                        f"Conflicting duplicate record for {key} while merging {p}: "
                        f"prev_sig={prev_sig}, cur_sig={sig}"
                    )
                continue

            seen_records[key] = (rec, sig)
            merged_records.append(rec)
            if str(rec["method"]) not in all_methods:
                all_methods.append(str(rec["method"]))
            if str(rec["task"]) not in all_tasks:
                all_tasks.append(str(rec["task"]))
            if int(rec["target_length"]) not in all_lengths:
                all_lengths.append(int(rec["target_length"]))

    base_setup["methods"] = all_methods
    base_setup["tasks"] = all_tasks
    base_setup["lengths"] = sorted(all_lengths)
    base_setup["merged_from"] = [str(p) for p in input_paths]
    summary = summarize_experiment(
        records=merged_records,
        setup=base_setup,
        reference_method=reference_method,
        n_boot=n_boot,
    )
    artifact = {
        "summary": summary,
        "budget_ledger": merged_budget_ledger,
        "records": merged_records,
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(format_results_json(artifact), encoding="utf-8")
    md_report = format_results_markdown(summary)
    out_p.with_suffix(".md").write_text(md_report, encoding="utf-8")
    return artifact


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
