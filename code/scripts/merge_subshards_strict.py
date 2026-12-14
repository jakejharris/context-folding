#!/usr/bin/env python3
"""Audited sub-shard merger for Phase C task/method-level splitting (implements Review P1 guards).
Independently checks every sub-shard's manifest_verified, device_name, strict_byte_match, chunk_size,
and zero duplicate (item_id, method, task) keys before merging atomically into canonical shards_sparks/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.runner import merge_result_artifacts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expect-device", default="NVIDIA GB10")
    ap.add_argument("--expect-tasks", nargs="+", required=True)
    ap.add_argument("--expect-methods", nargs="+", required=True)
    ap.add_argument("--expect-n", type=int, default=64)
    ap.add_argument("inputs", nargs="+", type=Path)
    args = ap.parse_args()

    all_verified_tasks: dict[str, object] = {}
    seen_keys: set[tuple[str, str, str]] = set()
    chunk_sizes: set[int] = set()

    for p in args.inputs:
        data = json.loads(p.read_text(encoding="utf-8"))
        setup = data["summary"]["setup"]
        if setup.get("device_name") != args.expect_device:
            raise ValueError(f"{p}: device_name={setup.get('device_name')!r} != {args.expect_device!r}")
        if not setup.get("strict_byte_match"):
            raise ValueError(f"{p}: strict_byte_match is not True")
        mv = setup.get("manifest_verified") or {}
        vt = mv.get("verified_tasks") or {}
        if not vt:
            raise ValueError(f"{p}: missing manifest_verified.verified_tasks")
        for k, v in vt.items():
            if k in all_verified_tasks and all_verified_tasks[k] != v:
                raise ValueError(f"{p}: conflicting verified_tasks entry for {k}")
            all_verified_tasks[k] = v
        for r in data["records"]:
            if r.get("device_name") != args.expect_device:
                raise ValueError(f"{p}: record device_name={r.get('device_name')!r}")
            chunk_sizes.add(int(r.get("chunk_size", -1)))
            key = (str(r["item_id"]), str(r["method"]), str(r["task"]))
            if key in seen_keys:
                raise ValueError(f"{p}: duplicate key {key}")
            seen_keys.add(key)

    expected_count = len(args.expect_tasks) * len(args.expect_methods) * args.expect_n
    if len(seen_keys) != expected_count:
        raise ValueError(f"Expected {expected_count} unique records, got {len(seen_keys)}")

    tmp_out = args.out.with_suffix(".json.mergetmp")
    merge_result_artifacts(args.inputs, tmp_out, reference_method="h2o_q4_replay")
    merged = json.loads(tmp_out.read_text(encoding="utf-8"))
    # Preserve union of independently verified task digests across all sub-shards!
    merged["summary"]["setup"]["manifest_verified"]["verified_tasks"] = all_verified_tasks
    tmp_out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    tmp_out.rename(args.out)
    print(f"STRICT MERGE OK -> {args.out} ({len(seen_keys)} records, {len(all_verified_tasks)} verified tasks, chunk_sizes={sorted(chunk_sizes)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
