"""Command-line interface for query-blind-kv-ledger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .eq9 import ARM_PRESETS, MODEL_PRESETS, compute_eq9_budget
from .verify_confirm_v08 import DEFAULT_DATA_DIR, reproduce_tables_1_and_2, verify_confirm_v08_artifacts


def _cmd_eq9(args: argparse.Namespace) -> int:
    arms = list(ARM_PRESETS) if args.arm == "all" else [args.arm]
    rows = []
    for arm_name in arms:
        b = compute_eq9_budget(
            args.model,
            arm_name,
            context_length=args.length,
            budget_pct=args.budget_pct,
            tape_tokens=args.tape_tokens,
        )
        rows.append(b)

    if args.json:
        print(json.dumps([r.to_dict() for r in rows], indent=2))
        return 0

    first = rows[0]
    print(
        f"Model: {first.model} | L={first.context_length} | cap={first.budget_pct:.1f}% "
        f"(target={first.target_budget_bytes:,} B, full_kv={first.full_kv_bytes_at_context:,} B)"
    )
    print(
        f"{'Arm':28s} {'Ledger (B)':>12s} {'Ratio':>7s} {'L0 slots':>10s} {'L0 res':>7s} "
        f"{'Std slots':>10s} {'Tape (B)':>9s} {'OK':>4s}"
    )
    print("-" * 96)
    for r in rows:
        print(
            f"{r.arm:28s} {r.total_retained_bytes:12,d} {r.compression_ratio_vs_full_kv:6.2f}x "
            f"{r.layer0.slot_cap:10,d} {r.layer0.v_res_cap:7,d} {r.standard_layer.slot_cap:10,d} "
            f"{r.tape_bytes:9,d} {'YES' if r.budget_satisfied else 'NO':>4s}"
        )
    return 0 if all(r.budget_satisfied for r in rows) else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    report = verify_confirm_v08_artifacts(data_dir)
    if not report.passed:
        for err in report.errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1

    tables = reproduce_tables_1_and_2(data_dir)
    print(f"[PASS] PHASE_C_PROTOCOL_MANIFEST.json SHA-256: {report.manifest_sha256}")
    print(f"[PASS] source_registry.json           SHA-256: {report.source_registry_sha256}")
    for k, sha in report.verified_split_digests.items():
        print(f"[PASS] confirm_v08 N=64 {k:16s} SHA-256: {sha}")
    print(
        f"[PASS] Checked {report.table1_rows_checked} Table 1 rows, "
        f"{report.table2_hypotheses_checked} Table 2 hypotheses, "
        f"{report.secondary_contrasts_checked} secondary contrasts | "
        f"H4 gate={report.phase_gate_decision}"
    )
    print("\nTable 2 Confirmatory Hypotheses (confirm_v08, N=64/task):")
    print(f"{'ID':4s} {'Cell':18s} {'Endpt':8s} {'A':>6s} {'B':>6s} {'Diff (pp)':>10s} {'95% CI (pp)':>18s} {'p_holm':>9s} {'Sig':>5s}")
    print("-" * 92)
    for h in tables["table2_hypotheses"]:
        ci = f"[{h['ci_low_pp']:+.2f}, {h['ci_high_pp']:+.2f}]"
        print(
            f"{h['id']:4s} {h['cell']:18s} {h['endpoint']:8s} {h['mean_a']:6.3f} {h['mean_b']:6.3f} "
            f"{h['diff_pp']:+10.2f} {ci:>18s} {h['p_holm']:9.5f} {'YES' if h['sig'] else 'no':>5s}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kv-ledger",
        description="Strict all-buffer KV cache byte ledger, Eq. 9 calculator, and confirm_v08 verifier.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_eq9 = sub.add_parser("eq9", help="Compute exact Eq. 9 retained-state byte budgets.")
    p_eq9.add_argument("--model", choices=sorted(MODEL_PRESETS), default="qwen2.5-3b")
    p_eq9.add_argument("--arm", choices=["all", *sorted(ARM_PRESETS)], default="all")
    p_eq9.add_argument("--length", type=int, default=4096)
    p_eq9.add_argument("--budget-pct", type=float, default=15.0)
    p_eq9.add_argument("--tape-tokens", type=int, default=None)
    p_eq9.add_argument("--json", action="store_true")
    p_eq9.set_defaults(func=_cmd_eq9)

    p_ver = sub.add_parser("verify", help="Verify frozen confirm_v08 SHA-256 digests and reproduce Tables 1-2.")
    p_ver.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    p_ver.set_defaults(func=_cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
