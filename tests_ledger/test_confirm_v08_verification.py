"""Frozen confirm_v08 SHA-256 verification and Tables 1-2 reproduction tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from kv_ledger.cli import main as cli_main
from kv_ledger.verify_confirm_v08 import (
    DEFAULT_DATA_DIR,
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_SOURCE_REGISTRY_SHA256,
    reproduce_tables_1_and_2,
    verify_confirm_v08_artifacts,
)


def test_frozen_confirm_v08_digests_and_tables_pass() -> None:
    report = verify_confirm_v08_artifacts(DEFAULT_DATA_DIR)
    assert report.passed is True, f"Verification errors: {report.errors}"
    assert report.manifest_sha256 == EXPECTED_MANIFEST_SHA256
    assert report.source_registry_sha256 == EXPECTED_SOURCE_REGISTRY_SHA256
    assert len(report.verified_split_digests) == 4
    assert report.table1_rows_checked == 17
    assert report.table2_hypotheses_checked == 6
    assert report.secondary_contrasts_checked == 3
    assert report.phase_gate_decision == "KEEP_COUNT_REALLOC"


def test_tables_1_and_2_locked_numbers() -> None:
    tables = reproduce_tables_1_and_2(DEFAULT_DATA_DIR)
    h_by_id = {h["id"]: h for h in tables["table2_hypotheses"]}

    assert h_by_id["H1"]["diff_pp"] == 6.11 and h_by_id["H1"]["sig"] is False
    assert h_by_id["H2"]["diff_pp"] == 5.17 and h_by_id["H2"]["sig"] is False
    assert h_by_id["H3"]["diff_pp"] == 0.05 and h_by_id["H3"]["sig"] is False
    assert h_by_id["H4"]["diff_pp"] == 4.06 and h_by_id["H4"]["sig"] is False
    assert h_by_id["H5"]["diff_pp"] == 17.86 and h_by_id["H5"]["sig"] is True
    assert h_by_id["H6"]["diff_pp"] == 13.24 and h_by_id["H6"]["sig"] is True

    # Confirm SmolLM2 4K 96.8% tie (0.572 vs 0.572 against 0.591 Full KV)
    smol = {r["method"]: r for r in tables["table1_cells"]["smollm2_4k"]}
    assert smol["Full KV (100% BF16)"]["m4c"] == "0.591"
    assert smol["H2O-Q4 + Replay"]["m4c"] == "0.572"
    assert smol["CF-Count-Realloc (default)"]["m4c"] == "0.572"

    # Confirm H4 hardware/latency audit is populated from secondary['h4_audit']
    h4_audit = tables["h4_hardware_audit"]
    assert isinstance(h4_audit, dict)
    assert h4_audit["expected_gpu"] == "NVIDIA GB10"
    assert h4_audit["explicit_gb10_pass"] is True
    assert h4_audit["pass_manifest_2_0x"] is False


def test_mutation_tampered_secondary_contrast_fails_closed(tmp_path: Path) -> None:
    """Mutating S1.diff_pp in phase_c_results.json MUST trigger a verification failure."""
    copy_dir = tmp_path / "data"
    shutil.copytree(DEFAULT_DATA_DIR, copy_dir)
    pc_path = copy_dir / "phase_c_results.json"
    pc = json.loads(pc_path.read_text(encoding="utf-8"))
    for row in pc["secondary_contrasts"]:
        if row["id"] == "S1":
            row["diff_pp"] = 999.99
    pc_path.write_text(json.dumps(pc, indent=2), encoding="utf-8")

    report = verify_confirm_v08_artifacts(copy_dir)
    assert report.passed is False
    assert any("Secondary S1.diff_pp mismatch" in e for e in report.errors)


def test_mutation_missing_secondary_contrast_fails_closed(tmp_path: Path) -> None:
    """Removing S2 from phase_c_secondary_and_h4.json['contrasts'] MUST fail closed."""
    copy_dir = tmp_path / "data"
    shutil.copytree(DEFAULT_DATA_DIR, copy_dir)
    sec_path = copy_dir / "phase_c_secondary_and_h4.json"
    sec = json.loads(sec_path.read_text(encoding="utf-8"))
    del sec["contrasts"]["S2"]
    sec_path.write_text(json.dumps(sec, indent=2), encoding="utf-8")

    report = verify_confirm_v08_artifacts(copy_dir)
    assert report.passed is False
    assert any("Missing secondary contrast S2" in e for e in report.errors)


def test_mutation_tampered_manifest_fails_closed(tmp_path: Path) -> None:
    """Mutating 1 byte in PHASE_C_PROTOCOL_MANIFEST.json MUST trigger a verification failure."""
    copy_dir = tmp_path / "data"
    shutil.copytree(DEFAULT_DATA_DIR, copy_dir)
    mp = copy_dir / "PHASE_C_PROTOCOL_MANIFEST.json"
    mp.write_text(mp.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    report = verify_confirm_v08_artifacts(copy_dir)
    assert report.passed is False
    assert any("PHASE_C_PROTOCOL_MANIFEST.json sha256 mismatch" in e for e in report.errors)


def test_cli_smoke_verify_and_eq9() -> None:
    assert cli_main(["verify"]) == 0
    assert cli_main(["eq9", "--model", "qwen2.5-3b", "--length", "4096", "--budget-pct", "15.0"]) == 0
    assert cli_main(["eq9", "--model", "qwen2.5-3b", "--length", "16384", "--budget-pct", "12.5"]) == 0
    assert cli_main(["eq9", "--model", "smollm2-1.7b", "--length", "4096", "--budget-pct", "15.0"]) == 0
