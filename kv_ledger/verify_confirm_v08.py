"""Frozen confirm_v08 SHA-256 digest verification and Tables 1-2 reproduction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

EXPECTED_MANIFEST_SHA256 = "0eb9c4265232e32a8118fa68d44777dc3fbac086d3be033177c102f94a7e7454"
EXPECTED_SOURCE_REGISTRY_SHA256 = "74d8b5378f3d0408a6bdca0c7aa036f9f1650c012e1c8b2d633946874b521f14"

EXPECTED_N64_SPLIT_DIGESTS: dict[str, tuple[str, str, str]] = {
    "qwen_4k_core5": (
        "Qwen/Qwen2.5-3B-Instruct",
        "L4096_core5",
        "f89f80feebff56ce12c12cb75bc30bcaa451a7a922835b551bb67dbdf159727c",
    ),
    "qwen_16k_core5": (
        "Qwen/Qwen2.5-3B-Instruct",
        "L16384_core5",
        "335e6f81aa7faf54e4c09253787119000d64fe325fa339d7e7f257ab69b09cad",
    ),
    "qwen_16k_ruler6": (
        "Qwen/Qwen2.5-3B-Instruct",
        "L16384_ruler6",
        "abcd86a63b0200cb89d2608189dcff8d8f631676d90e141a37351099f8ae6e74",
    ),
    "smollm2_4k_core5": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "L4096_core5",
        "20c0b8ead7dbcdba4d871814ea37ceec14bf43823e4c84bd617e451b6935757e",
    ),
}


@dataclass(frozen=True)
class VerificationReport:
    """Structured result of confirm_v08 digest and Tables 1-2 verification."""

    manifest_sha256: str
    source_registry_sha256: str
    verified_split_digests: dict[str, str]
    table1_rows_checked: int
    table2_hypotheses_checked: int
    secondary_contrasts_checked: int
    phase_gate_decision: str
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def reproduce_tables_1_and_2(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Reproduce Tables 1 and 2 numbers directly from the frozen Phase C JSONs."""
    pc = json.loads((data_dir / "phase_c_results.json").read_text(encoding="utf-8"))
    primary = json.loads((data_dir / "phase_c_primary_analysis.json").read_text(encoding="utf-8"))
    secondary = json.loads((data_dir / "phase_c_secondary_and_h4.json").read_text(encoding="utf-8"))

    table2: list[dict[str, Any]] = []
    for h_paper in pc["hypotheses"]:
        hid = h_paper["id"]
        h_prim = primary["hypotheses"][hid]
        prim = h_prim["primary"]
        table2.append(
            {
                "id": hid,
                "cell": h_paper["cell"],
                "endpoint": h_paper["endpoint"],
                "mean_a": round(float(h_prim["mean_a"]), 3),
                "mean_b": round(float(h_prim["mean_b"]), 3),
                "diff_pp": round(float(prim["diff"]) * 100.0, 2),
                "ci_low_pp": round(float(prim["ci_low"]) * 100.0, 2),
                "ci_high_pp": round(float(prim["ci_high"]) * 100.0, 2),
                "p_raw": float(prim["p_value"]),
                "p_holm": float(prim["p_holm"]),
                "sig": bool(prim["significant_holm_05"]),
            }
        )

    return {
        "table1_cells": pc["table1_cells"],
        "table2_hypotheses": table2,
        "secondary_contrasts": pc["secondary_contrasts"],
        "phase_promotion_gate": pc["phase_promotion_gate"],
        "h4_hardware_audit": secondary.get("h4_audit"),
    }


def verify_confirm_v08_artifacts(data_dir: Path = DEFAULT_DATA_DIR) -> VerificationReport:
    """Verify all frozen confirm_v08 SHA-256 digests and cross-check Tables 1-2."""
    errors: list[str] = []

    manifest_path = data_dir / "PHASE_C_PROTOCOL_MANIFEST.json"
    registry_path = data_dir / "source_registry.json"
    evidence_path = data_dir / "locked_evidence.json"
    pc_path = data_dir / "phase_c_results.json"
    primary_path = data_dir / "phase_c_primary_analysis.json"
    secondary_path = data_dir / "phase_c_secondary_and_h4.json"

    for p in (manifest_path, registry_path, evidence_path, pc_path, primary_path, secondary_path):
        if not p.exists():
            errors.append(f"Missing required frozen artifact: {p.name}")
    if errors:
        return VerificationReport(
            manifest_sha256="",
            source_registry_sha256="",
            verified_split_digests={},
            table1_rows_checked=0,
            table2_hypotheses_checked=0,
            secondary_contrasts_checked=0,
            phase_gate_decision="",
            errors=tuple(errors),
        )

    manifest_sha = sha256_file(manifest_path)
    registry_sha = sha256_file(registry_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    pc = json.loads(pc_path.read_text(encoding="utf-8"))
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    secondary = json.loads(secondary_path.read_text(encoding="utf-8"))

    ev_digests = evidence["phase_c_manifest_digests"]

    # 1. File-level SHA-256 checks
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        errors.append(f"PHASE_C_PROTOCOL_MANIFEST.json sha256 mismatch: {manifest_sha} != {EXPECTED_MANIFEST_SHA256}")
    if manifest_sha != ev_digests["manifest_sha256"]:
        errors.append(f"locked_evidence manifest_sha256 mismatch: {manifest_sha} != {ev_digests['manifest_sha256']}")

    if registry_sha != EXPECTED_SOURCE_REGISTRY_SHA256:
        errors.append(f"source_registry.json sha256 mismatch: {registry_sha} != {EXPECTED_SOURCE_REGISTRY_SHA256}")
    if registry_sha != manifest["scientific_integrity"]["source_registry_sha256"]:
        errors.append("source_registry.json sha256 does not match manifest scientific_integrity record")
    if registry_sha != ev_digests["source_registry_sha256"]:
        errors.append("source_registry.json sha256 does not match locked_evidence.json")

    # 2. Check all 4 canonical N=64 split digests in manifest vs locked_evidence.json
    verified_splits: dict[str, str] = {}
    power_tiers = manifest.get("confirm_v08_split_digests_by_n", {}).get("64", {})
    for ev_key, (model_key, split_key, expected_sha) in EXPECTED_N64_SPLIT_DIGESTS.items():
        ev_sha = ev_digests.get(ev_key, "")
        manifest_entry = power_tiers.get(model_key, {}).get(split_key, {})
        manifest_split_sha = manifest_entry.get("split_sha256", "")
        if ev_sha != expected_sha:
            errors.append(f"locked_evidence {ev_key} digest mismatch: {ev_sha} != {expected_sha}")
        if manifest_split_sha != expected_sha:
            errors.append(f"manifest N=64 {model_key}/{split_key} digest mismatch: {manifest_split_sha} != {expected_sha}")
        verified_splits[ev_key] = manifest_split_sha

    # 3. Verify Table 1 M4C consistency and cross-check means against primary analysis
    table1_rows = 0
    for cell_name, rows in pc["table1_cells"].items():
        for row in rows:
            table1_rows += 1
            if row.get("m4c") in (None, "\u2014"):
                continue
            vals = [float(row[k]) for k in ("needle", "overflow", "fwe", "qa_cont")]
            expected_m4c = sum(vals) / 4.0
            reported_m4c = float(row["m4c"])
            if abs(expected_m4c - reported_m4c) > 0.002:
                errors.append(
                    f"Table 1 M4C arithmetic mismatch in {cell_name} ({row['method']}): "
                    f"mean={expected_m4c:.4f} vs reported={reported_m4c:.3f}"
                )

    # 4. Cross-check Table 2 (H1-H6) between phase_c_results.json and phase_c_primary_analysis.json
    h_count = 0
    for h_paper in pc["hypotheses"]:
        hid = h_paper["id"]
        h_count += 1
        h_prim = primary["hypotheses"][hid]["primary"]
        for field_paper, field_prim in (
            ("diff_pp", "diff"),
            ("ci_low_pp", "ci_low"),
            ("ci_high_pp", "ci_high"),
        ):
            val_prim_pp = round(float(h_prim[field_prim]) * 100.0, 2)
            if abs(val_prim_pp - float(h_paper[field_paper])) > 0.011:
                errors.append(
                    f"Table 2 {hid}.{field_paper} mismatch: primary={val_prim_pp} vs paper={h_paper[field_paper]}"
                )
        if abs(float(h_prim["p_value"]) - float(h_paper["p_raw"])) > 1e-12:
            errors.append(f"Table 2 {hid}.p_raw mismatch")
        if abs(float(h_prim["p_holm"]) - float(h_paper["p_holm"])) > 1e-12:
            errors.append(f"Table 2 {hid}.p_holm mismatch")
        if bool(h_prim["significant_holm_05"]) != bool(h_paper["sig"]):
            errors.append(f"Table 2 {hid}.sig mismatch")

    # 5. Cross-check secondary contrasts S1-S3 and H4 promotion gate / hardware audit
    sec_count = 0
    sec_src = secondary.get("contrasts")
    if not isinstance(sec_src, dict):
        errors.append("Missing or invalid 'contrasts' mapping in phase_c_secondary_and_h4.json")
        sec_src = {}
    for s_paper in pc["secondary_contrasts"]:
        sid = s_paper["id"]
        if sid not in sec_src:
            errors.append(f"Missing secondary contrast {sid} in phase_c_secondary_and_h4.json")
            continue
        sec_count += 1
        s_prim = sec_src[sid]["primary"]
        for field_paper, field_prim in (
            ("diff_pp", "diff"),
            ("ci_low_pp", "ci_low"),
            ("ci_high_pp", "ci_high"),
        ):
            val_prim_pp = round(float(s_prim[field_prim]) * 100.0, 2)
            if abs(val_prim_pp - float(s_paper[field_paper])) > 0.011:
                errors.append(
                    f"Secondary {sid}.{field_paper} mismatch: primary={val_prim_pp} vs paper={s_paper[field_paper]}"
                )
        if abs(float(s_prim["p_value"]) - float(s_paper["p_raw"])) > 1e-12:
            errors.append(f"Secondary {sid}.p_raw mismatch")

    h4_audit = secondary.get("h4_audit")
    if not isinstance(h4_audit, dict):
        errors.append("Missing 'h4_audit' record in phase_c_secondary_and_h4.json")
    else:
        if h4_audit.get("explicit_gb10_pass") is not True:
            errors.append(f"H4 hardware audit explicit_gb10_pass unexpected: {h4_audit.get('explicit_gb10_pass')}")
        if h4_audit.get("pass_manifest_2_0x") is not False:
            errors.append(f"H4 hardware audit pass_manifest_2_0x unexpected: {h4_audit.get('pass_manifest_2_0x')}")
        h4_qa_pp = round(float(h4_audit["h4_qa_diff"]) * 100.0, 2)
        if abs(h4_qa_pp - float(pc["phase_promotion_gate"]["h4_qa_diff_pp"])) > 0.011:
            errors.append(
                f"H4 audit h4_qa_diff mismatch: audit={h4_qa_pp} vs gate={pc['phase_promotion_gate']['h4_qa_diff_pp']}"
            )

    gate_decision = str(pc["phase_promotion_gate"]["decision"])
    if gate_decision != "KEEP_COUNT_REALLOC":
        errors.append(f"Unexpected H4 promotion gate decision: {gate_decision}")
    if primary["phase_promotion_gate"]["decision"] != gate_decision:
        errors.append("H4 promotion gate decision mismatch between primary analysis and phase_c_results.json")

    return VerificationReport(
        manifest_sha256=manifest_sha,
        source_registry_sha256=registry_sha,
        verified_split_digests=verified_splits,
        table1_rows_checked=table1_rows,
        table2_hypotheses_checked=h_count,
        secondary_contrasts_checked=sec_count,
        phase_gate_decision=gate_decision,
        errors=tuple(errors),
    )
