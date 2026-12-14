#!/usr/bin/env python3
"""Zero-dependency integrity and Tables 1-2 verifier for the Context Folding release bundle."""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_gzip_raw(path: Path) -> str:
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []

    pdf_path = ROOT / "context-folding.pdf"
    expected_pdf = "5fe254083eff2b3a8097cd93674d0d15e86874da61a39cca9d6abbb3e579e47b"
    actual_pdf = sha256_file(pdf_path)
    if actual_pdf != expected_pdf:
        errors.append(f"context-folding.pdf sha256 mismatch: {actual_pdf} != {expected_pdf}")

    manifest_path = ROOT / "results_v08_track1" / "PHASE_C_PROTOCOL_MANIFEST.json"
    ev = json.loads((ROOT / "data" / "locked_evidence.json").read_text(encoding="utf-8"))
    digests = ev["phase_c_manifest_digests"]

    actual_manifest = sha256_file(manifest_path)
    if actual_manifest != digests["manifest_sha256"]:
        errors.append(f"manifest sha256 mismatch: {actual_manifest} != {digests['manifest_sha256']}")

    reg_path = ROOT / "code" / "benchmarks" / "data" / "confirm_v08" / "source_registry.json"
    actual_reg = sha256_file(reg_path)
    if actual_reg != digests["source_registry_sha256"]:
        errors.append(f"source_registry.json sha256 mismatch: {actual_reg} != {digests['source_registry_sha256']}")

    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    for key in ("long_qa", "ruler_qa", "long_ppl"):
        info = registry["datasets"][key]
        rel = Path(info["path"])
        p = ROOT / "code" / rel
        if not p.exists():
            errors.append(f"Missing public confirm_v08 dataset: {p}")
            continue
        gz_sha = sha256_file(p)
        raw_sha = sha256_gzip_raw(p)
        if gz_sha != info["gz_sha256"]:
            errors.append(f"{key} gz_sha256 mismatch: {gz_sha} != {info['gz_sha256']}")
        if raw_sha != info["raw_sha256"]:
            errors.append(f"{key} raw_sha256 mismatch: {raw_sha} != {info['raw_sha256']}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_n64_splits = {
        "qwen_4k_core5": ("Qwen/Qwen2.5-3B-Instruct", "L4096_core5"),
        "qwen_16k_core5": ("Qwen/Qwen2.5-3B-Instruct", "L16384_core5"),
        "qwen_16k_ruler6": ("Qwen/Qwen2.5-3B-Instruct", "L16384_ruler6"),
        "smollm2_4k_core5": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "L4096_core5"),
    }
    n64_tiers = manifest.get("confirm_v08_split_digests_by_n", {}).get("64", {})
    for ev_key, (model_key, split_key) in expected_n64_splits.items():
        ev_sha = digests.get(ev_key, "")
        m_sha = n64_tiers.get(model_key, {}).get(split_key, {}).get("split_sha256", "")
        if not ev_sha or ev_sha != m_sha:
            errors.append(f"N=64 split digest mismatch for {ev_key}: evidence={ev_sha} vs manifest={m_sha}")

    # Cross-check Tables 1-2 numbers between data/phase_c_results.json and data/phase_c_primary_analysis.json
    pc = json.loads((ROOT / "data" / "phase_c_results.json").read_text(encoding="utf-8"))
    primary = json.loads((ROOT / "data" / "phase_c_primary_analysis.json").read_text(encoding="utf-8"))
    secondary = json.loads((ROOT / "data" / "phase_c_secondary_and_h4.json").read_text(encoding="utf-8"))
    hyp_by_id = {h["id"]: h for h in pc["hypotheses"]}
    for hid in ("H1", "H2", "H3", "H4", "H5", "H6"):
        h_paper = hyp_by_id[hid]
        h_prim = primary["hypotheses"][hid]["primary"]
        diff_prim_pp = round(float(h_prim["diff"]) * 100.0, 2)
        ci_lo_pp = round(float(h_prim["ci_low"]) * 100.0, 2)
        ci_hi_pp = round(float(h_prim["ci_high"]) * 100.0, 2)
        if abs(diff_prim_pp - float(h_paper["diff_pp"])) > 0.011:
            errors.append(f"{hid} diff_pp mismatch: {diff_prim_pp} vs {h_paper['diff_pp']}")
        if abs(ci_lo_pp - float(h_paper["ci_low_pp"])) > 0.011:
            errors.append(f"{hid} ci_low_pp mismatch: {ci_lo_pp} vs {h_paper['ci_low_pp']}")
        if abs(ci_hi_pp - float(h_paper["ci_high_pp"])) > 0.011:
            errors.append(f"{hid} ci_high_pp mismatch: {ci_hi_pp} vs {h_paper['ci_high_pp']}")
        if abs(float(h_prim["p_holm"]) - float(h_paper["p_holm"])) > 1e-12:
            errors.append(f"{hid} p_holm mismatch: {h_prim['p_holm']} vs {h_paper['p_holm']}")
        if bool(h_prim["significant_holm_05"]) != bool(h_paper["sig"]):
            errors.append(f"{hid} sig mismatch: {h_prim['significant_holm_05']} vs {h_paper['sig']}")

    # Verify Table 1 M4C consistency (mean of 4 generative tasks equals reported M4C within rounding)
    for cell_name, rows in pc["table1_cells"].items():
        for row in rows:
            if row.get("m4c") in (None, "\u2014"):
                continue
            vals = [float(row[k]) for k in ("needle", "overflow", "fwe", "qa_cont")]
            expected_m4c = sum(vals) / 4.0
            reported_m4c = float(row["m4c"])
            if abs(expected_m4c - reported_m4c) > 0.002:
                errors.append(f"Table 1 {cell_name} {row['method']} M4C mismatch: {expected_m4c:.4f} vs {reported_m4c:.3f}")

    # Cross-check secondary contrasts S1-S3 and H4 hardware audit
    sec_src = secondary.get("contrasts")
    if not isinstance(sec_src, dict):
        errors.append("Missing 'contrasts' mapping in data/phase_c_secondary_and_h4.json")
        sec_src = {}
    for s_paper in pc["secondary_contrasts"]:
        sid = s_paper["id"]
        if sid not in sec_src:
            errors.append(f"Missing secondary contrast {sid} in data/phase_c_secondary_and_h4.json")
            continue
        s_prim = sec_src[sid]["primary"]
        for field_paper, field_prim in (("diff_pp", "diff"), ("ci_low_pp", "ci_low"), ("ci_high_pp", "ci_high")):
            val_prim_pp = round(float(s_prim[field_prim]) * 100.0, 2)
            if abs(val_prim_pp - float(s_paper[field_paper])) > 0.011:
                errors.append(f"Secondary {sid}.{field_paper} mismatch: {val_prim_pp} vs {s_paper[field_paper]}")
        if abs(float(s_prim["p_value"]) - float(s_paper["p_raw"])) > 1e-12:
            errors.append(f"Secondary {sid}.p_raw mismatch")

    h4_audit = secondary.get("h4_audit")
    if not isinstance(h4_audit, dict) or h4_audit.get("explicit_gb10_pass") is not True or h4_audit.get("pass_manifest_2_0x") is not False:
        errors.append("Unexpected or missing h4_audit record in data/phase_c_secondary_and_h4.json")

    if pc["phase_promotion_gate"]["decision"] != "KEEP_COUNT_REALLOC":
        errors.append(f"Unexpected H4 gate decision: {pc['phase_promotion_gate']['decision']}")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print("[PASS] context-folding.pdf SHA-256 verified:", actual_pdf)
    print("[PASS] PHASE_C_PROTOCOL_MANIFEST.json SHA-256 verified:", actual_manifest)
    print("[PASS] 4 canonical N=64 split digests verified against manifest")
    print("[PASS] source_registry.json + 3 public confirm_v08 datasets (gz + raw SHA-256) verified")
    print("[PASS] Tables 1-2 (H1-H6), secondary contrasts (S1-S3), and H4 audit cross-checked")
    for hid in ("H1", "H2", "H3", "H4", "H5", "H6"):
        h = hyp_by_id[hid]
        print(
            f"  {hid}: {h['cell']} | {h['endpoint']} | diff={h['diff_pp']:+.2f} pp "
            f"[{h['ci_low_pp']:+.2f}, {h['ci_high_pp']:+.2f}] | p_holm={h['p_holm']:.5f} | sig={h['sig']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
