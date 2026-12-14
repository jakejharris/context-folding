"""Unit & Rule-12 failure-injection tests for `benchmarks/analyze_phase_c.py` (Review P0-14)."""

from __future__ import annotations

import math

import pytest

from benchmarks.analyze_phase_c import (
    CORE_M4C_TASKS,
    RULER_MACRO6_TASKS,
    HypothesisSpec,
    analyze_paired_contrast,
    analyze_paired_ppl,
    analyze_phase_c_family,
    evaluate_phase_promotion_rule,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    paired_sign_flip_pvalue,
    verify_complete_pairing_and_fingerprints,
)


def _make_paired_cell(
    n_per_task: int = 16,
    *,
    method_a: str = "cf2_c2c_countonly_realloc",
    method_b: str = "h2o_q4_replay",
    tasks: tuple[str, ...] = CORE_M4C_TASKS,
    a_advantage: float = 0.25,
) -> list[dict]:
    records: list[dict] = []
    for t in tasks:
        for i in range(n_per_task):
            iid = f"{t}_item_{i:03d}"
            fp = f"fp_{t}_{i:03d}"
            if t == "mk_niah_overflow":
                submode = "categorical_majority" if (i % 2 == 0) else "evicted_fact"
                va = 1.0 if i < int(n_per_task * (0.5 + a_advantage)) else 0.0
                vb = 1.0 if i < int(n_per_task * 0.5) else 0.0
                ra = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_a, "score": va, "exact_match": va, "submode": submode}
                rb = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_b, "score": vb, "exact_match": vb, "submode": submode}
            elif t == "long_qa":
                # Deliberately make token_f1 different from exact_containment to prove M4C uses containment!
                va_c = 1.0 if i < int(n_per_task * (0.5 + a_advantage)) else 0.0
                vb_c = 1.0 if i < int(n_per_task * 0.5) else 0.0
                ra = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_a, "score": 0.20, "token_f1": 0.20, "exact_containment": va_c}
                rb = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_b, "score": 0.90, "token_f1": 0.90, "exact_containment": vb_c}
            elif t == "fwe_agg":
                va = 0.85 if i % 2 == 0 else 0.70
                vb = 0.55 if i % 2 == 0 else 0.60
                ra = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_a, "score": va, "top3_f1": va}
                rb = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_b, "score": vb, "top3_f1": vb}
            else:
                va = 1.0 if i < int(n_per_task * (0.5 + a_advantage)) else 0.0
                vb = 1.0 if i < int(n_per_task * 0.5) else 0.0
                ra = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_a, "score": va, "exact_match": va}
                rb = {"item_id": iid, "item_fingerprint": fp, "task": t, "method": method_b, "score": vb, "exact_match": vb}
            records.append(ra)
            records.append(rb)
    return records


def test_pairing_and_fingerprint_fail_closed_mutations() -> None:
    recs = _make_paired_cell(n_per_task=8)
    # Clean pairing succeeds
    paired = verify_complete_pairing_and_fingerprints(
        recs, method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS, expected_n_per_task=8
    )
    assert all(len(paired[t]) == 8 for t in CORE_M4C_TASKS)

    # Rule-12 Mutation 1: drop 1 record -> MUST raise ValueError (never silently average overlap!)
    with pytest.raises(ValueError, match="Incomplete pairing mismatch"):
        verify_complete_pairing_and_fingerprints(
            recs[:-1], method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS
        )

    # Rule-12 Mutation 2: corrupt item_fingerprint on 1 paired item -> MUST raise ValueError!
    bad_fp = [dict(r) for r in recs]
    bad_fp[0]["item_fingerprint"] = "tampered_fp"
    with pytest.raises(ValueError, match="item_fingerprint mismatch"):
        verify_complete_pairing_and_fingerprints(
            bad_fp, method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS
        )

    # Rule-12 Mutation 3: missing fingerprint when required -> MUST raise ValueError!
    no_fp = [dict(r) for r in recs]
    no_fp[0]["item_fingerprint"] = ""
    with pytest.raises(ValueError, match="Missing item_fingerprint"):
        verify_complete_pairing_and_fingerprints(
            no_fp, method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS
        )

    # Rule-12 Mutation 4: duplicate item_id -> MUST raise ValueError!
    with pytest.raises(ValueError, match="Duplicate item_id"):
        verify_complete_pairing_and_fingerprints(
            recs + [dict(recs[0])], method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS
        )


def test_m4c_uses_qa_containment_and_emits_loto_subtypes_mcnemar_and_exact_signflip() -> None:
    recs = _make_paired_cell(n_per_task=16, a_advantage=0.3125)
    res = analyze_paired_contrast(
        recs,
        method_a="cf2_c2c_countonly_realloc",
        method_b="h2o_q4_replay",
        tasks=CORE_M4C_TASKS,
        n_boot=10_000,
        seed=20261212,
    )
    # Primary M4C uses QA exact_containment (where A > B), while secondary Macro4-F1 uses QA token_f1 (where A < B)!
    assert res["per_task"]["long_qa"]["diff"] > 0.25
    assert res["per_task"]["long_qa"]["token_f1_diff"] == pytest.approx(-0.70)
    assert res["primary"]["diff"] > 0.20
    assert res["secondary_macro_f1"]["diff"] < res["primary"]["diff"]
    assert res["primary"]["ci_low"] < res["primary"]["diff"] < res["primary"]["ci_high"]
    assert 0.0 < res["primary"]["p_value"] < 0.01

    # All 4 leave-one-task-out estimates present!
    assert set(res["leave_one_task_out"].keys()) == {f"drop_{t}" for t in CORE_M4C_TASKS}
    # Both Overflow subtypes present with exact counts (8 each)!
    assert set(res["overflow_subtypes"].keys()) == {"categorical_majority", "evicted_fact"}
    assert res["overflow_subtypes"]["categorical_majority"]["n"] == 8
    assert res["overflow_subtypes"]["evicted_fact"]["n"] == 8
    # Exact McNemar present on binary tasks!
    for bt in ("s_niah", "mk_niah_overflow", "long_qa"):
        assert "mcnemar" in res["per_task"][bt]

    # Exact sign-flip enumeration check on small k=4 nonzero diffs all positive -> exact 2 / 2^4 = 0.125!
    sf = paired_sign_flip_pvalue([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    assert sf["method"] == "exact_enumeration"
    assert sf["p_value"] == pytest.approx(2.0 / 16.0)

    # Exact McNemar check: 6 vs 0 discordant -> 2 * (0.5)^6 = 1/32 = 0.03125
    mc = exact_mcnemar_test([1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0])
    assert mc["a_only_wins"] == 6 and mc["b_only_wins"] == 0
    assert mc["p_value"] == pytest.approx(2.0 * (0.5 ** 6))


def test_holm_bonferroni_and_h1_h6_family_and_ppl_and_promotion_rule() -> None:
    adj = holm_bonferroni_adjust([0.004, 0.01, 0.03, 0.20, 0.012, 0.50])
    # Sorted raw: 0.004 (*6=0.024), 0.01 (*5=0.050), 0.012 (*4=0.048->monotone 0.050), 0.03 (*3=0.090), 0.20 (*2=0.40), 0.50 (*1=0.50)
    assert adj[0] == pytest.approx(0.024)
    assert adj[1] == pytest.approx(0.050)
    assert adj[4] == pytest.approx(0.050)
    assert adj[2] == pytest.approx(0.090)
    assert adj[3] == pytest.approx(0.400)
    assert adj[5] == pytest.approx(0.500)

    # Build synthetic 3-cell H1-H6 family
    cell_16k = (
        _make_paired_cell(12, method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS, a_advantage=0.35)
        + _make_paired_cell(12, method_a="cf2_c2c_calibrated", method_b="cf2_c2c_countonly_realloc", tasks=CORE_M4C_TASKS, a_advantage=0.0)[:0]
    )
    # Add Phase (tie with Realloc), No-Replay pair, and RULER pair into cell_16k without duplicate item_ids
    extra_16k = []
    for r in cell_16k:
        if r["method"] == "cf2_c2c_countonly_realloc":
            r_phase = dict(r)
            r_phase["method"] = "cf2_c2c_calibrated"
            extra_16k.append(r_phase)
            r_nr = dict(r)
            r_nr["method"] = "cf2_c2c_countonly_realloc_no_replay"
            extra_16k.append(r_nr)
        if r["method"] == "h2o_q4_replay":
            r_h2o = dict(r)
            r_h2o["method"] = "h2o_q4"
            extra_16k.append(r_h2o)
    ruler_16k = _make_paired_cell(12, method_a="cf2_c2c_countonly_realloc", method_b="keydiff", tasks=RULER_MACRO6_TASKS, a_advantage=0.30)
    cell_16k_full = cell_16k + extra_16k + ruler_16k
    cell_4k = _make_paired_cell(12, method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS, a_advantage=0.30)
    cell_smol = _make_paired_cell(12, method_a="cf2_c2c_countonly_realloc", method_b="h2o_q4_replay", tasks=CORE_M4C_TASKS, a_advantage=0.25)

    fam = analyze_phase_c_family(
        {
            "qwen2_5_3b:16384": cell_16k_full,
            "qwen2_5_3b:4096": cell_4k,
            "smollm2_1_7b:4096": cell_smol,
        },
        n_boot=5_000,
        seed=20261212,
    )
    assert set(fam["hypotheses"].keys()) == {"H1", "H2", "H3", "H4", "H5", "H6"}
    for hid, hres in fam["hypotheses"].items():
        assert "p_holm" in hres["primary"]
        assert hres["primary"]["p_holm"] >= hres["primary"]["p_value"] - 1e-12

    # Since Phase == Realloc identically here, Phase promotion gate MUST reject promotion!
    assert fam["phase_promotion_gate"]["promote_phase_over_realloc"] is False
    assert fam["phase_promotion_gate"]["decision"] == "KEEP_COUNT_REALLOC"

    # Positive Phase promotion gate check when Phase genuinely beats Realloc by +5 pp with p_holm < 0.01
    fake_h4 = {
        "primary": {"diff": 0.05},
        "per_task": {"long_qa": {"diff": 0.04}},
    }
    # Rule-12 fail-closed: missing ppl_result or missing latency_ratio MUST refuse promotion!
    promo_no_ppl = evaluate_phase_promotion_rule(fake_h4, p_holm=0.005, ppl_result=None, latency_ratio=1.5)
    assert promo_no_ppl["promote_phase_over_realloc"] is False
    assert promo_no_ppl["checks"]["no_critical_ppl_regression"] is False

    promo_no_lat = evaluate_phase_promotion_rule(fake_h4, p_holm=0.005, ppl_result={"delta_nll": 0.01}, latency_ratio=None)
    assert promo_no_lat["promote_phase_over_realloc"] is False
    assert promo_no_lat["checks"]["within_latency_limit"] is False

    # All 5 criteria present & satisfied -> PROMOTE_PHASE
    promo = evaluate_phase_promotion_rule(fake_h4, p_holm=0.005, ppl_result={"delta_nll": 0.01}, latency_ratio=1.5)
    assert promo["promote_phase_over_realloc"] is True
    assert promo["decision"] == "PROMOTE_PHASE"

    # Document-level paired NLL test
    ppl_recs = []
    for i in range(12):
        ppl_recs.append({"item_id": f"ppl_{i}", "item_fingerprint": f"fp_ppl_{i}", "task": "long_ppl", "method": "a", "mean_nll": 1.60 + 0.01 * i})
        ppl_recs.append({"item_id": f"ppl_{i}", "item_fingerprint": f"fp_ppl_{i}", "task": "long_ppl", "method": "b", "mean_nll": 1.70 + 0.01 * i})
    ppl_res = analyze_paired_ppl(ppl_recs, method_a="a", method_b="b", expected_n_docs=12, n_boot=5_000)
    assert ppl_res["delta_nll"] == pytest.approx(-0.10)
    assert ppl_res["ppl_ratio_a_over_b"] == pytest.approx(math.exp(-0.10))
    assert ppl_res["p_value"] < 0.001


def _make_h4_cell(
    n_per_task: int,
    *,
    n_ppl: int | None = None,
    split: str = "confirm_v08",
    model: str = "Qwen/Qwen2.5-3B-Instruct",
    target_length: int = 16384,
    budget_pct: float = 12.5,
    wall_sec_a: float = 1.4,
    wall_sec_b: float = 1.0,
    device_a: str | None = "NVIDIA A100-SXM4-80GB",
    device_b: str | None = "NVIDIA A100-SXM4-80GB",
    use_wall_sec: bool = True,
) -> list[dict]:
    n_docs = n_per_task if n_ppl is None else n_ppl
    recs = _make_paired_cell(
        n_per_task,
        method_a="cf2_c2c_calibrated",
        method_b="cf2_c2c_countonly_realloc",
        tasks=CORE_M4C_TASKS,
        a_advantage=0.35,
    )
    for r in recs:
        r["split"] = split
        r["model"] = model
        r["target_length"] = target_length
        r["budget_pct"] = budget_pct
        is_a = r["method"] == "cf2_c2c_calibrated"
        if use_wall_sec:
            r["wall_sec"] = wall_sec_a if is_a else wall_sec_b
        else:
            r["wall_s"] = wall_sec_a if is_a else wall_sec_b
        dev = device_a if is_a else device_b
        if dev is not None:
            r["device_name"] = dev

    for i in range(n_docs):
        for m, nll, ws, dev in (
            ("cf2_c2c_calibrated", 1.50 + 0.001 * i, wall_sec_a, device_a),
            ("cf2_c2c_countonly_realloc", 1.52 + 0.001 * i, wall_sec_b, device_b),
        ):
            rec = {
                "item_id": f"long_ppl_item_{i:03d}",
                "item_fingerprint": f"fp_long_ppl_{i:03d}",
                "task": "long_ppl",
                "method": m,
                "mean_nll": nll,
                "split": split,
                "model": model,
                "target_length": target_length,
                "budget_pct": budget_pct,
                "wall_sec": ws,
            }
            if dev is not None:
                rec["device_name"] = dev
            recs.append(rec)
    return recs


def test_p0_1_h4_real_wall_sec_promotes_and_disjoint_or_mismatched_hw_fails_closed() -> None:
    """Review P0-1 Rule-12 tests: real `wall_sec` promotes; `wall_s`, disjoint subsets, and HW mismatch fail closed."""
    from benchmarks.analyze_phase_c import DEFAULT_PHASE_C_HYPOTHESES

    h4 = next(h for h in DEFAULT_PHASE_C_HYPOTHESES if h.hid == "H4")

    # (a) Real `wall_sec` with matched hardware & all 5 criteria satisfied -> PROMOTE_PHASE!
    good_cell = _make_h4_cell(n_per_task=16, wall_sec_a=1.5, wall_sec_b=1.0)
    res_good = analyze_phase_c_family({h4.cell_key: good_cell}, hypotheses=[h4], n_boot=2_000, seed=20261212)
    gate = res_good["phase_promotion_gate"]
    assert gate["promote_phase_over_realloc"] is True
    assert gate["decision"] == "PROMOTE_PHASE"
    assert gate["h4_latency_ratio"] == pytest.approx(1.5)
    assert all(gate["checks"].values())

    # (a2) Legacy wrong field `wall_s` (missing `wall_sec`) MUST fail closed (never silently fallback)!
    wrong_field_cell = _make_h4_cell(n_per_task=16, use_wall_sec=False)
    res_wrong = analyze_phase_c_family({h4.cell_key: wrong_field_cell}, hypotheses=[h4], n_boot=2_000, seed=20261212)
    assert res_wrong["phase_promotion_gate"]["promote_phase_over_realloc"] is False
    assert res_wrong["phase_promotion_gate"]["checks"]["within_latency_limit"] is False

    # (b) Equal-sized DISJOINT timing subsets (A has wall_sec on even items, B on odd items) MUST fail closed!
    disjoint_cell = [dict(r) for r in good_cell]
    for r in disjoint_cell:
        if r["task"] == "long_ppl":
            continue
        idx = int(str(r["item_id"]).rsplit("_", 1)[-1])
        if r["method"] == h4.method_a and idx % 2 == 1:
            r.pop("wall_sec", None)
        elif r["method"] == h4.method_b and idx % 2 == 0:
            r.pop("wall_sec", None)
    res_disjoint = analyze_phase_c_family({h4.cell_key: disjoint_cell}, hypotheses=[h4], n_boot=2_000, seed=20261212)
    assert res_disjoint["phase_promotion_gate"]["promote_phase_over_realloc"] is False
    assert res_disjoint["phase_promotion_gate"]["checks"]["within_latency_limit"] is False
    assert res_disjoint["phase_promotion_gate"]["h4_latency_ratio"] is None

    # (b2) Mismatched hardware (`device_name` differs between method_a and method_b) MUST fail closed!
    hw_mismatch_cell = _make_h4_cell(
        n_per_task=16,
        device_a="NVIDIA A100-SXM4-80GB",
        device_b="NVIDIA L4",
    )
    res_hw = analyze_phase_c_family({h4.cell_key: hw_mismatch_cell}, hypotheses=[h4], n_boot=2_000, seed=20261212)
    assert res_hw["phase_promotion_gate"]["promote_phase_over_realloc"] is False
    assert res_hw["phase_promotion_gate"]["checks"]["within_latency_limit"] is False
    assert res_hw["phase_promotion_gate"]["latency_check_meta"]["hardware_ok"] is False

    # (b3) Non-positive or NaN wall_sec on a single item MUST fail closed!
    bad_val_cell = [dict(r) for r in good_cell]
    bad_val_cell[0]["wall_sec"] = 0.0
    res_zero = analyze_phase_c_family({h4.cell_key: bad_val_cell}, hypotheses=[h4], n_boot=2_000, seed=20261212)
    assert res_zero["phase_promotion_gate"]["checks"]["within_latency_limit"] is False


def test_p0_2_manifest_enforces_cardinality_and_cell_provenance() -> None:
    """Review P0-2 Rule-12 tests: manifest rejects symmetric N=64 truncation, truncated long_ppl, and wrong split/model/budget."""
    from benchmarks.analyze_phase_c import DEFAULT_PHASE_C_HYPOTHESES

    h4 = next(h for h in DEFAULT_PHASE_C_HYPOTHESES if h.hid == "H4")
    manifest = {
        "schema": "phase_c_protocol_manifest_v1",
        "sample_sizes": {
            "confirmatory_n_per_task_verified_in_manifest": 128,
            "verified_power_tiers": [64, 128],
        },
        "cell_specs": {
            "qwen2_5_3b:16384": {
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "split": "confirm_v08",
                "target_length": 16384,
                "budget_pct": 12.5,
                "expected_n_per_task": 128,
                "expected_n_docs": 128,
            }
        },
    }

    # Exact N=128 + confirm_v08 + exact model/length/budget passes and promotes cleanly!
    full_128 = _make_h4_cell(n_per_task=128, n_ppl=128)
    ok_res = analyze_phase_c_family(
        {h4.cell_key: full_128}, hypotheses=[h4], manifest=manifest, n_boot=1_000, seed=20261212
    )
    assert ok_res["manifest_enforced"] is True
    assert ok_res["phase_promotion_gate"]["promote_phase_over_realloc"] is True

    # (c) Symmetrically truncated N=64 when manifest requires 128 MUST raise ValueError!
    trunc_64 = _make_h4_cell(n_per_task=64, n_ppl=64)
    with pytest.raises(ValueError, match="Cardinality mismatch"):
        analyze_phase_c_family(
            {h4.cell_key: trunc_64}, hypotheses=[h4], manifest=manifest, n_boot=1_000, seed=20261212
        )

    # (c2) Explicit verified power_tier=64 accepts exact N=64 (and still rejects N=32!)
    ok_64 = analyze_phase_c_family(
        {h4.cell_key: trunc_64}, hypotheses=[h4], manifest=manifest, power_tier=64, n_boot=1_000, seed=20261212
    )
    assert ok_64["manifest_enforced"] is True
    with pytest.raises(ValueError, match="Cardinality mismatch"):
        analyze_phase_c_family(
            {h4.cell_key: _make_h4_cell(n_per_task=32, n_ppl=32)},
            hypotheses=[h4],
            manifest=manifest,
            power_tier=64,
            n_boot=1_000,
            seed=20261212,
        )

    # (c3) Generative N=128 OK, but long_ppl truncated to 64 -> MUST raise ValueError!
    trunc_ppl = _make_h4_cell(n_per_task=128, n_ppl=64)
    with pytest.raises(ValueError, match="Cardinality mismatch on task='long_ppl'"):
        analyze_phase_c_family(
            {h4.cell_key: trunc_ppl}, hypotheses=[h4], manifest=manifest, n_boot=1_000, seed=20261212
        )

    # (d) Wrong split (`split="val"`) MUST raise ValueError!
    wrong_split = _make_h4_cell(n_per_task=128, n_ppl=128, split="val")
    with pytest.raises(ValueError, match="split mismatch"):
        analyze_phase_c_family(
            {h4.cell_key: wrong_split}, hypotheses=[h4], manifest=manifest, n_boot=1_000, seed=20261212
        )

    # (d2) Wrong model / length / budget_pct MUST raise ValueError!
    with pytest.raises(ValueError, match="model mismatch"):
        analyze_phase_c_family(
            {h4.cell_key: _make_h4_cell(n_per_task=128, n_ppl=128, model="HuggingFaceTB/SmolLM2-1.7B-Instruct")},
            hypotheses=[h4],
            manifest=manifest,
            n_boot=1_000,
            seed=20261212,
        )
    with pytest.raises(ValueError, match="target_length mismatch"):
        analyze_phase_c_family(
            {h4.cell_key: _make_h4_cell(n_per_task=128, n_ppl=128, target_length=4096)},
            hypotheses=[h4],
            manifest=manifest,
            n_boot=1_000,
            seed=20261212,
        )
    with pytest.raises(ValueError, match="budget_pct mismatch"):
        analyze_phase_c_family(
            {h4.cell_key: _make_h4_cell(n_per_task=128, n_ppl=128, budget_pct=15.0)},
            hypotheses=[h4],
            manifest=manifest,
            n_boot=1_000,
            seed=20261212,
        )

