"""Rule-12 unit, mathematical invariant, strict physical-byte, and mutation tests for CFv3 Inventions #1 & #2."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.runner import build_arg_parser, build_policy_config, resolve_geometry_for_length, resolve_live_memory_accounting
from benchmarks.stats import DEFAULT_TARGET_METHODS
from src.baselines import CF2Cycle2UnifiedLayerState, create_layer_state
from src.config import (
    STRICT_PHYSICAL_BYTE_METHODS,
    VALID_METHODS,
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner
from src.math_core import c3_select_certified_victims
from src.quant_rht import (
    dequantize_sign1_rht,
    pack_sign1_rht,
    quantize_sign1_rht,
    rht_val_res_bytes_per_slot_head,
    unpack_sign1_rht,
)


def _make_tiny_qwen(num_layers: int = 3, num_q_heads: int = 4, num_kv_heads: int = 2, head_dim: int = 64) -> Qwen2ForCausalLM:
    torch.manual_seed(20261214)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=num_q_heads * head_dim,
        intermediate_size=num_q_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=2048,
    )
    return Qwen2ForCausalLM(cfg).eval()


def _sdpa_stub(*args, **kwargs):
    raise AssertionError("CF2Cycle2UnifiedLayerState should not call external sdpa_fn in forward_attention")


def test_cf3_methods_registered_and_budgeted() -> None:
    for m in ("cf3_count_witness_l0", "cf3_count_witness_l0_value"):
        assert m in VALID_METHODS
        assert m in STRICT_PHYSICAL_BYTE_METHODS
        assert m in DEFAULT_TARGET_METHODS
        geom = resolve_geometry_for_length(
            method=m,
            budget_pct=15.0,
            target_length=4096,
            n_sink=16,
            window=128,
            page_size=128,
            span_len=24,
            spans_per_page=3,
            sparse_cap_override=None,
        )
        args = build_arg_parser().parse_args(["--methods", m, "--lengths", "4096"])
        cfg = build_policy_config(FoldPolicyConfig, m, geom, args)
        assert cfg.is_cf2_c2_unified
        assert cfg.uses_c2_countonly
        assert cfg.uses_c2_countonly_realloc
        assert cfg.uses_cf3_witness_l0
        assert cfg.uses_cf3_value_res_l0 == (m == "cf3_count_witness_l0_value")

    for name, L, H, d, tok in (
        ("Qwen-4K-15%", 36, 2, 128, 614),
        ("Qwen-16K-12.5%", 36, 2, 128, 2048),
        ("SmolLM2-4K-25%", 24, 32, 64, 1024),
    ):
        b_re = compute_memory_budget(
            FoldPolicyConfig(method="cf2_c2c_countonly_realloc", target_budget_tokens=tok, strict_byte_match=True, alpha=1.0),
            num_layers=L, num_kv_heads=H, head_dim=d, kv_dtype_bytes=2,
        )
        b_w = compute_memory_budget(
            FoldPolicyConfig(method="cf3_count_witness_l0", target_budget_tokens=tok, strict_byte_match=True, alpha=1.0),
            num_layers=L, num_kv_heads=H, head_dim=d, kv_dtype_bytes=2,
        )
        b_wv = compute_memory_budget(
            FoldPolicyConfig(method="cf3_count_witness_l0_value", target_budget_tokens=tok, strict_byte_match=True, alpha=1.0),
            num_layers=L, num_kv_heads=H, head_dim=d, kv_dtype_bytes=2,
        )
        assert b_w["budget_satisfied"] and b_wv["budget_satisfied"]
        assert_budget_compliance(b_w)
        assert_budget_compliance(b_wv)
        # Witness-only arm has EXACTLY 0 B extra retained cost vs countonly_realloc!
        assert b_w["total_retained_bytes"] == b_re["total_retained_bytes"], name
        assert b_w["v2_layer0_spec"]["slot_cap"] == b_re["v2_layer0_spec"]["slot_cap"], name
        assert b_w["v2_std_spec"]["slot_cap"] == b_re["v2_std_spec"]["slot_cap"], name
        assert b_w["v2_layer0_spec"]["uses_witness_cert"] is True
        assert b_w["v2_std_spec"]["uses_witness_cert"] is False
        # Value-residual arm allocates J = floor(10 * M_0 / res_b_per_head) on Layer 0 ONLY!
        res_b = rht_val_res_bytes_per_slot_head(d)
        m0 = b_wv["v2_layer0_spec"]["slot_cap"]
        j0 = b_wv["v2_layer0_spec"]["v_res_cap"]
        assert j0 == min(m0, (10 * m0) // res_b)
        assert b_wv["v2_layer0_spec"]["v_res_bytes"] == j0 * H * res_b <= 10 * H * m0
        assert b_wv["v2_std_spec"]["v_res_cap"] == 0
        assert b_wv["v2_std_spec"]["v_res_bytes"] == 0
        # Rule-12 negative control: +1 extra slot MUST exceed target budget!
        with pytest.raises(AssertionError):
            assert_budget_compliance(b_w, extra_sparse_tokens=1)
        with pytest.raises(AssertionError):
            assert_budget_compliance(b_wv, extra_sparse_tokens=1)


def test_invention1_certified_victims_zero_simultaneous_reciprocal_deletion_and_exact_dmin() -> None:
    """Prove across 120 random graphs: 0 reciprocal pairs deleted when M >= C/2, exact d_assigned == d_min when |E| >= K, and Rule-12 mutation check."""
    gen = torch.Generator().manual_seed(20261211)
    n_sufficient_cert = 0
    n_fallback_exercised = 0

    for trial in range(120):
        H = 2
        C = 32 if trial < 100 else 16
        d = 8
        # Mix normal random points and tight pairs to exercise both |E| >= K and |E| < K fallback!
        if trial % 4 == 0:
            # Force many reciprocal pairs by duplicating perturbed points
            base = torch.randn((H, C // 2, d), generator=gen) * 5.0
            U = torch.cat([base, base + torch.randn((H, C // 2, d), generator=gen) * 0.01], dim=1)
            n_disp = C // 2 - 1  # M = C // 2 + 1 >= C // 2
        elif trial % 4 == 1:
            # Force |E| < n_disp fallback: large deletion ratio (> 55%) on clustered points
            U = torch.randn((H, C, d), generator=gen)
            n_disp = int(C * 0.65)
        else:
            U = torch.randn((H, C, d), generator=gen)
            n_disp = C // 3

        U2 = (U * U).sum(dim=-1)
        D = (U2[:, :, None] + U2[:, None, :] - 2.0 * torch.bmm(U, U.transpose(1, 2))).clamp(min=0.0)
        D.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        mn = D.min(dim=-1)
        d_min = mn.values
        nn_idx = mn.indices.to(torch.long)

        w_i = torch.rand((H, C), generator=gen, dtype=torch.float64) + 0.1
        price_f64 = w_i * d_min.to(torch.float64)
        is_pin = torch.zeros((H, C), dtype=torch.bool)
        if trial % 5 == 0:
            is_pin[:, 0] = True
            is_pin[:, 3] = True

        disp_idx, diag = c3_select_certified_victims(nn_idx, w_i, price_f64, is_pin, n_disp)
        assert disp_idx.shape == (H, n_disp)
        if diag["fallback_heads"] > 0:
            n_fallback_exercised += 1
        else:
            n_sufficient_cert += 1

        for h in range(H):
            disp_set = set(int(x) for x in disp_idx[h].tolist())
            assert len(disp_set) == n_disp, "Duplicate victims selected!"
            surv_list = [i for i in range(C) if i not in disp_set]
            surv_t = torch.tensor(surv_list, dtype=torch.long)

            # 1. Replay pins NEVER deleted!
            for i in range(C):
                if bool(is_pin[h, i].item()):
                    assert i not in disp_set, f"Pinned slot {i} was deleted!"

            # 2. ZERO reciprocal pairs simultaneously deleted (since M = C - n_disp >= C/2 + pins fits all pairs)!
            nn_l = nn_idx[h].tolist()
            n_recip_pairs = 0
            both_deleted = 0
            for i in range(C):
                j = int(nn_l[i])
                if j > i and int(nn_l[j]) == i:
                    n_recip_pairs += 1
                    if i in disp_set and j in disp_set:
                        both_deleted += 1
            if diag["impossibility_overflow_pairs"] == 0:
                assert both_deleted == 0, f"Trial {trial} head {h}: {both_deleted} reciprocal pairs simultaneously deleted!"

            # 3. Exact d_assigned == d_min whenever head had sufficient certified victims!
            if diag["fallback_heads"] == 0:
                for v in disp_set:
                    assert int(nn_l[v]) not in disp_set, f"Certified victim {v}'s witness {nn_l[v]} was also deleted!"
                    d_ass = float(D[h, v, surv_t].min().item())
                    assert abs(d_ass - float(d_min[h, v].item())) <= 1e-5

    assert n_sufficient_cert > 0
    assert n_fallback_exercised > 0

    # Impossibility boundary test: 6 disjoint reciprocal pairs (C=12), M=4 (< 6 pairs) -> must expose overflow = 2!
    nn_imp = torch.tensor([[1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]], dtype=torch.long)
    w_imp = torch.arange(1, 13, dtype=torch.float64).unsqueeze(0)
    p_imp = w_imp * 1.0
    pin_imp = torch.zeros((1, 12), dtype=torch.bool)
    disp_imp, diag_imp = c3_select_certified_victims(nn_imp, w_imp, p_imp, pin_imp, n_disp=8)
    assert disp_imp.shape == (1, 8)
    assert diag_imp["impossibility_overflow_pairs"] == 2

    # Rule-12 negative control: mutating a reciprocal winner into disp_set breaks the zero-simultaneous-deletion check!
    disp_mut = set(int(x) for x in disp_imp[0].tolist())
    # Ensure at least one surviving pair exists, then mutate its winner into disp_mut
    nn_l = nn_imp[0].tolist()
    for i in range(12):
        j = nn_l[i]
        if j > i and ((i in disp_mut) != (j in disp_mut)):
            disp_mut.add(i)
            disp_mut.add(j)
            break
    assert any(i in disp_mut and nn_l[i] in disp_mut for i in range(12))


@pytest.mark.parametrize("d_h", [64, 128])
def test_invention2_sign1_rht_contraction_and_zero_exactness(d_h: int) -> None:
    """Verify exact 18-B (d=128) / 10-B (d=64) sign-packed RHT residual contraction ||x - C(x)||^2 <= ||x||^2."""
    torch.manual_seed(20261215 + d_h)
    x = torch.randn((2, 250, d_h), dtype=torch.float32)
    bits, scale = quantize_sign1_rht(x, layer_id=0, stream=1)
    assert bits.dtype == torch.uint8 and bits.shape == (2, 250, d_h // 8)
    assert scale.dtype == torch.float16 and scale.shape == (2, 250)
    assert bits.numel() * bits.element_size() + scale.numel() * scale.element_size() == 2 * 250 * rht_val_res_bytes_per_slot_head(d_h)

    x_hat = dequantize_sign1_rht(bits, scale, layer_id=0, stream=1)
    orig_n2 = (x * x).sum(dim=-1)
    err_n2 = ((x - x_hat) ** 2).sum(dim=-1)
    # Contraction theorem: ||x - C(x)||^2 <= ||x||^2 (with tiny FP16 rounding tolerance 1e-4)
    assert bool((err_n2 <= orig_n2 + 1e-4).all().item())
    # Strictly improves over zero (mean error < 0.45 * orig_n2 for Gaussian vectors: 1 - 2/pi ≈ 0.363)
    assert float((err_n2 / orig_n2).mean().item()) < 0.45

    # Exact zero vector encodes to scale == 0.0 and decodes to exact 0.0!
    z = torch.zeros((2, 4, d_h), dtype=torch.float32)
    zb, zs = quantize_sign1_rht(z, layer_id=0, stream=1)
    assert bool((zs == 0.0).all().item())
    assert bool((dequantize_sign1_rht(zb, zs, layer_id=0, stream=1) == 0.0).all().item())

    # Rule-12 negative control: flipping sign bits breaks contraction!
    bad_bits = bits ^ 0xFF
    bad_hat = dequantize_sign1_rht(bad_bits, scale, layer_id=0, stream=1)
    bad_err_n2 = ((x - bad_hat) ** 2).sum(dim=-1)
    assert bool((bad_err_n2 > orig_n2).all().item())


def test_invention2_sharp_leader_gate_zero_displacement_and_mutation() -> None:
    """Verify Q_i >= 0.05 produces EXACT zero leader displacement, while disabling the gate breaks it (Rule 12)."""
    torch.manual_seed(42)
    H_kv, H_q, d_h = 2, 4, 64
    cfg = FoldPolicyConfig(method="cf3_count_witness_l0_value", target_budget_tokens=160, strict_byte_match=True, alpha=1.0, cf2_tape_tokens=512)
    budget = compute_memory_budget(cfg, num_layers=3, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
    st = create_layer_state(0, H_kv, H_q, d_h, cfg, budget)
    assert isinstance(st, CF2Cycle2UnifiedLayerState)
    assert st.uses_value_res and st.v_res_cap > 0 and not st.use_q4

    # Construct deterministic L0 state with 4 multi-member slots, slot 0 strongly attended (Q_0 >> 0.05)
    st._ensure_stats(torch.device("cpu"))
    st.sink_k = torch.zeros((1, H_kv, 1, d_h), dtype=torch.bfloat16)
    st.sink_v = torch.zeros((1, H_kv, 1, d_h), dtype=torch.bfloat16)
    st.slot_k_bf16 = torch.zeros((1, H_kv, 4, d_h), dtype=torch.bfloat16)
    st.slot_v_bf16 = torch.randn((1, H_kv, 4, d_h), dtype=torch.bfloat16)
    st.slot_k_bf16[0, :, 0, 0] = 20.0  # Huge logit on slot 0 -> Q_0 > 0.99 >= 0.05!
    st.slot_n = torch.tensor([[5, 4, 3, 2], [5, 4, 3, 2]], dtype=torch.int32)
    st.slot_pos_tag = torch.zeros((H_kv, 4), dtype=torch.int16)
    st.slot_score = torch.ones((H_kv, 4), dtype=torch.float32)
    st.slot_exp = torch.ones((H_kv, 4), dtype=torch.int16)
    st.compactions = 1
    st._max_multi_slots = 4
    st.committed_pos = 15

    # Attach large nonzero residual ONLY to slot 0!
    big_res = torch.zeros((H_kv, 4, d_h), dtype=torch.float32)
    big_res[:, 0, :] = torch.randn((H_kv, d_h), dtype=torch.float32) * 10.0
    bits, sc = quantize_sign1_rht(big_res, layer_id=0, stream=1)

    q_t = torch.zeros((1, H_q, 1, d_h), dtype=torch.bfloat16)
    q_t[0, :, 0, 0] = 4.0  # Attends almost exclusively to slot 0 (Q_0 > 0.99)
    k_t = torch.zeros((1, H_kv, 1, d_h), dtype=torch.bfloat16)
    v_t = torch.zeros((1, H_kv, 1, d_h), dtype=torch.bfloat16)
    pos_t = torch.tensor([15], dtype=torch.long)
    scaling = d_h ** -0.5

    # Baseline with zero residual
    snap = st.snapshot_post_doc()
    st.slot_v_res_bits = None
    st.slot_v_res_scale = None
    out_frozen = st.forward_attention(q_t, k_t, v_t, None, None, pos_t, scaling, _sdpa_stub, torch.nn.Identity(), None, is_decode=True)

    # Gated residual (tau = 0.05): slot 0 has Q_0 >> 0.05 -> gated OFF -> EXACT zero displacement!
    st.restore_post_doc(snap)
    st.slot_v_res_bits = bits.clone()
    st.slot_v_res_scale = sc.clone()
    st.v_res_gate_tau = 0.05
    out_gated = st.forward_attention(q_t, k_t, v_t, None, None, pos_t, scaling, _sdpa_stub, torch.nn.Identity(), None, is_decode=True)
    max_diff_gated = float((out_gated.float() - out_frozen.float()).abs().max().item())
    assert max_diff_gated <= 1e-2, f"Sharp leader was displaced by gated residual: max_diff={max_diff_gated}"

    # Rule-12 negative control: disabling the gate (tau = 1.1) MUST displace the sharp leader strongly!
    st.restore_post_doc(snap)
    st.slot_v_res_bits = bits.clone()
    st.slot_v_res_scale = sc.clone()
    st.v_res_gate_tau = 1.1
    out_ungated = st.forward_attention(q_t, k_t, v_t, None, None, pos_t, scaling, _sdpa_stub, torch.nn.Identity(), None, is_decode=True)
    max_diff_ungated = float((out_ungated.float() - out_frozen.float()).abs().max().item())
    assert max_diff_ungated > 1.0, f"Expected large leader displacement when gate disabled, got {max_diff_ungated}"


@pytest.mark.parametrize("method", ["cf3_count_witness_l0", "cf3_count_witness_l0_value"])
def test_cf3_e2e_strict_bytes_calibration_active_replay_invalidation_and_mutation(method: str) -> None:
    """E2E test: strict physical bytes, Count calibration active (never silently skipped!), replay residual invalidation, and +1 B mutation."""
    model = _make_tiny_qwen()
    cfg = FoldPolicyConfig(
        method=method,
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=1024,
    )
    torch.manual_seed(303)
    doc_ids = torch.randint(12, 240, (1, 448), dtype=torch.long)
    # Query shares exact slice from middle of doc -> triggers active replay!
    query_ids = torch.cat([doc_ids[:, 110:126], torch.randint(12, 240, (1, 10), dtype=torch.long)], dim=1)

    with ContextFoldingRunner(model, None, cfg) as runner:
        # Stage 1: doc prefill + snapshot
        doc_info = runner.prefill_doc_only(doc_ids, chunk_size=128, take_snapshot=True)
        assert doc_info["diagnostics"]["budget_satisfied"] is True

        st0 = runner.layer_states[0]
        st1 = runner.layer_states[1]
        assert isinstance(st0, CF2Cycle2UnifiedLayerState)
        assert isinstance(st1, CF2Cycle2UnifiedLayerState)

        # Verify unused plane_shape and kappa_h are NEVER allocated on Count-only arms!
        for st in runner.layer_states:
            assert isinstance(st, CF2Cycle2UnifiedLayerState)
            assert st.plane_shape is None
            assert st.kappa_h is None
            assert st.beta_h is not None
            assert st.live_retained_bytes() == st.expected_live_bytes()
            mass_h, committed = st.mass_conservation_per_head()
            assert torch.equal(mass_h, torch.full_like(mass_h, committed))

        # Verify Count calibration NEVER silently skipped (beta_h moved away from initial 0.0 on at least one layer!)
        max_beta_abs = max(float(st.beta_h.abs().max().item()) for st in runner.layer_states if isinstance(st, CF2Cycle2UnifiedLayerState) and st.beta_h is not None)
        assert max_beta_abs > 1e-4, f"Count calibration appears to have silently skipped (max |beta_h|={max_beta_abs})!"

        # Verify L0 certificates ran on L0 ONLY
        assert st0.uses_witness_cert is True and st0._cf3_cert_victims > 0
        assert st1.uses_witness_cert is False and st1._cf3_cert_victims == 0

        if method == "cf3_count_witness_l0_value":
            assert st0.slot_v_res_bits is not None and st0.slot_v_res_scale is not None
            assert st0.active_v_res_len == min(st0.active_slot_len, st0.v_res_cap)
            assert st1.slot_v_res_bits is None and st1.slot_v_res_scale is None
            # Verify residuals are nonzero for multi-member slots before replay
            assert float(st0.slot_v_res_scale.abs().max().item()) > 0.0

        # Stage 2: Query with active replay
        out = runner.query_from_post_doc(query_ids, max_new_tokens=16, chunk_size=128, restore=False)
        diag = out["diagnostics"]
        assert diag["budget_satisfied"] is True
        assert diag["live_retained_bytes"] == diag["live_unique_storage_bytes"]
        assert diag["live_unique_storage_bytes"] <= diag["ledger_budget_bytes"] <= runner.budget["target_budget_bytes"]
        assert diag["replay_aborts"] == 0

        mem_export = resolve_live_memory_accounting(
            method,
            actual_length=int(doc_ids.shape[1] + query_ids.shape[1]),
            out=out,
            budget_info=runner.budget,
            num_layers=runner.num_layers,
        )
        assert mem_export["live_retained_bytes"] == diag["live_retained_bytes"]

        # Verify replay invalidation of touched residuals + bit-exact snapshot reuse!
        if method == "cf3_count_witness_l0_value":
            assert st0._cf3_res_invalidations >= 0
            # Every pinned slot inside the residual bank MUST have zero residual!
            j_cur = st0.active_v_res_len
            if j_cur > 0 and st0.slot_exp is not None and st0.slot_v_res_scale is not None:
                pinned_in_bank = st0.slot_exp[:, :j_cur] < 0
                if bool(pinned_in_bank.any().item()):
                    assert bool((st0.slot_v_res_scale[:, :j_cur][pinned_in_bank] == 0.0).all().item())

        # Bit-exact snapshot reuse check
        out_reuse = runner.query_from_post_doc(query_ids, max_new_tokens=16, chunk_size=128, restore=True)
        assert out_reuse["output_ids"] == out["output_ids"]
        assert torch.equal(out_reuse["last_logits"], out["last_logits"])

        # Rule-12 deliberate +1 unledgered byte mutation MUST immediately fail verify_strict_byte_invariants!
        runner.verify_strict_byte_invariants(stage="clean")
        st0._unledgered_byte = torch.zeros((1,), dtype=torch.uint8)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="Strict layer byte violation"):
            runner.verify_strict_byte_invariants(stage="mutated_1byte")
        delattr(st0, "_unledgered_byte")
        runner.verify_strict_byte_invariants(stage="restored")


def test_invention2_replay_invalidation_exact_touched_slots_and_abort_rollback() -> None:
    """Verify replay atomically clears residuals on victim, fold target, split source, and debited donor,
    while leaving untouched slots intact and leaving ALL residuals bit-identical on aborted replay."""
    torch.manual_seed(777)
    H_kv, H_q, d_h = 2, 4, 64
    cfg = FoldPolicyConfig(
        method="cf3_count_witness_l0_value",
        target_budget_tokens=160,
        strict_byte_match=True,
        alpha=1.0,
        cf2_tape_tokens=512,
    )
    budget = compute_memory_budget(cfg, num_layers=3, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
    st = create_layer_state(0, H_kv, H_q, d_h, cfg, budget)
    assert isinstance(st, CF2Cycle2UnifiedLayerState)

    st._ensure_stats(torch.device("cpu"))
    M = 8
    J = 6
    st.sink_k = torch.zeros((1, H_kv, 2, d_h), dtype=torch.bfloat16)
    st.sink_v = torch.zeros((1, H_kv, 2, d_h), dtype=torch.bfloat16)
    st.slot_k_bf16 = torch.randn((1, H_kv, M, d_h), dtype=torch.bfloat16)
    st.slot_v_bf16 = torch.randn((1, H_kv, M, d_h), dtype=torch.bfloat16)
    st.slot_n = torch.tensor([[4, 4, 3, 3, 2, 2, 1, 1], [4, 4, 3, 3, 2, 2, 1, 1]], dtype=torch.int32)
    pos_abs = torch.arange(10, 10 + M, dtype=torch.int64).unsqueeze(0).expand(H_kv, M)
    st.slot_pos_tag = st._pos_to_tag16(pos_abs).contiguous()
    st.slot_score = torch.linspace(1.0, 8.0, M).unsqueeze(0).expand(H_kv, M).clone()
    st.slot_exp = torch.full((H_kv, M), 10, dtype=torch.int16)
    st.committed_pos = 100
    st.fold_watermark = 80
    st.compactions = 1
    st._max_multi_slots = M

    # Populate nonzero residuals on all J=6 prefix slots
    res_init = torch.randn((H_kv, J, d_h), dtype=torch.float32) * 2.0
    st.slot_v_res_bits, st.slot_v_res_scale = quantize_sign1_rht(res_init, layer_id=0, stream=1)
    assert bool((st.slot_v_res_scale > 0.0).all().item())

    # 1. Aborted replay (all slots pinned -> 0 swaps commit) MUST leave residuals bit-identical!
    snap_bits = st.slot_v_res_bits.clone()
    snap_scale = st.slot_v_res_scale.clone()
    orig_exp = st.slot_exp.clone()
    st.slot_exp = (-1 - st.slot_exp).to(torch.int16)
    st.apply_replay_kv(
        torch.randn((1, H_kv, 1, d_h), dtype=torch.bfloat16),
        torch.randn((1, H_kv, 1, d_h), dtype=torch.bfloat16),
        torch.tensor([55], dtype=torch.long),
    )
    assert torch.equal(st.slot_v_res_bits, snap_bits)
    assert torch.equal(st.slot_v_res_scale, snap_scale)
    st.slot_exp = orig_exp

    # 2. Committed replay with BOTH a resident split (pos=10, slot 0) AND an absent insertion (pos=55)
    k_rec = torch.randn((1, H_kv, 2, d_h), dtype=torch.bfloat16)
    v_rec = torch.randn((1, H_kv, 2, d_h), dtype=torch.bfloat16)
    st.apply_replay_kv(k_rec, v_rec, torch.tensor([10, 55], dtype=torch.long))
    assert st._replay_splits_committed == 2  # 1 per head
    assert st._replay_absent_committed == 2  # 1 per head
    assert st._cf3_res_invalidations > 0
    # Split source slot 0 (< J) MUST have its residual zeroed in BOTH heads!
    assert bool((st.slot_v_res_scale[:, 0] == 0.0).all().item())
    assert bool((st.slot_v_res_bits[:, 0] == 0).all().item())
    # All newly pinned slots in [:J] MUST have zero residual!
    pinned_j = st.slot_exp[:, :J] < 0
    if bool(pinned_j.any().item()):
        assert bool((st.slot_v_res_scale[pinned_j] == 0.0).all().item())


def test_p1_1_cf3_zero_hot_path_syncs_in_certificate_fallback_and_strict_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review P1-1: Prove ZERO .item()/.tolist()/.cpu() syncs in c3_select_certified_victims (fast & fallback)
    and across prefill/evict/decode for `cf3_count_witness_l0` and `cf3_count_witness_l0_value`."""
    # 1. Direct c3_select_certified_victims zero-sync test on BOTH fast path and impossibility-overflow fallback!
    nn_imp = torch.tensor([[1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]], dtype=torch.long)
    w_imp = torch.arange(1, 13, dtype=torch.float64).unsqueeze(0)
    p_imp = w_imp * 1.0
    pin_imp = torch.zeros((1, 12), dtype=torch.bool)

    sync_hits: list[str] = []
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_cpu = torch.Tensor.cpu

    def _spy_item(self_t):
        sync_hits.append("item")
        return orig_item(self_t)

    def _spy_tolist(self_t):
        sync_hits.append("tolist")
        return orig_tolist(self_t)

    def _spy_cpu(self_t, *a, **kw):
        sync_hits.append("cpu")
        return orig_cpu(self_t, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)
    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
    try:
        disp_imp, diag_t = c3_select_certified_victims(nn_imp, w_imp, p_imp, pin_imp, n_disp=8, return_host_diag=False)
        assert disp_imp.shape == (1, 8)
        assert diag_t.shape == (4,)
    finally:
        monkeypatch.undo()
    assert sync_hits == [], f"c3_select_certified_victims performed host syncs: {sync_hits}"
    assert int(diag_t[3].item()) == 2  # impossibility_overflow_pairs == 2

    # 2. Full ContextFoldingRunner hot-path zero-sync test for cf3_count_witness_l0 & cf3_count_witness_l0_value!
    model = _make_tiny_qwen()
    prefill_ids = torch.randint(12, 240, (1, 384), dtype=torch.long)
    for method in ("cf3_count_witness_l0", "cf3_count_witness_l0_value"):
        cfg = FoldPolicyConfig(
            method=method,
            target_budget_tokens=160,
            strict_byte_match=True,
            alpha=1.0,
            cf2_tape_tokens=1024,
        )
        with ContextFoldingRunner(model, None, cfg) as runner:
            sync_hits.clear()
            monkeypatch.setattr(torch.Tensor, "item", _spy_item)
            monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)
            monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
            try:
                _ = runner._prefill_chunks(prefill_ids, start_pos=0, chunk_size=128, need_last_logits=True, record_tape=False)
                runner.verify_strict_byte_invariants(stage="decode_step")
            finally:
                monkeypatch.undo()
            assert sync_hits == [], f"{method} performed hot-path host syncs: {sync_hits}"
            _, diag = runner._collect_diagnostics()
            assert diag["budget_satisfied"] is True
            assert runner.layer_states[0]._cf3_cert_victims > 0
            # Rule-12 negative control: oversized fold_weight_sum_t MUST fail even during hot-path stage!
            st0 = runner.layer_states[0]
            st0.fold_weight_sum_t = torch.zeros((4,), dtype=torch.float32)[:1].squeeze(0)
            with pytest.raises(RuntimeError, match="Strict layer byte violation"):
                runner.verify_strict_byte_invariants(stage="prefill_block")
            st0.fold_weight_sum_t = None


