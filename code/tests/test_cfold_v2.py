"""CPU-only strict invariant, math, and end-to-end synthetic model tests for Context Folding 2.0."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.baselines import (
    CF2SafeInt8LayerState,
    H2OQ4LayerState,
    V2ContextFoldingLayerState,
    create_layer_state,
)
from src.config import (
    FoldPolicyConfig,
    assert_budget_compliance,
    compute_memory_budget,
)
from src.hf_patch import ContextFoldingRunner
from src.math_core import (
    FoldedBulkState,
    ProxyB2SurprisalSketch,
    V2FoldedBulkState,
    boltzmann_merge_tokens,
    boltzmann_prototype_readout,
    compute_dynamic_n_coh,
    joint_admit_clauses,
    route_tape_pages,
    route_v3_spans,
    select_viterbi_clauses_batch,
    v2_fold_tokens,
    v2_plane_bessel_readout,
)
from src.quant_rht import (
    dequantize_rht4_unrotated,
    pack_lloyd4,
    quantize_rht4,
    rht4_kv_bytes_per_slot,
    rht_forward,
    rht_inverse,
    unpack_lloyd4,
)

ALL_NEW_V2_ARMS = (
    "v2_bf16",
    "v2_rht_q4",
    "h2o_q4",
    "v2_tape_replay",
    "v2_full",
    "cf2_safe_int8",
)


class TinyWordTokenizer:
    """Deterministic zero-disk synthetic word/subword tokenizer for CPU tests."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self._id_to_str: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "\n", 3: ": ", 4: " "}
        for i in range(5, vocab_size):
            if i < 600:
                self._id_to_str[i] = f" word{i}"
            elif i < 1200:
                self._id_to_str[i] = f"-sub{i}"
            else:
                self._id_to_str[i] = f" TAG{i}"

    def decode(self, ids: list[int] | np.ndarray, skip_special_tokens: bool = False) -> str:
        parts = []
        for idx in ids:
            ii = int(idx)
            if skip_special_tokens and ii in (0, 1):
                continue
            parts.append(self._id_to_str.get(ii, f" tok{ii}"))
        return "".join(parts)


def _make_tiny_qwen_cpu(
    num_layers: int = 4,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 2048,
) -> tuple[Qwen2ForCausalLM, TinyWordTokenizer]:
    torch.manual_seed(1234)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=num_q_heads * head_dim,
        intermediate_size=num_q_heads * head_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=8192,
        use_cache=False,
        _attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16, device="cpu").eval()
    return model, TinyWordTokenizer(vocab_size=vocab_size)


# ==============================================================================
# 1. Strict Byte-Budget Compliance (Analytical + Live Tensor Census + Replay!)
# ==============================================================================


@pytest.mark.parametrize(
    "arch_name,n_layers,n_q,n_kv,d_h",
    [
        ("Qwen2.5-3B", 36, 16, 2, 128),
        ("SmolLM2-1.7B", 24, 32, 32, 64),
        ("Nanbeige4.3-3B-Looped", 44, 16, 4, 128),
    ],
)
@pytest.mark.parametrize("method", ALL_NEW_V2_ARMS)
def test_v2_strict_byte_budget_analytical_and_live_census(
    arch_name: str,
    n_layers: int,
    n_q: int,
    n_kv: int,
    d_h: int,
    method: str,
) -> None:
    target_toks = 614  # Exact 15% of L=4096
    for protect_l0 in ([True, False] if arch_name == "Qwen2.5-3B" else [True]):
        cfg = FoldPolicyConfig(
            method=method,
            n_sink=16,
            window=512,
            page_size=128,
            target_budget_tokens=target_toks,
            strict_byte_match=True,
            v2_protect_layer0_bf16=protect_l0,
        )
        budget = compute_memory_budget(cfg, num_layers=n_layers, num_kv_heads=n_kv, head_dim=d_h, kv_dtype_bytes=2)
        assert budget["budget_satisfied"], f"{arch_name}/{method} failed analytical budget!"
        assert_budget_compliance(budget)

        target_total = int(budget["target_budget_bytes"])
        ledger_total = int(budget["total_retained_bytes"])
        assert ledger_total <= target_total

        # Rule-12 Negative Control: +16 extra sparse slots MUST violate strict byte ceiling!
        with pytest.raises(AssertionError):
            assert_budget_compliance(budget, extra_sparse_tokens=16)

        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        st_l0 = create_layer_state(0, n_kv, n_q, d_h, cfg, budget)
        st_std = create_layer_state(1, n_kv, n_q, d_h, cfg, budget)
        sdpa_stub = lambda mod, q, k, v, mask, dropout=0.0, scaling=1.0, **kw: (
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1])),
            None,
        )

        tape_ring_bytes = int(budget.get("v2_tape_ring_bytes", 0))
        if cfg.is_cf2_safe:
            assert tape_ring_bytes == 12304  # 4096 * 3 + 16 = 12.0 KiB uint24 tape!
        elif cfg.uses_tape_replay:
            assert tape_ring_bytes == 18448  # 4608 * 4 + 16 = 18.0 KiB int32 tape!
        else:
            assert tape_ring_bytes == 0

        # Stream 16 + 50 * 64 = 3,216 tokens in 512-tok chunks so Tier-0, Tier-1, and Tier-2
        # all reach 100% full saturation with local_k == eff_window!
        chunk_sizes = [272, 512, 512, 512, 512, 512, 384]
        scaling = 1.0 / math.sqrt(d_h)
        p0 = 0
        for c_idx, chunk_len in enumerate(chunk_sizes):
            pos_1d = torch.arange(p0, p0 + chunk_len, dtype=torch.long)
            q_r = torch.randn(1, n_q, chunk_len, d_h, dtype=torch.bfloat16)
            k_r = torch.randn(1, n_kv, chunk_len, d_h, dtype=torch.bfloat16)
            v_r = torch.randn(1, n_kv, chunk_len, d_h, dtype=torch.bfloat16)

            for st in (st_l0, st_std):
                _ = st.forward_attention(
                    q_r, k_r, v_r, None, None, pos_1d, scaling, sdpa_stub, nn.Identity(), None
                )
                if isinstance(st, V2ContextFoldingLayerState):
                    surp = torch.rand(chunk_len, dtype=torch.float32) * 4.0
                    st.append_local_surprisal(surp)
                    B = st.eff_page_size
                    while st.local_k is not None and st.local_k.shape[2] > st.eff_window and st.local_k.shape[2] >= B:
                        # Use max_clause_len=1 on the last two chunks to pack 100% of core_cap slots for exact byte census!
                        m_cl = 48 if c_idx < len(chunk_sizes) - 2 else 1
                        s_np = rng.uniform(0.5, 3.5, size=(1, B)).astype(np.float32)
                        _, rs, rl, rp, nr = select_viterbi_clauses_batch(s_np, k_budget=B // 2, max_clause_len=m_cl)
                        n_r = int(nr[0])
                        st.apply_v2_consensus_fold_page(B, rs[0, :n_r], rl[0, :n_r], rp[0, :n_r])

            model_live = st_l0.live_retained_bytes() + (n_layers - 1) * st_std.live_retained_bytes() + tape_ring_bytes
            assert model_live <= ledger_total <= target_total, (
                f"Chunk {c_idx}: live {model_live} > ledger {ledger_total} or target {target_total} ({arch_name}/{method})"
            )
            p0 += chunk_len

        # At full saturation, live tensor bytes match analytical ledger bytes to the EXACT BYTE!
        full_live = st_l0.live_retained_bytes() + (n_layers - 1) * st_std.live_retained_bytes() + tape_ring_bytes
        assert full_live == ledger_total, (
            f"Expected exact full-cache live==ledger ({full_live} vs {ledger_total}) on {arch_name}/{method} (protect_l0={protect_l0})"
        )

        # Verify query-time replay swap also stays strictly inside ledger_total <= target_total!
        if cfg.is_cf2_safe:
            assert isinstance(st_l0, CF2SafeInt8LayerState) and isinstance(st_std, CF2SafeInt8LayerState)
            n_blk_rep = max(1, st_std.page_reserve // max(1, st_std.replay_block_size))
            rep_toks = min(st_std.page_reserve, n_blk_rep * st_std.replay_block_size)
            rep_pos = list(range(st_std.n_sink, st_std.n_sink + rep_toks))
            for st in (st_l0, st_std):
                accepted = st.prepare_cf2_replay_arena(rep_pos)
                assert len(accepted) == rep_toks
                st.replay_k = torch.randn(1, n_kv, len(accepted), d_h, dtype=torch.bfloat16)
                st.replay_v = torch.randn(1, n_kv, len(accepted), d_h, dtype=torch.bfloat16)
            rep_live = st_l0.live_retained_bytes() + (n_layers - 1) * st_std.live_retained_bytes() + tape_ring_bytes
            assert rep_live <= ledger_total <= target_total
        elif cfg.uses_tape_replay:
            assert isinstance(st_l0, V2ContextFoldingLayerState) and isinstance(st_std, V2ContextFoldingLayerState)
            for k_rep in (1, 2):
                sel_pages = list(range(k_rep))
                for st in (st_l0, st_std):
                    if st.max_affordable_replay_pages() >= k_rep:
                        st.prepare_replay_arena(sel_pages)
                        st.replay_k = torch.randn(1, n_kv, k_rep * st.replay_page_size, d_h, dtype=torch.bfloat16)
                        st.replay_v = torch.randn(1, n_kv, k_rep * st.replay_page_size, d_h, dtype=torch.bfloat16)
                rep_live = st_l0.live_retained_bytes() + (n_layers - 1) * st_std.live_retained_bytes() + tape_ring_bytes
                assert rep_live <= ledger_total <= target_total


# ==============================================================================
# 2. Query-Blindness (T4 Final-64 Mutation & T14 doc_then_query) + CF2 Zero-Full-Logits
# ==============================================================================


def _snapshot_layer(st: Any) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    if isinstance(st, H2OQ4LayerState):
        for k in ("sink_k", "hh_k_q4", "hh_k_scale", "hh_v_q4", "hh_k_bf16", "hh_cum_score", "hh_exposure"):
            v = getattr(st, k, None)
            if isinstance(v, torch.Tensor):
                snap[k] = v.detach().cpu().clone()
        return snap

    if isinstance(st, CF2SafeInt8LayerState):
        for k in (
            "sink_k",
            "atom_k_i8",
            "atom_k_scale",
            "atom_v_i8",
            "atom_score",
            "atom_exp",
            "atom_pos_tag",
            "proto_k_i8",
            "proto_k_scale",
            "proto_v_i8",
            "proto_n",
            "proto_k2_low",
            "proto_k2_hi",
        ):
            v = getattr(st, k, None)
            if isinstance(v, torch.Tensor):
                snap[k] = v.detach().cpu().clone()
        return snap

    assert isinstance(st, V2ContextFoldingLayerState)
    for k in (
        "core_k_bf16",
        "core_k_q4",
        "core_k_scale",
        "hh_k_bf16",
        "hh_k_q4",
        "hh_k_scale",
        "hh_pos",
        "hh_cum_score",
        "hh_exposure",
    ):
        v = getattr(st, k, None)
        if isinstance(v, torch.Tensor):
            snap[k] = v.detach().cpu().clone()
    for k in ("core_pos", "core_prio", "core_gid"):
        v = getattr(st, k, None)
        if isinstance(v, np.ndarray):
            snap[k] = v.copy()
    if st.bulk_state is not None:
        for k in (
            "head_k_sum",
            "q_energy",
            "plane_shape",
            "head_scalars",
            "act_k",
            "act_v",
            "act_n",
            "act_k2_band",
            "cold_k_q4",
            "cold_n",
            "page_k",
            "page_k_q4",
            "page_n",
            "page_id",
            "cached_log_nc",
            "cached_r_band",
        ):
            v = getattr(st.bulk_state, k, None)
            if isinstance(v, torch.Tensor):
                snap[f"bulk.{k}"] = v.detach().cpu().clone()
    return snap


def _assert_snapshots_identical(snaps_a: list[dict[str, Any]], snaps_b: list[dict[str, Any]], msg: str = "") -> None:
    assert len(snaps_a) == len(snaps_b)
    for l_idx, (sa, sb) in enumerate(zip(snaps_a, snaps_b)):
        assert set(sa.keys()) == set(sb.keys()), f"Layer {l_idx} keys mismatch {msg}"
        for k, va in sa.items():
            vb = sb[k]
            if isinstance(va, np.ndarray):
                assert np.array_equal(va, vb), f"Layer {l_idx} {k} mismatch {msg}"
            else:
                assert torch.equal(va, vb), f"Layer {l_idx} {k} tensor mismatch {msg}"


@pytest.mark.parametrize("method", ALL_NEW_V2_ARMS)
def test_v2_t4_and_t14_query_blindness_and_e2e_budget(method: str) -> None:
    model, tok = _make_tiny_qwen_cpu()
    torch.manual_seed(2026)
    doc_ids = torch.randint(10, 580, (1, 1024), dtype=torch.long)
    # Insert newlines every 32 tokens so line-aligned route_v3 segments cleanly
    doc_ids[0, 31::32] = 2
    # Plant a unique Dirac needle line at folded position [200:206) (Page 1: 144..271)
    doc_ids[0, 199] = 2
    doc_ids[0, 200:205] = torch.tensor([1501, 650, 1502, 651, 2], dtype=torch.long)

    query_dirac = torch.tensor([[10, 11, 1501, 650, 1502, 12, 3]], dtype=torch.long)
    query_other = torch.tensor([[1800, 1801, 1802, 3]], dtype=torch.long)

    cfg = FoldPolicyConfig(
        method=method,
        n_sink=16,
        window=256,
        page_size=128,
        target_budget_tokens=512,
        strict_byte_match=True,
    )

    with ContextFoldingRunner(model, tok, cfg) as runner:
        # Spy on logits_to_keep during prefill for cf2_safe_int8 -> MUST NEVER pass logits_to_keep=0!
        seen_ltk: list[Any] = []
        orig_call = runner._call_model

        def _spy_call(*, input_ids, position_ids, use_cache=False, logits_to_keep=0):
            seen_ltk.append(logits_to_keep)
            return orig_call(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
            )

        runner._call_model = _spy_call  # type: ignore[method-assign]

        # Part A (T14): Document prefill + on_doc_end() is 100% blind to unseen query_ids!
        runner.reset_cache()
        _ = runner._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False, record_tape=True)
        for st in runner.layer_states:
            st.on_doc_end()
        snap_doc_a = [_snapshot_layer(st) for st in runner.layer_states]
        tape_a, _ = runner._read_chronological_tape()

        if method == "cf2_safe_int8":
            assert all(x == 1 for x in seen_ltk), f"cf2_safe_int8 must NEVER request logits_to_keep=0! Saw: {seen_ltk}"

        runner.reset_cache()
        _ = runner._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False, record_tape=True)
        for st in runner.layer_states:
            st.on_doc_end()
        snap_doc_b = [_snapshot_layer(st) for st in runner.layer_states]
        tape_b, _ = runner._read_chronological_tape()

        _assert_snapshots_identical(snap_doc_a, snap_doc_b, msg=f"T14/{method}")
        assert np.array_equal(tape_a, tape_b)

        # Full prefill_doc_then_query on Dirac needle query -> verifies budget + Dirac routing!
        seen_ltk.clear()
        res_dirac = runner.prefill_doc_then_query(doc_ids, query_dirac, max_new_tokens=4, chunk_size=256)
        assert res_dirac["live_retained_bytes"] <= runner.budget["total_retained_bytes"] <= runner.budget["target_budget_bytes"]
        if method == "cf2_safe_int8":
            assert 0 not in seen_ltk, f"cf2_safe_int8 requested logits_to_keep=0: {seen_ltk}"
            spans = res_dirac["diagnostics"]["tape_replay"].get("selected_spans", [])
            assert any(sa <= 200 and sb >= 204 for sa, sb in spans), f"Expected span covering [200..204], got {spans}"
        elif cfg.uses_tape_replay:
            sel_pages = res_dirac["diagnostics"]["tape_replay"].get("selected_pages", [])
            assert 1 in sel_pages, f"Expected Page 1 in routed pages, got {sel_pages}"

        res_diffuse = runner.prefill_doc_then_query(doc_ids, query_other, max_new_tokens=4, chunk_size=256)
        assert res_diffuse["live_retained_bytes"] <= runner.budget["total_retained_bytes"] <= runner.budget["target_budget_bytes"]

        # Part B (T4): forward_logits with final 64 tokens mutated has 0.0 leakage into folded/Tier-1 state!
        if cfg.is_v2:
            ids_mut_tail = doc_ids.clone()
            ids_mut_tail[0, -64:] = (ids_mut_tail[0, -64:] + 200) % 500 + 20

            _ = runner.forward_logits(doc_ids, chunk_size=512)
            assert runner.layer_states[0].pages_folded >= 10
            snap_f_a = [_snapshot_layer(st) for st in runner.layer_states]

            _ = runner.forward_logits(ids_mut_tail, chunk_size=512)
            snap_f_b = [_snapshot_layer(st) for st in runner.layer_states]
            _assert_snapshots_identical(snap_f_a, snap_f_b, msg=f"T4-tail/{method}")

            # Rule-12 Negative Control: mutating an EARLY folded page [96:160] MUST alter folded state!
            ids_mut_early = doc_ids.clone()
            ids_mut_early[0, 96:160] = (ids_mut_early[0, 96:160] + 200) % 500 + 20
            _ = runner.forward_logits(ids_mut_early, chunk_size=512)
            snap_f_early = [_snapshot_layer(st) for st in runner.layer_states]
            with pytest.raises(AssertionError):
                _assert_snapshots_identical(snap_f_a, snap_f_early)


def test_fable_route_v3_exclusivity_gate_dirac_vs_majority() -> None:
    """Prove Fable's route_v3 Exclusivity Gate pages 100% of Dirac tags and NEVER IDF-biases 48-record majority queries."""
    tok = TinyWordTokenizer(vocab_size=2048)
    # Build 48-record synthetic overflow tape (~1,200 tokens):
    #   36 records have MAJORITY status (TAG1300), 12 records have RARE status (TAG1301)
    #   Each record i has unique subsystem key TAG(1400 + i) and unique calibration code TAG(1600 + i)
    tape_list: list[int] = []
    target_rec_span = (0, 0)
    for r in range(48):
        s0 = len(tape_list)
        # Interleave 36 majority (1300) and 12 minority (1301) records across the document
        status_tok = 1301 if (r % 4 == 3) else 1300
        rec = [10, 1400 + r, 11, status_tok, 12, 1600 + r, 2]  # ends with newline (2)
        tape_list.extend(rec)
        if r == 17:
            target_rec_span = (s0, len(tape_list))
    tape = np.asarray(tape_list, dtype=np.int32)

    # 1. Individual-tag query ("subsystem TAG1417 calibration code?") -> Dirac sharp match!
    q_indiv = [10, 1417, 12]
    spans_ind, info_ind = route_v3_spans(tape, q_indiv, budget_tokens=107, tokenizer=tok)
    assert info_ind["n_sharp"] >= 1
    assert any(a <= target_rec_span[0] and b >= target_rec_span[1] for a, b in spans_ind)

    # 2. Majority-status query ("which status TAG1300 or TAG1301 was reported across subsystem records?")
    #    Raw IDF would give 3x higher weight to minority TAG1301 (12/48) over majority TAG1300 (36/48)!
    #    route_v3 Exclusivity Gate sees n_sharp == 0 and stratifies by position (preserving ~75% majority!)
    #    while route_tape_pages holds unbiased folded bulk (`diffuse_hold_bulk`, 0 pages)!
    q_maj = [10, 11, 1300, 1301]
    spans_maj, info_maj = route_v3_spans(tape, q_maj, budget_tokens=107, tokenizer=tok)
    assert info_maj["n_sharp"] == 0, f"Majority query must have 0 exclusive Dirac lines, got {info_maj}"
    assert info_maj["mode"] == "strat"
    # Count majority (1300) vs minority (1301) in stratified spans -> majority MUST win!
    paged_toks = [int(t) for a, b in spans_maj for t in tape[a:b]]
    assert paged_toks.count(1300) > paged_toks.count(1301), "Exclusivity gate failed: minority oversampled!"

    pages_maj, pinfo_maj = route_tape_pages(
        tape, 16, q_maj, n_sink=16, fold_watermark=16 + len(tape), replay_page_size=128, max_pages=2, tokenizer=tok
    )
    assert pages_maj == [] and pinfo_maj["mode"] == "diffuse_hold_bulk"


def test_dynamic_n_coh_matches_fable_theorem3_table() -> None:
    """Verify Fable Theorem 3 N_coh(T) coherent-plane counts at 4K and 32K on Qwen2.5 & SmolLM2."""
    # Qwen2.5: d=128 (64 planes), rope_theta=1e6 -> 31 planes @ 4K, 22 planes @ 32K
    inv_qwen = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    assert compute_dynamic_n_coh(64, 4096, inv_qwen) == 31
    assert compute_dynamic_n_coh(64, 32768, inv_qwen) == 22

    # SmolLM2: d=64 (32 planes), rope_theta=1.3e5 -> 13 planes @ 4K, 7 planes @ 32K
    inv_smol = 1.0 / (130_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    assert compute_dynamic_n_coh(32, 4096, inv_smol) == 13
    assert compute_dynamic_n_coh(32, 32768, inv_smol) == 7


def test_nanbeige_looped_44_layer_adapter_with_v2_full() -> None:
    """Verify looped-layer models (num_phys_layers * num_loops) create distinct virtual states & support replay."""
    model, tok = _make_tiny_qwen_cpu(num_layers=2, num_q_heads=4, num_kv_heads=2, head_dim=64)
    model.config.model_type = "nanbeige"
    model.config.num_loops = 2  # 2 phys * 2 loops = 4 virtual layers
    orig_model_fwd = model.model.forward

    def _looped_backbone_forward(input_ids=None, position_ids=None, use_cache=False, **kwargs):
        x = model.model.embed_tokens(input_ids)
        for _loop in range(2):
            for layer in model.model.layers:
                attn_out, _, _ = layer.self_attn(x, position_ids=position_ids, use_cache=use_cache)
                x = x + attn_out
                x = x + layer.mlp(layer.post_attention_layernorm(x))
        x = model.model.norm(x)
        from transformers.modeling_outputs import BaseModelOutputWithPast

        return BaseModelOutputWithPast(last_hidden_state=x)

    for layer in model.model.layers:
        layer.self_attn.rotary_emb = model.model.rotary_emb

    model.model.forward = _looped_backbone_forward
    try:
        cfg = FoldPolicyConfig(
            method="v2_full",
            n_sink=16,
            window=128,
            page_size=128,
            target_budget_tokens=512,
            strict_byte_match=True,
        )
        with ContextFoldingRunner(model, tok, cfg) as runner:
            assert runner.num_layers == 4
            assert len(runner.layer_states) == 4
            doc_ids = torch.randint(10, 580, (1, 640), dtype=torch.long)
            doc_ids[0, 31::32] = 2
            doc_ids[0, 179] = 2
            doc_ids[0, 180:184] = torch.tensor([1701, 1702, 1703, 2], dtype=torch.long)
            q_ids = torch.tensor([[10, 1701, 1702, 1703, 3]], dtype=torch.long)
            res = runner.prefill_doc_then_query(doc_ids, q_ids, max_new_tokens=3, chunk_size=256)
            assert all(st.committed_pos > 600 for st in runner.layer_states)
            assert res["live_retained_bytes"] <= runner.budget["total_retained_bytes"] <= runner.budget["target_budget_bytes"]
            assert 1 in res["diagnostics"]["tape_replay"].get("selected_pages", [])
    finally:
        model.model.forward = orig_model_fwd


# ==============================================================================
# 3. Math Correctness Invariants & Rule-12 Controls
# ==============================================================================


@pytest.mark.parametrize("d_h", [128, 64])
def test_plane_wise_bessel_cumulant_fixes_v1_large_q_error(d_h: int) -> None:
    """Prove Theorem 3 plane-wise circular Bessel cumulant eliminates v1's sqrt(P) large-q underestimation vs Monte Carlo."""
    torch.manual_seed(77)
    H_kv, G, Q, N_cluster = 2, 2, 24, 2048
    half = d_h // 2

    # Independent circular RoPE Monte-Carlo draws across high-freq planes [0..half//2)
    base_k = torch.randn(H_kv, 1, d_h) * 0.8
    angles = torch.rand(H_kv, N_cluster, half) * (2.0 * math.pi)
    amp = torch.zeros(1, 1, half)
    amp[0, 0, : half // 2] = torch.linspace(2.2, 1.4, steps=half // 2)
    k1 = base_k[..., :half] + amp * torch.cos(angles)
    k2 = base_k[..., half:] + amp * torch.sin(angles)
    K_cluster = torch.cat([k1, k2], dim=-1)
    V_cluster = torch.randn(H_kv, N_cluster, d_h)
    pos_c = torch.arange(16, 16 + N_cluster).unsqueeze(0).expand(H_kv, -1)
    w_c = torch.ones((H_kv, N_cluster), dtype=torch.float32)

    q_tilde = torch.randn(H_kv, G, Q, d_h) * (2.8 / math.sqrt(d_h))
    q_tilde[..., : half // 2] *= 1.8
    q_tilde[..., half : half + half // 2] *= 1.8

    exact_logits = torch.einsum("hgqd,hnd->hgqn", q_tilde, K_cluster)
    exact_lse = torch.logsumexp(exact_logits, dim=-1)

    cfg_v2 = FoldPolicyConfig(method="v2_bf16", alpha=1.0, gamma_fold=1.0, kappa_tail=1.0, tau_cap=100.0)
    spec_1 = {"use_q4": False, "m_act": 1, "m_cold": 0, "m_pages": 0}
    st_v2 = V2FoldedBulkState.create(H_kv, d_h, torch.device("cpu"), layer_id=0, spec=spec_1)
    v2_fold_tokens(st_v2, K_cluster, V_cluster, pos_c, w_c, torch.ones(H_kv), cfg_v2)
    Kc_v2, _, bias_v2, act_v2 = v2_plane_bessel_readout(st_v2, q_tilde, cfg_v2)
    assert act_v2 and Kc_v2 is not None and bias_v2 is not None
    est_lse_v2 = (torch.einsum("hgqd,hmd->hgqm", q_tilde, Kc_v2) + bias_v2).squeeze(-1)

    cfg_v1 = FoldPolicyConfig(
        method="hybrid_novel",
        novel_variant="default",
        boltz_num_prototypes=1,
        boltz_kv_dtype="float32",
        alpha=1.0,
        gamma_fold=1.0,
        kappa_tail=1.0,
        tau_cap=100.0,
    )
    st_v1 = FoldedBulkState.create(H_kv, d_h, torch.device("cpu"), cfg=cfg_v1, eff_m_c=1)
    boltzmann_merge_tokens(st_v1, K_cluster, V_cluster, w_c, torch.ones(H_kv), cfg_v1, allow_seed_or_replace=True)
    Kc_v1, _, bias_v1, act_v1 = boltzmann_prototype_readout(st_v1, q_tilde, cfg_v1)
    assert act_v1 and Kc_v1 is not None and bias_v1 is not None
    est_lse_v1 = (torch.einsum("hgqd,hmd->hgqm", q_tilde, Kc_v1) + bias_v1).squeeze(-1)

    mae_v2 = float((est_lse_v2 - exact_lse).abs().mean().item())
    mae_v1 = float((est_lse_v1 - exact_lse).abs().mean().item())
    assert mae_v2 < mae_v1 / 3.0, f"Expected >=3x lower cumulant MAE vs v1 on d={d_h}: v2={mae_v2:.3f}, v1={mae_v1:.3f}"


def test_farthest_point_seeding_fp32_accumulators_and_op_ward_toggle() -> None:
    """Verify 0 duplicate empty first-page slots, zero FP32 centroid drift stagnation, and op_ward toggle."""
    torch.manual_seed(99)
    H_kv, M_page, d_h = 2, 64, 64
    K0 = torch.randn(H_kv, M_page, d_h)
    V0 = torch.randn(H_kv, M_page, d_h)
    pos0 = torch.arange(16, 16 + M_page).unsqueeze(0).expand(H_kv, -1)
    w0 = torch.ones((H_kv, M_page), dtype=torch.float32)

    for use_op in (True, False):
        cfg = FoldPolicyConfig(method="v2_bf16", v2_use_op_ward=use_op, alpha=1.0)
        spec = {"use_q4": False, "m_act": 16, "m_cold": 0, "m_pages": 0}
        st = V2FoldedBulkState.create(H_kv, d_h, torch.device("cpu"), layer_id=0, spec=spec)
        for step in range(4):
            v2_fold_tokens(
                st,
                K0 + float(step) * 0.5,
                V0,
                pos0 + step * M_page,
                w0,
                torch.ones(H_kv),
                cfg,
            )
        assert st.act_filled == 16
        assert bool((st.act_n > 0.0).all()), f"Found dead 0-mass prototype slots (use_op={use_op})!"

    cfg_1 = FoldPolicyConfig(method="v2_bf16", alpha=1.0)
    st_fp32 = V2FoldedBulkState.create(
        1, d_h, torch.device("cpu"), layer_id=0, spec={"use_q4": False, "m_act": 1, "m_cold": 0, "m_pages": 0}
    )
    base_vec = torch.ones(1, 1, d_h, dtype=torch.float32) * 10.0
    v2_fold_tokens(st_fp32, base_vec, base_vec, torch.zeros((1, 1), dtype=torch.long), torch.tensor([[500.0]]), torch.ones(1), cfg_1)

    bf16_centroid = base_vec.to(torch.bfloat16)
    bf16_n = 500.0
    delta_vec = base_vec + 1.0
    exact_sum = base_vec.clone() * 500.0
    exact_n = 500.0
    for s in range(400):
        v2_fold_tokens(st_fp32, delta_vec, delta_vec, torch.tensor([[s + 1]]), torch.tensor([[1.0]]), torch.ones(1), cfg_1)
        exact_n += 1.0
        exact_sum += delta_vec
        bf16_n_next = bf16_n + 1.0
        bf16_centroid = ((bf16_n * bf16_centroid.to(torch.float32) + delta_vec) / bf16_n_next).to(torch.bfloat16)
        bf16_n = bf16_n_next

    true_mean = exact_sum / exact_n
    err_v2 = float((st_fp32.act_k[:, :1, :] - true_mean).abs().max().item())
    err_bf16_ctrl = float((bf16_centroid.to(torch.float32) - true_mean).abs().max().item())
    assert err_v2 < 5e-5, f"FP32 prototype centroid drifted: {err_v2}"
    assert err_bf16_ctrl > 0.30, f"Rule-12 BF16 stagnation control failed to stagnate: {err_bf16_ctrl}"


@pytest.mark.parametrize("d_h", [64, 128])
def test_rht_query_side_rotation_and_q4_outlier_fidelity(d_h: int) -> None:
    """Verify exact unquantized query-side RHT (<1e-5) and Q4 cosine >= 0.99 on channel-outlier KV."""
    torch.manual_seed(314)
    H_kv, N, Q = 4, 128, 16
    assert rht4_kv_bytes_per_slot(H_kv, d_h) == H_kv * (d_h + 4)

    q = torch.randn(H_kv, Q, d_h)
    k = torch.randn(H_kv, N, d_h)
    v = torch.randn(H_kv, N, d_h)
    k[:, :, 0] += 25.0
    k[:, :, d_h // 2] -= 22.0

    q_rht = rht_forward(q, layer_id=3, stream=0)
    k_rht = rht_forward(k, layer_id=3, stream=0)
    v_rht = rht_forward(v, layer_id=3, stream=1)

    dots_exact = torch.bmm(q, k.transpose(1, 2))
    dots_rht = torch.bmm(q_rht, k_rht.transpose(1, 2))
    assert float(((dots_exact - dots_rht) / math.sqrt(d_h)).abs().max().item()) < 1e-5

    probs = torch.softmax(dots_exact / math.sqrt(d_h), dim=-1)
    out_exact = torch.bmm(probs, v)
    out_rht = rht_inverse(torch.bmm(probs, v_rht), layer_id=3, stream=1)
    assert float((out_exact - out_rht).abs().max().item()) < 1e-5

    kq, ks = quantize_rht4(k, layer_id=3, stream=0)
    assert kq.dtype == torch.uint8 and kq.shape == (H_kv, N, d_h // 2)
    assert ks.dtype == torch.float16 and ks.shape == (H_kv, N)

    k_unpacked_rht = unpack_lloyd4(kq, ks, dtype=torch.float32)
    dots_q4 = torch.bmm(q_rht, k_unpacked_rht.transpose(1, 2))
    cos_dots = float(F.cosine_similarity(dots_exact.flatten(), dots_q4.flatten(), dim=0).item())
    k_recon = dequantize_rht4_unrotated(kq, ks, layer_id=3, stream=0)
    cos_vec = float(F.cosine_similarity(k.flatten(), k_recon.flatten(), dim=0).item())
    assert cos_vec >= 0.99, f"RHT-Q4 key cosine {cos_vec:.4f} < 0.99"
    assert cos_dots >= 0.99, f"RHT-Q4 query-side dot cosine {cos_dots:.4f} < 0.99"

    naive_q, naive_s = pack_lloyd4(k)
    k_naive = unpack_lloyd4(naive_q, naive_s, dtype=torch.float32)
    mse_rht = float(((k - k_recon) ** 2).mean().item())
    mse_naive = float(((k - k_naive) ** 2).mean().item())
    assert mse_rht < mse_naive * 0.35


def test_detachable_page_replay_never_double_counts() -> None:
    """
    Prove that when a folded 128-token page (split across Tier-1 Core, Tier-1 HH, AND Tier-2
    detachable page base!) is detached and replaced by its native KV rows, attention output
    and log-partition match exact full attention (<1e-5) with ZERO double-counting!
    """
    torch.manual_seed(555)
    H_kv, H_q, d_h = 2, 4, 64
    G = H_q // H_kv
    scaling = 1.0 / math.sqrt(d_h)

    cfg = FoldPolicyConfig(
        method="v2_tape_replay",
        n_sink=16,
        window=128,
        page_size=128,
        target_budget_tokens=512,
        strict_byte_match=True,
        alpha=1.0,
        sharp_gate=0.0,
    )
    budget = compute_memory_budget(cfg, num_layers=1, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=4)
    st = V2ContextFoldingLayerState(0, H_kv, H_q, d_h, cfg, budget)
    sdpa_stub = lambda mod, q, k, v, mask, dropout=0.0, scaling=1.0, **kw: (
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1])),
        None,
    )

    L_doc = 16 + 128 + 128
    K_doc = torch.randn(1, H_kv, L_doc, d_h, dtype=torch.float32)
    V_doc = torch.randn(1, H_kv, L_doc, d_h, dtype=torch.float32)
    Q_doc = torch.randn(1, H_q, L_doc, d_h, dtype=torch.float32)

    for off in range(0, L_doc, 64):
        end = min(L_doc, off + 64)
        pos_1d = torch.arange(off, end, dtype=torch.long)
        _ = st.forward_attention(
            Q_doc[:, :, off:end],
            K_doc[:, :, off:end],
            V_doc[:, :, off:end],
            None,
            None,
            pos_1d,
            scaling,
            sdpa_stub,
            nn.Identity(),
            None,
        )
        st.append_local_surprisal(torch.linspace(0.5, 3.0, steps=end - off))
        B = st.eff_page_size
        while st.local_k is not None and st.local_k.shape[2] > st.eff_window and st.local_k.shape[2] >= B:
            s_np = np.ones((1, B), dtype=np.float32)
            s_np[0, 10:22] = 6.0
            _, rs, rl, rp, nr = select_viterbi_clauses_batch(s_np, k_budget=12)
            n_r = int(nr[0])
            st.apply_v2_consensus_fold_page(B, rs[0, :n_r], rl[0, :n_r], rp[0, :n_r])

    assert st.fold_watermark == 144
    assert st.active_core_len > 0
    assert st.bulk_state is not None and float(st.bulk_state.page_n[:, 0].sum().item()) > 0.0

    q_test = torch.randn(1, H_q, 1, d_h, dtype=torch.float32)
    k_test = torch.randn(1, H_kv, 1, d_h, dtype=torch.float32)
    v_test = torch.randn(1, H_kv, 1, d_h, dtype=torch.float32)

    K_full = torch.cat([K_doc, k_test], dim=2)
    V_full = torch.cat([V_doc, v_test], dim=2)
    q_g = q_test[0].view(H_kv, G, 1, d_h)
    exact_logits = torch.einsum("hgqd,hcd->hgqc", q_g, K_full[0]) * scaling
    exact_lse = torch.logsumexp(exact_logits, dim=-1)
    exact_probs = torch.softmax(exact_logits, dim=-1)
    exact_out = (
        torch.einsum("hgqc,hcd->hgqd", exact_probs, V_full[0])
        .reshape(H_q, 1, d_h)
        .transpose(0, 1)
        .unsqueeze(0)
    )

    # Rule-12 Negative Control: omitting prepare_replay_arena([0]) double-counts Page 0!
    st_double = copy.deepcopy(st)
    st_double.replay_k = K_doc[:, :, 16:144, :].clone()
    st_double.replay_v = V_doc[:, :, 16:144, :].clone()
    out_double = st_double.forward_attention(
        q_test, k_test, v_test, None, None, torch.tensor([272]), scaling, sdpa_stub, nn.Identity(), None, is_decode=True
    )
    err_double = float((out_double - exact_out).abs().max().item())
    assert err_double > 0.02, f"Rule-12 control failed: omitting detachment should double-count (err={err_double})"

    # Now detach Page 0 properly via prepare_replay_arena([0]) and install Page 0's native KV rows!
    st.prepare_replay_arena([0])
    st.replay_k = K_doc[:, :, 16:144, :].clone()
    st.replay_v = V_doc[:, :, 16:144, :].clone()

    _, _, _, proto_active = v2_plane_bessel_readout(st.bulk_state, q_g * scaling, cfg, detached_pages=st.replayed_pages)
    assert not proto_active
    assert st.active_core_len == 0 and st.active_hh_len == 0

    out_detached = st.forward_attention(
        q_test, k_test, v_test, None, None, torch.tensor([272]), scaling, sdpa_stub, nn.Identity(), None, is_decode=True
    )
    err_detached = float((out_detached - exact_out).abs().max().item())
    assert err_detached < 1e-5, f"Detached page replay mismatch vs exact full attention: err={err_detached}"

    k_served = torch.cat([st.sink_k, st.replay_k, st.local_k], dim=2)
    served_lse = torch.logsumexp(torch.einsum("hgqd,hcd->hgqc", q_g, k_served[0]) * scaling, dim=-1)
    assert float((served_lse - exact_lse).abs().max().item()) < 1e-5


@pytest.mark.parametrize("anisotropic_cone", [False, True])
def test_proxy_b2_surprisal_spearman_above_099(anisotropic_cone: bool) -> None:
    """Verify Proxy B2 achieves Spearman >= 0.99 vs exact full-vocab cross-entropy on isotropic & narrow-cone embeddings."""
    torch.manual_seed(404 if anisotropic_cone else 202)
    V, D, N = 16384, 192, 320

    if anisotropic_cone:
        common_dir = F.normalize(torch.randn(1, D), dim=-1)
        low_rank = torch.randn(V, 16) @ (torch.randn(16, D) / math.sqrt(16))
        E = (0.85 * common_dir + 0.35 * F.normalize(low_rank, dim=-1) + 0.08 * torch.randn(V, D)).to(torch.bfloat16)
    else:
        E = (torch.randn(V, D) / math.sqrt(D)).to(torch.bfloat16)

    h = torch.randn(N, D, dtype=torch.bfloat16) * 2.2
    rare_needles = torch.tensor([7421, 9812, 12045, 14999, 6333, 11222], dtype=torch.long)
    targets = torch.randint(0, V, (N,), dtype=torch.long)
    targets[0::5] = torch.randint(0, 256, (N // 5,), dtype=torch.long)
    targets[2::8] = rare_needles[torch.arange(len(targets[2::8])) % len(rare_needles)]

    exact_logits = F.linear(h.to(torch.float32), E.to(torch.float32))
    exact_surp = F.cross_entropy(exact_logits, targets, reduction="none").numpy()

    sketch = ProxyB2SurprisalSketch(E, top_k=256, doc_k=256)
    est_surp = sketch.compute_surprisal(h, targets, causal_block=32).numpy()

    rho = float(spearmanr(exact_surp, est_surp).statistic)
    assert rho >= 0.99, f"Proxy B2 Spearman {rho:.5f} < 0.99 (anisotropic_cone={anisotropic_cone})"


def test_viterbi_clause_dp_passkey_integrity_and_joint_admission() -> None:
    """Verify C++17 Viterbi Clause DP preserves 13-token passkeys intact and Joint Admission prevents pre-eviction."""
    B = 128
    rng = np.random.default_rng(1337)
    surp = rng.uniform(0.6, 1.0, size=(1, B)).astype(np.float32)
    cut_pen = np.zeros((B,), dtype=np.float32)

    surp[0, 36:39] = 5.5
    surp[0, 39:49] = 1.05
    surp[0, 46] = 2.8
    cut_pen[37:49] = 4.5
    surp[0, [10, 72, 95, 112]] = 2.4

    mask_v2, r_starts, r_lens, r_prios, n_runs = select_viterbi_clauses_batch(
        surp, k_budget=16, cut_penalty=cut_pen, beta_open=0.85, max_clause_len=32
    )
    assert int(mask_v2[0, 36:49].sum()) == 13, f"Viterbi DP must retain 13/13 passkey tokens, kept {mask_v2[0, 36:49].sum()}"

    mask_frag, _, _, _, _ = select_viterbi_clauses_batch(
        surp, k_budget=16, cut_penalty=np.zeros((B,), dtype=np.float32), beta_open=0.0, max_clause_len=32
    )
    assert int(mask_frag[0, 36:49].sum()) < 13, "Rule-12 control failed: zero hysteresis should fragment low-surprise middle"

    nr = int(n_runs[0])
    adm1 = joint_admit_clauses(
        None,
        None,
        None,
        r_starts[0, :nr],
        r_lens[0, :nr],
        np.full((nr,), 5.0, dtype=np.float32),
        page_start=16,
        B=B,
        core_cap=16,
        next_gid_base=1,
        F_ref=144,
        age_slope=1e-7,
    )
    core_pos = adm1["admit_new_pos"][None, :]
    core_prio = adm1["admit_new_prio"][None, :]
    core_gid = adm1["admit_new_gid"][None, :]
    assert core_pos.shape[1] >= 13

    adm2 = joint_admit_clauses(
        core_pos,
        core_prio,
        core_gid,
        np.array([0, 32], dtype=np.int32),
        np.array([8, 8], dtype=np.int32),
        np.array([0.9, 0.85], dtype=np.float32),
        page_start=144,
        B=B,
        core_cap=core_pos.shape[1],
        next_gid_base=int(adm1["next_gid"]),
        F_ref=272,
        age_slope=1e-7,
    )
    assert bool(adm2["keep_old_mask"].all()), "Joint Priority Admission evicted high-priority old clause for filler!"
    assert int(adm2["admit_new_idx"].size) == 0


# ==============================================================================
# 4. Review Audit P0 (1-5) + P1 (1-4) Surgical Regression Tests
# ==============================================================================


@pytest.mark.parametrize("method", ALL_NEW_V2_ARMS)
def test_p0_1_unique_backing_storage_and_proxy_b2_boundary_clone(method: str) -> None:
    """P0 #1: Both logical AND unique backing-storage bytes stay <= target_budget_bytes after chunk eviction."""
    torch.manual_seed(101)
    cfg_m = Qwen2Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8192,
        use_cache=False,
        _attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg_m).to(dtype=torch.bfloat16, device="cpu").eval()
    tok = TinyWordTokenizer(vocab_size=512)
    cfg = FoldPolicyConfig(
        method=method,
        n_sink=16,
        window=512,
        page_size=128,
        target_budget_tokens=614,
        strict_byte_match=True,
    )
    doc_ids = torch.randint(5, 500, (1, 1536), dtype=torch.long)

    with ContextFoldingRunner(model, tok, cfg) as runner:
        _ = runner._prefill_chunks(doc_ids, start_pos=0, chunk_size=512, need_last_logits=False, record_tape=True)
        mem = runner.measure_live_memory_bytes()
        target_b = int(runner.budget["target_budget_bytes"])
        ledger_b = int(runner.budget["total_retained_bytes"])

        assert mem["live_retained_bytes"] <= ledger_b <= target_b, (
            f"{method}: logical bytes {mem['live_retained_bytes']} > ledger {ledger_b} / target {target_b}"
        )
        assert mem["live_unique_storage_bytes"] <= ledger_b <= target_b, (
            f"{method}: unique storage bytes {mem['live_unique_storage_bytes']} > ledger {ledger_b} / target {target_b}"
        )

        # Verify sinks own compact storage (never holding backing views onto the first 256/512-token chunk!)
        st0 = runner.layer_states[0]
        assert st0.sink_k is not None and st0.sink_v is not None
        assert st0.sink_k.untyped_storage().nbytes() == st0.sink_k.numel() * st0.sink_k.element_size()
        assert st0.sink_v.untyped_storage().nbytes() == st0.sink_v.numel() * st0.sink_v.element_size()

        # Verify Proxy B2 boundary row owns compact storage (1 row, NOT full chunk hidden tensor!)
        if runner._prev_last_hidden is not None:
            h_prev = runner._prev_last_hidden
            expected_h_bytes = h_prev.numel() * h_prev.element_size()
            assert h_prev.untyped_storage().nbytes() == expected_h_bytes
            assert mem["boundary_state_bytes"] == expected_h_bytes


@pytest.mark.parametrize("method", ("v2_tape_replay", "v2_full"))
def test_p0_2_page_replay_persists_reduced_caps_through_continuation(method: str) -> None:
    """P0 #2: 4,064 doc tokens + 2x128 replay + 32+ continuation tokens stays <= target_budget_bytes at EVERY step."""
    torch.manual_seed(202)
    cfg_m = Qwen2Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8192,
        use_cache=False,
        _attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg_m).to(dtype=torch.bfloat16, device="cpu").eval()
    tok = TinyWordTokenizer(vocab_size=512)
    cfg = FoldPolicyConfig(
        method=method,
        n_sink=16,
        window=512,
        page_size=128,
        target_budget_tokens=614,
        strict_byte_match=True,
    )

    doc_ids = torch.randint(5, 500, (1, 4064), dtype=torch.long)
    query_ids = torch.randint(5, 500, (1, 24), dtype=torch.long)

    with ContextFoldingRunner(model, tok, cfg) as runner:
        target_b = int(runner.budget["target_budget_bytes"])
        ledger_b = int(runner.budget["total_retained_bytes"])
        assert ledger_b <= target_b

        # Stage 1: Ingest 4,064 doc tokens
        _ = runner._prefill_chunks(doc_ids, start_pos=0, chunk_size=256, need_last_logits=False, record_tape=True)
        for st in runner.layer_states:
            st.on_doc_end()
        runner._prev_last_hidden = None

        # Isolate replay capacity by installing 2x128-token pages after real prepare_replay_arena
        orig_caps = [(st.core_cap, st.hh_cap) for st in runner.layer_states]
        with torch.inference_mode():
            for st in runner.layer_states:
                assert isinstance(st, V2ContextFoldingLayerState)
                assert st.max_affordable_replay_pages() >= 2
                st.prepare_replay_arena([0, 1])
                st.replay_k = torch.randn(1, runner.num_kv_heads, 2 * st.replay_page_size, runner.head_dim, dtype=torch.bfloat16)
                st.replay_v = torch.randn(1, runner.num_kv_heads, 2 * st.replay_page_size, runner.head_dim, dtype=torch.bfloat16)
                assert (st.core_cap, st.hh_cap) != orig_caps[st.layer_idx]

            mem_pre = runner.measure_live_memory_bytes()
            assert mem_pre["live_retained_bytes"] <= ledger_b <= target_b
            assert mem_pre["live_unique_storage_bytes"] <= ledger_b <= target_b

            # Stage 2a: Query prefill (24 tokens)
            _ = runner._prefill_chunks(query_ids, start_pos=4064, chunk_size=256, need_last_logits=True, record_tape=False)
            mem_q = runner.measure_live_memory_bytes()
            assert mem_q["live_retained_bytes"] <= ledger_b <= target_b, (
                f"{method}: query prefill breached budget ({mem_q['live_retained_bytes']} > {target_b})"
            )
            assert mem_q["live_unique_storage_bytes"] <= ledger_b <= target_b

            # Stage 2b: 48 single-token continuation / decode steps (crosses eff_window & triggers subsequent folds!)
            pos = 4064 + int(query_ids.shape[1])
            runner._is_decode_step = True
            for step in range(48):
                inp = torch.tensor([[10 + (step % 200)]], dtype=torch.long)
                pos_1d = torch.tensor([pos], dtype=torch.long)
                runner._current_pos_ids = pos_1d
                runner._capture_norm_hidden = runner._proxy_b2 is not None
                _ = runner._call_model(input_ids=inp, position_ids=pos_1d.unsqueeze(0), use_cache=False, logits_to_keep=1)
                runner._capture_norm_hidden = False
                runner._after_v2_chunk_forward(inp, None)
                pos += 1

                mem_step = runner.measure_live_memory_bytes()
                assert mem_step["live_retained_bytes"] <= ledger_b <= target_b, (
                    f"{method}: decode step {step} breached budget ({mem_step['live_retained_bytes']} > {target_b})"
                )
                assert mem_step["live_unique_storage_bytes"] <= ledger_b <= target_b
            runner._is_decode_step = False
            runner._current_pos_ids = None

            # Removing replay or resetting MUST restore original Tier-1 caps!
            for idx, st in enumerate(runner.layer_states):
                assert isinstance(st, V2ContextFoldingLayerState)
                st.prepare_replay_arena([])
                assert (st.core_cap, st.hh_cap) == orig_caps[idx]


def test_p0_3_cf2_int8_span_replay_conservation_zero_double_count() -> None:
    """P0 #3: Verify exact token conservation (zero double-counting & zero local-window overlap) across
    local-window, exact-atom, and folded-token cases with distinct values in cf2_safe_int8!"""
    torch.manual_seed(303)
    H_kv, H_q, d_h = 2, 4, 64
    scaling = 1.0 / math.sqrt(d_h)
    cfg = FoldPolicyConfig(
        method="cf2_safe_int8",
        n_sink=16,
        window=512,
        page_size=128,
        target_budget_tokens=614,
        strict_byte_match=True,
        alpha=1.0,
        gamma_fold=1.0,
        kappa_tail=0.0,
    )
    budget = compute_memory_budget(cfg, num_layers=1, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=4)
    sdpa_stub = lambda mod, q, k, v, mask, dropout=0.0, scaling=1.0, **kw: (
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1])),
        None,
    )

    # Use unit-constant keys across positions so exact softmax attention is exact uniform average over values,
    # making any double-counting or dropped token immediately visible as an exact discrepancy in output!
    # Give every token position a distinct value scalar along dim 0: V[pos, 0] = (pos + 1) / 1000.0
    # Use L_doc=1536 so >500 evicted tokens overflow atom_cap into detachable INT8 blocks!
    L_doc = 1536
    K_doc = torch.zeros(1, H_kv, L_doc, d_h, dtype=torch.float32)
    K_doc[:, :, :, 0] = 1.0
    V_doc = torch.zeros(1, H_kv, L_doc, d_h, dtype=torch.float32)
    pos_vals = (torch.arange(1, L_doc + 1, dtype=torch.float32) / 1000.0).view(1, 1, L_doc)
    V_doc[:, :, :, 0] = pos_vals
    Q_doc = torch.zeros(1, H_q, L_doc, d_h, dtype=torch.float32)
    Q_doc[:, :, :, 0] = 1.0

    st = CF2SafeInt8LayerState(0, H_kv, H_q, d_h, cfg, budget)
    for off in range(0, L_doc, 256):
        end = min(L_doc, off + 256)
        _ = st.forward_attention(
            Q_doc[:, :, off:end],
            K_doc[:, :, off:end],
            V_doc[:, :, off:end],
            None,
            None,
            torch.arange(off, end, dtype=torch.long),
            scaling,
            sdpa_stub,
            nn.Identity(),
            None,
        )

    assert st.active_local_len == st.idle_win  # 363
    assert st.active_atom_len > 0
    assert st.block_id is not None and st.m_block > 0

    q_probe = torch.zeros(1, H_q, 1, d_h, dtype=torch.float32)
    q_probe[:, :, :, 0] = 1.0
    k_probe = torch.zeros(1, H_kv, 1, d_h, dtype=torch.float32)
    k_probe[:, :, :, 0] = 1.0
    v_probe = torch.zeros(1, H_kv, 1, d_h, dtype=torch.float32)
    v_probe[:, :, :, 0] = (L_doc + 1) / 1000.0
    exact_mean_v0 = float(torch.arange(1, L_doc + 2, dtype=torch.float32).mean().item() / 1000.0)

    # Case 1 (Local-window overlap): pos = L_doc - 300 is inside idle_win (363) but outside base_win (256)
    st_win = copy.deepcopy(st)
    pos_in_win = L_doc - 300
    acc_win = st_win.prepare_cf2_replay_arena([pos_in_win])
    assert acc_win == [], f"Position {pos_in_win} is in retained local_k and must NOT be replayed, got {acc_win}"
    out_win = st_win.forward_attention(
        q_probe, k_probe, v_probe, None, None, torch.tensor([L_doc]), scaling, sdpa_stub, nn.Identity(), None, is_decode=True
    )
    assert abs(float(out_win[0, 0, 0, 0].item()) - exact_mean_v0) < 0.015

    # Case 2 (Exact-atom case): pick a position present as an atom in ALL KV heads
    assert st.atom_pos_tag is not None
    head0_tags = set(int(x) for x in st.atom_pos_tag[0].tolist())
    head1_tags = set(int(x) for x in st.atom_pos_tag[1].tolist())
    common_tags = head0_tags & head1_tags
    assert common_tags, "Expected at least one shared atom position across heads"
    atom_pos = next(
        p for p in range(st.n_sink, st.committed_pos - st.active_local_len)
        if st._pos_int_to_tag16(p) in common_tags
    )
    st_atom = copy.deepcopy(st)
    acc_atom = st_atom.prepare_cf2_replay_arena([atom_pos])
    assert acc_atom == [atom_pos]
    assert not st_atom.is_exact_atom_in_all_heads(atom_pos)
    st_atom.replay_k = K_doc[:, :, atom_pos : atom_pos + 1, :].clone()
    st_atom.replay_v = V_doc[:, :, atom_pos : atom_pos + 1, :].clone()
    out_atom = st_atom.forward_attention(
        q_probe, k_probe, v_probe, None, None, torch.tensor([L_doc]), scaling, sdpa_stub, nn.Identity(), None, is_decode=True
    )
    assert abs(float(out_atom[0, 0, 0, 0].item()) - exact_mean_v0) < 0.015

    # Case 3 (Folded token case): pick a position that was folded into a resident detachable block (NOT in atoms!)
    all_atom_tags = head0_tags | head1_tags
    folded_pos = next(
        p for p in range(st.n_sink, st.committed_pos - st.active_local_len)
        if st._pos_int_to_tag16(p) not in all_atom_tags
    )
    # 3a: Requesting ONLY the single folded token (not its whole detachable block) MUST be refused (zero double-count!)
    st_fold_single = copy.deepcopy(st)
    acc_single = st_fold_single.prepare_cf2_replay_arena([folded_pos])
    assert acc_single == [], f"Single folded token {folded_pos} must not be replayed without detaching its block!"

    # 3b: Requesting the FULL resident detachable block containing folded_pos detaches the block & conserves mass!
    bid = (folded_pos - st.n_sink) // st.replay_block_size
    brng = st.resident_block_range(bid)
    assert brng is not None
    b_s, b_e = brng[0], min(st.committed_pos - st.active_local_len, brng[1])
    blk_positions = list(range(b_s, b_e))

    # Give the block a huge distinct value marker (+100.0) in a fresh run to make any double-counting blatantly obvious!
    V_mark = V_doc.clone()
    V_mark[:, :, b_s:b_e, 1] = 100.0
    st_m = CF2SafeInt8LayerState(0, H_kv, H_q, d_h, cfg, budget)
    for off in range(0, L_doc, 256):
        end = min(L_doc, off + 256)
        _ = st_m.forward_attention(
            Q_doc[:, :, off:end],
            K_doc[:, :, off:end],
            V_mark[:, :, off:end],
            None,
            None,
            torch.arange(off, end, dtype=torch.long),
            scaling,
            sdpa_stub,
            nn.Identity(),
            None,
        )
    exact_mark_dim1 = float((b_e - b_s) * 100.0 / float(L_doc + 1))

    # Rule-12 Negative Control: inserting replay_k/v WITHOUT detaching the block double-counts dim 1 (~2x exact)!
    st_dbl = copy.deepcopy(st_m)
    st_dbl.replay_k = K_doc[:, :, b_s:b_e, :].clone()
    st_dbl.replay_v = V_mark[:, :, b_s:b_e, :].clone()
    out_dbl = st_dbl.forward_attention(
        q_probe, k_probe, v_probe, None, None, torch.tensor([L_doc]), scaling, sdpa_stub, nn.Identity(), None, is_decode=True
    )
    assert float(out_dbl[0, 0, 0, 1].item()) > exact_mark_dim1 * 1.5, "Rule-12 control failed to detect double-counting!"

    # Proper block detachment via prepare_cf2_replay_arena(blk_positions) -> exact 1x conservation!
    acc_blk = st_m.prepare_cf2_replay_arena(blk_positions)
    assert acc_blk == blk_positions
    assert bid in st_m.detached_blocks
    st_m.replay_k = K_doc[:, :, b_s:b_e, :].clone()
    st_m.replay_v = V_mark[:, :, b_s:b_e, :].clone()
    out_blk = st_m.forward_attention(
        q_probe, k_probe, v_probe, None, None, torch.tensor([L_doc]), scaling, sdpa_stub, nn.Identity(), None, is_decode=True
    )
    assert abs(float(out_blk[0, 0, 0, 1].item()) - exact_mark_dim1) < 0.15, (
        f"Block detachment conservation mismatch: got {out_blk[0, 0, 0, 1].item():.4f} vs exact {exact_mark_dim1:.4f}"
    )


def test_p0_4_detachable_page_slot_registered_on_zero_mass_page_entry() -> None:
    """P0 #4: A page with 0 initial folded mass MUST still register its page_id slot so late evictions
    from that page route into its detachable slot and vanish cleanly upon page detachment!"""
    torch.manual_seed(404)
    H_kv, d_h = 2, 64
    cfg = FoldPolicyConfig(method="v2_tape_replay", alpha=1.0, gamma_fold=1.0, kappa_tail=0.0)
    spec = {"use_q4": False, "m_act": 8, "m_cold": 0, "m_pages": 4}
    st = V2FoldedBulkState.create(H_kv, d_h, torch.device("cpu"), layer_id=0, spec=spec, kv_dtype=torch.float32)

    # Step 1: Enter page 0 with ZERO incoming folded mass (all tokens initially admitted into Tier 1!)
    v2_fold_tokens(
        st,
        torch.empty((H_kv, 0, d_h), dtype=torch.float32),
        torch.empty((H_kv, 0, d_h), dtype=torch.float32),
        torch.empty((H_kv, 0), dtype=torch.int64),
        torch.empty((H_kv, 0), dtype=torch.float32),
        torch.ones((H_kv,), dtype=torch.float32),
        cfg,
        n_sink=16,
        replay_page_size=128,
        current_replay_page=0,
    )
    assert st.page_id is not None and int(st.page_id[0].item()) == 0, (
        f"Expected slot 0 to register page_id=0 on empty-mass entry, got {st.page_id.tolist()}"
    )

    # Step 2: Process page 1 while late-evicting pos 20 (which belongs to page 0: (20 - 16) // 128 == 0)!
    k_late = torch.randn(H_kv, 1, d_h, dtype=torch.float32)
    v_late = torch.randn(H_kv, 1, d_h, dtype=torch.float32)
    pos_late = torch.full((H_kv, 1), 20, dtype=torch.int64)
    w_late = torch.ones((H_kv, 1), dtype=torch.float32)
    v2_fold_tokens(
        st,
        k_late,
        v_late,
        pos_late,
        w_late,
        torch.ones((H_kv,), dtype=torch.float32),
        cfg,
        n_sink=16,
        replay_page_size=128,
        current_replay_page=1,
    )

    assert st.page_id[:2].tolist() == [0, 1], f"Unexpected page_id slots: {st.page_id[:2].tolist()}"
    assert float(st.act_n.sum().item()) == 0.0, f"Late eviction from page 0 leaked into act_n: {st.act_n}"
    assert st.page_n is not None and torch.allclose(st.page_n[:, 0], torch.ones(H_kv))

    # Step 3: Detach page 0 -> ZERO residual mass & all active log counts -inf!
    st.refresh_cumulant_cache(cfg, detached_pages={0})
    assert st.cached_log_nc is not None
    assert not bool(torch.isfinite(st.cached_log_nc).any()), "Residual finite log count after detaching page 0!"
    q_tilde = torch.randn(H_kv, 2, 1, d_h, dtype=torch.float32)
    pk, pv, pb, active = v2_plane_bessel_readout(st, q_tilde, cfg, detached_pages={0})
    assert not active and pk is None and pv is None and pb is None


def test_p0_5_and_p1_1_launch_colab_budget_gate_and_overflow_split(tmp_path: Any, capsys: Any) -> None:
    """Budget gate enforces live <= ledger <= target with non-zero exit on breach/missing,
    and reports categorical_majority vs evicted_fact cleanly from top-level submode!"""
    import json
    launch_colab = pytest.importorskip("colab_run.launch_colab", reason="Optional Colab launcher excluded from public bundle")
    print_val_gate_verdict = launch_colab.print_val_gate_verdict

    # 1. Review 101/100 negative control (runner-shaped fixture with nested memory_budget, NO target on record)
    bad_art = tmp_path / "bad_101_100.json"
    bad_art.write_text(
        json.dumps(
            {
                "budget_ledger": {
                    "L4096:v2_full": {
                        "method": "v2_full",
                        "geometry": {"target_length": 4096},
                        "memory_budget": {
                            "total_retained_bytes": 100,
                            "target_budget_bytes": 100,
                            "budget_satisfied": False,
                        },
                    }
                },
                "records": [
                    {
                        "item_id": "s_niah_0",
                        "task": "s_niah",
                        "target_length": 4096,
                        "method": "v2_full",
                        "base_method": "v2_full",
                        "score": 1.0,
                        "live_retained_bytes": 101,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ok_bad = print_val_gate_verdict(bad_art, wall_sec=10.0)
    out_bad = capsys.readouterr().out
    assert ok_bad is False
    assert "FAIL!" in out_bad

    # 2. Live > ledger even when analytical ledger says budget_satisfied=True -> MUST FAIL!
    live_breach_art = tmp_path / "live_breach.json"
    live_breach_art.write_text(
        json.dumps(
            {
                "budget_ledger": {
                    "L4096:v2_full": {
                        "method": "v2_full",
                        "memory_budget": {
                            "total_retained_bytes": 100,
                            "target_budget_bytes": 100,
                            "budget_satisfied": True,
                        },
                    }
                },
                "records": [
                    {
                        "item_id": "s_niah_0",
                        "task": "s_niah",
                        "target_length": 4096,
                        "method": "v2_full",
                        "score": 1.0,
                        "live_retained_bytes": 101,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert print_val_gate_verdict(live_breach_art, wall_sec=10.0) is False
    assert "FAIL!" in capsys.readouterr().out

    # 3. Missing ledger entry MUST FAIL (never default to PASS!)
    missing_ledger_art = tmp_path / "missing_ledger.json"
    missing_ledger_art.write_text(
        json.dumps(
            {
                "budget_ledger": {},
                "records": [
                    {
                        "item_id": "s_niah_0",
                        "task": "s_niah",
                        "target_length": 4096,
                        "method": "v2_full",
                        "score": 1.0,
                        "live_retained_bytes": 95,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert print_val_gate_verdict(missing_ledger_art, wall_sec=10.0) is False
    assert "FAIL!" in capsys.readouterr().out

    # 4. P1 #1 majority-only fixture: MUST report ovf_maj=1.000 and ovf_ind=n/a (and ovf_all=n/a), NOT vice versa!
    maj_art = tmp_path / "maj_only.json"
    maj_art.write_text(
        json.dumps(
            {
                "budget_ledger": {
                    "L4096:cf2_safe_int8": {
                        "method": "cf2_safe_int8",
                        "memory_budget": {
                            "total_retained_bytes": 100,
                            "target_budget_bytes": 100,
                            "budget_satisfied": True,
                        },
                    }
                },
                "records": [
                    {
                        "item_id": "mk_niah_overflow_val_L4096_00",
                        "task": "mk_niah_overflow",
                        "submode": "categorical_majority",
                        "target_length": 4096,
                        "method": "cf2_safe_int8",
                        "score": 1.0,
                        "exact_match": 1.0,
                        "live_retained_bytes": 95,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ok_maj = print_val_gate_verdict(maj_art, wall_sec=10.0)
    out_maj = capsys.readouterr().out
    assert ok_maj is True
    row = [ln for ln in out_maj.splitlines() if ln.startswith("cf2_safe_int8")][0]
    cols = [c.strip() for c in row.split("|")]
    # Columns: Method | Budget | s_niah | ovf_all | ovf_ind | ovf_maj | fwe_agg | long_qa | long_ppl
    assert cols[1] == "PASS"
    assert cols[3] == "n/a"   # ovf_all requires BOTH groups
    assert cols[4] == "n/a"   # ovf_ind
    assert cols[5] == "1.000" # ovf_maj


def test_p1_2_route_v3_document_wide_exclusivity_aggregate_vs_needle() -> None:
    """P1 #2: Exclusivity is evaluated against ALL eligible document segments (not density-filtered subset),
    so aggregate/majority prompts do NOT trigger spurious sharp paging while individual needles hit cleanly!"""
    tok = TinyWordTokenizer(vocab_size=2048)

    # Part A: Synthetic density-filter trap:
    # A short line (len 4) contains shared token 1500; a long line (len 80) ALSO contains token 1500
    # so the long line has low density and is filtered out of `cand`. Document-wide exclusivity MUST see
    # both occurrences (best == second == 1) and report n_sharp == 0!
    short_line = [10, 1500, 11, 2]
    long_line = [10, 1500] + [20 + (i % 40) for i in range(77)] + [2]
    filler = [30, 31, 32, 33, 34, 35, 36, 37, 2] * 10
    tape = np.asarray(short_line + filler + long_line, dtype=np.int32)
    _, info_trap = route_v3_spans(tape, [1500], budget_tokens=64, tokenizer=tok)
    assert info_trap["n_sharp"] == 0, f"Candidate-filtered exclusivity trap fired spuriously: {info_trap}"

    # Part B: Real Qwen2.5-3B-Instruct tokenizer check on val split (if cached locally)
    try:
        from transformers import AutoTokenizer
        from benchmarks.tasks import generate_task_items

        qtok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except Exception:
        return

    ovf_items = generate_task_items(
        task="mk_niah_overflow", split="val", target_length=4096, tokenizer=qtok, n_items=12, use_chat_template="auto"
    )
    maj_sharp = 0
    ind_page_hits = 0
    ind_total = 0
    for it in ovf_items:
        doc = np.asarray(it.doc_ids, dtype=np.int32)
        q = np.asarray(it.query_ids, dtype=np.int32)
        _, sinfo = route_v3_spans(doc, q, budget_tokens=107, exclude_before=16, exclude_from=len(doc) - 256, tokenizer=qtok)
        pages, pinfo = route_tape_pages(doc, 0, q, n_sink=16, fold_watermark=len(doc) - 128, replay_page_size=128, max_pages=2, tokenizer=qtok)
        if it.answer["submode"] == "categorical_majority":
            maj_sharp += int(sinfo.get("n_sharp", 0) > 0)
            assert pinfo["mode"] == "diffuse_hold_bulk" and pages == []
        else:
            ind_total += 1
            expected = str(it.answer["expected"])
            page_txt = " | ".join(qtok.decode(doc[16 + p * 128 : 16 + (p + 1) * 128].tolist()) for p in pages)
            if expected in page_txt:
                ind_page_hits += 1
    assert maj_sharp == 0, f"Expected 0 spurious sharp triggers on majority queries, got {maj_sharp}"
    assert ind_page_hits == ind_total == 6, f"Expected 6/6 evicted_fact page hits, got {ind_page_hits}/{ind_total}"

    fwe_items = generate_task_items(
        task="fwe_agg", split="val", target_length=4096, tokenizer=qtok, n_items=12, use_chat_template="auto"
    )
    fwe_sharp = 0
    for it in fwe_items:
        doc = np.asarray(it.doc_ids, dtype=np.int32)
        q = np.asarray(it.query_ids, dtype=np.int32)
        _, sinfo = route_v3_spans(doc, q, budget_tokens=107, exclude_before=16, exclude_from=len(doc) - 256, tokenizer=qtok)
        pages, pinfo = route_tape_pages(doc, 0, q, n_sink=16, fold_watermark=len(doc) - 128, replay_page_size=128, max_pages=2, tokenizer=qtok)
        fwe_sharp += int(sinfo.get("n_sharp", 0) > 0)
        assert pinfo["mode"] == "diffuse_hold_bulk" and pages == []
    assert fwe_sharp == 0, f"Expected 0 spurious sharp triggers on fwe_agg, got {fwe_sharp}"


def test_p1_3_page_selection_preserves_sharp_priority_order() -> None:
    """P1 #3: Sharp span on page 5 alongside earlier weaker exchangeable spans on pages 2 & 3 MUST select page 5!"""
    tok = TinyWordTokenizer(vocab_size=2048)
    # Build 8 pages of 128 tokens each (1,024 tokens after 16 sinks)
    n_sink = 16
    tape_list: list[int] = [50] * n_sink
    for p in range(8):
        page_toks: list[int] = []
        # 8 lines of 16 tokens per page
        for ln in range(8):
            if p == 5 and ln == 3:
                # Sharp unique target line on page 5!
                line = [10, 11, 12, 1901, 1902, 1903, 1904, 13, 14, 15, 16, 17, 18, 19, 20, 2]
            elif p in (2, 3, 6) and ln == 0:
                # Earlier weaker matching lines on pages 2 & 3 sharing generic prefix [10, 11, 12]
                line = [10, 11, 12, 60 + p, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 2]
            else:
                line = [200 + ((p * 8 + ln) % 100)] * 15 + [2]
            page_toks.extend(line)
        assert len(page_toks) == 128
        tape_list.extend(page_toks)

    tape = np.asarray(tape_list, dtype=np.int32)
    query = [10, 11, 12, 1901, 1902, 1903, 1904]
    pages, pinfo = route_tape_pages(
        tape,
        tape_start_pos=0,
        query_ids=query,
        n_sink=n_sink,
        fold_watermark=len(tape),
        replay_page_size=128,
        max_pages=2,
        tokenizer=tok,
    )
    assert 5 in pages, f"Chronological displacement bug: expected sharp page 5 in {pages} (info={pinfo})"
    assert pages == sorted(pages) and len(pages) <= 2


@pytest.mark.parametrize("attn_impl", ("eager", "sdpa"))
@pytest.mark.parametrize("method", ("v2_full", "cf2_safe_int8"))
def test_p1_4_replay_mask_zero_future_leak_eager_and_sdpa(attn_impl: str, method: str) -> None:
    """P1 #4: Two-query future-value mutation test on BOTH eager and sdpa backends -> query 0 output MUST be 0.0!"""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2 import modeling_qwen2

    cfg_m = Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        _attn_implementation=attn_impl,
    )
    model = Qwen2ForCausalLM(cfg_m).to(dtype=torch.bfloat16, device="cpu").eval()
    attn_mod = model.model.layers[0].self_attn
    sdpa_fn = ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, modeling_qwen2.eager_attention_forward)

    cfg = FoldPolicyConfig(method=method, n_sink=16, window=128, page_size=64, target_budget_tokens=256)
    budget = compute_memory_budget(cfg, num_layers=1, num_kv_heads=2, head_dim=16, kv_dtype_bytes=2)
    st = create_layer_state(0, 2, 4, 16, cfg, budget)
    assert isinstance(st, (V2ContextFoldingLayerState, CF2SafeInt8LayerState))

    # Install zero sinks so past_len = 2, q_len = 2 (keys all zero; ONLY forbidden future value pos 1 is 1.0!)
    st.sink_k = torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16)
    st.sink_v = torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16)
    q_r = torch.zeros(1, 4, 2, 16, dtype=torch.bfloat16)
    k_r = torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16)
    v_r = torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16)
    v_r[:, :, 1, :] = 1.0  # Forbidden future token for query 0!

    out = st.forward_replay_capture(q_r, k_r, v_r, warm_len=0, scaling=1.0, sdpa_fn=sdpa_fn, attn_module=attn_mod)
    # Output shape from HF attention is [B, q_len, H_q, d_h]
    q0_leak = float(out[0, 0].abs().max().item())
    assert q0_leak == 0.0, f"Future token leaked into query 0 on {attn_impl}/{method}: max={q0_leak}"
    # Query 1 CAN attend to sinks (0, 0), pos 0 (0), and pos 1 (1) -> mean value = 1/4 = 0.25!
    assert abs(float(out[0, 1].mean().item()) - 0.25) < 1e-2


@pytest.mark.parametrize("use_rht", [False, True])
def test_sol_p0_page_replay_rollover_never_spills_detached_mass(use_rht: bool) -> None:
    """Regression: Rotating out a detached page slot MUST NOT merge its folded mass into the active bank."""
    cfg = FoldPolicyConfig(method="v2_full" if use_rht else "v2_tape_replay", alpha=1.0)
    spec = {"use_q4": use_rht, "m_act": 16, "m_cold": 0, "m_pages": 36}
    st = V2FoldedBulkState.create(
        num_kv_heads=2,
        head_dim=128,
        device=torch.device("cpu"),
        layer_id=0,
        spec=spec,
        kv_dtype=torch.bfloat16,
    )
    gamma1 = torch.ones((2,), dtype=torch.float32)
    v2_fold_tokens(
        st,
        torch.zeros((2, 1, 128)),
        torch.full((2, 1, 128), 100.0),
        torch.full((2, 1), 16, dtype=torch.long),
        torch.ones((2, 1)),
        gamma1,
        cfg,
        n_sink=16,
        replay_page_size=128,
        current_replay_page=0,
    )
    assert float(st.page_n[:, 0].min()) == 1.0
    v2_fold_tokens(
        st,
        torch.zeros((2, 0, 128)),
        torch.zeros((2, 0, 128)),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0)),
        gamma1,
        cfg,
        n_sink=16,
        replay_page_size=128,
        current_replay_page=36,
        detached_pages={0},
    )
    assert float(st.act_n.sum().item()) == 0.0, f"Detached page 0 spilled into active bank (rht={use_rht})!"


def test_sol_p0_int8_rollover_never_spills_detached_block_into_ward() -> None:
    """Regression: Rotating out a detached INT8 block slot during continuation MUST NOT spill its mass into Ward."""
    from src.math_core import dequantize_int8_per_channel

    H_kv, H_q, d_h = 2, 4, 64
    cfg = FoldPolicyConfig(method="cf2_safe_int8", n_sink=16, window=256, page_size=128, alpha=1.0, target_budget_tokens=614)
    budget = compute_memory_budget(cfg, num_layers=36, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
    st = CF2SafeInt8LayerState(0, H_kv, H_q, d_h, cfg, budget)

    def sdpa_stub(_mod, q, k, v, attn_mask, dropout=0.0, scaling=1.0, is_causal=False):
        k_exp = k.repeat_interleave(H_q // H_kv, dim=1)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=1)
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, scale=scaling, is_causal=is_causal)
        return out.transpose(1, 2).contiguous(), None

    L_doc = 1024
    Q_doc = torch.zeros(1, H_q, L_doc, d_h, dtype=torch.bfloat16)
    K_doc = torch.zeros(1, H_kv, L_doc, d_h, dtype=torch.bfloat16)
    V_doc = torch.zeros(1, H_kv, L_doc, d_h, dtype=torch.bfloat16)
    V_doc[:, :, 16:68, 1] = 100.0
    for off in range(0, L_doc, 128):
        end = min(L_doc, off + 128)
        st.forward_attention(
            Q_doc[:, :, off:end], K_doc[:, :, off:end], V_doc[:, :, off:end],
            None, None, torch.arange(off, end, dtype=torch.long), 1.0, sdpa_stub, nn.Identity(), None,
        )
    st.detached_blocks.add(0)
    # Continuation tokens long enough to rotate block slot 0!
    n_cont = (st.m_block + 2) * st.replay_block_size
    pos = L_doc
    Q_c = torch.zeros(1, H_q, 128, d_h, dtype=torch.bfloat16)
    K_c = torch.zeros(1, H_kv, 128, d_h, dtype=torch.bfloat16)
    V_c = torch.ones(1, H_kv, 128, d_h, dtype=torch.bfloat16)
    for _ in range(0, n_cont, 128):
        st.forward_attention(
            Q_c, K_c, V_c, None, None, torch.arange(pos, pos + 128, dtype=torch.long),
            1.0, sdpa_stub, nn.Identity(), None,
        )
        pos += 128
    pv = dequantize_int8_per_channel(st.proto_v_i8, st.proto_v_scale, torch.float32)
    ward_dim1_max = float(pv[:, :st.m_ward, 1].abs().max().item()) if st.m_ward > 0 else 0.0
    assert ward_dim1_max < 2.0, f"Detached block 0 leaked 100.0 marker into Ward on rollover: max={ward_dim1_max}"


def test_missing_live_measurement_rejected_by_val_gate(tmp_path: Path) -> None:
    """Empty live measurement through resolve_live_memory_accounting MUST fail print_val_gate_verdict."""
    import json
    from benchmarks.runner import resolve_live_memory_accounting
    launch_colab = pytest.importorskip("colab_run.launch_colab", reason="Optional Colab launcher excluded from public bundle")
    print_val_gate_verdict = launch_colab.print_val_gate_verdict

    mem = resolve_live_memory_accounting(
        "cf2_safe_int8", 4096, {}, {"bytes_per_kv_token": 1024, "total_retained_bytes": 100}, 1
    )
    assert mem["live_retained_bytes_measured"] is False
    ap = tmp_path / "unmeasured.json"
    ap.write_text(
        json.dumps(
            {
                "budget_ledger": {
                    "L4096:cf2_safe_int8": {
                        "method": "cf2_safe_int8",
                        "memory_budget": {
                            "total_retained_bytes": 100,
                            "target_budget_bytes": 100,
                            "budget_satisfied": True,
                        },
                    }
                },
                "records": [
                    {
                        "method": "cf2_safe_int8",
                        "base_method": "cf2_safe_int8",
                        "task": "s_niah",
                        "target_length": 4096,
                        "score": 1.0,
                        **mem,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert print_val_gate_verdict(ap, 1.0) is False
