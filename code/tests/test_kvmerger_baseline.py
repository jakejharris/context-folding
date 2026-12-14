"""Unit tests for the KVMerger (arXiv:2407.08454) cosine-thresholded Gaussian KV-merging baseline."""

from __future__ import annotations

import torch

from src.baselines import KVMergerCosineLayerState, create_layer_state
from src.config import FoldPolicyConfig, compute_memory_budget


def test_kvmerger_strict_byte_budget_matches_h2o() -> None:
    """KVMerger must have zero extra metadata bytes vs h2o_online and stay <= target budget."""
    for target_toks in (614, 1228, 2048):
        cfg_h2o = FoldPolicyConfig(
            method="h2o_online",
            n_sink=4,
            window=64,
            target_budget_tokens=target_toks,
        )
        cfg_kvm = FoldPolicyConfig(
            method="kvmerger_cosine",
            n_sink=4,
            window=64,
            target_budget_tokens=target_toks,
        )
        b_h2o = compute_memory_budget(cfg_h2o, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
        b_kvm = compute_memory_budget(cfg_kvm, num_layers=36, num_kv_heads=2, head_dim=128, kv_dtype_bytes=2)
        assert b_kvm["effective_sparse_cap"] == b_h2o["effective_sparse_cap"]
        assert b_kvm["total_retained_bytes"] == b_h2o["total_retained_bytes"]
        assert b_kvm["budget_satisfied"] is True
        assert b_kvm["total_retained_bytes"] <= b_kvm["target_budget_bytes"]


def test_kvmerger_exact_gaussian_merge_and_threshold_guard() -> None:
    """Identical evicted key merges with weight 1 (exact 0.5 midpoint); orthogonal evicted key is dropped cleanly."""
    cfg = FoldPolicyConfig(
        method="kvmerger_cosine",
        n_sink=1,
        window=1,
        sparse_cap=1,
    )
    budget = {
        "effective_n_sink": 1,
        "effective_window": 1,
        "effective_sparse_cap": 1,
    }
    state = create_layer_state(0, num_kv_heads=1, num_q_heads=2, head_dim=4, cfg=cfg, budget=budget)
    assert isinstance(state, KVMergerCosineLayerState)

    # Layout: [sink=0] [mid: piv=1, ev_same=2, ev_orth=3] [window=4]
    k_piv = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k_same = torch.tensor([1.0, 0.0, 0.0, 0.0])   # cos = 1.0, sq_dist = 0 -> g_w = 1.0
    k_orth = torch.tensor([0.0, 1.0, 0.0, 0.0])   # cos = 0.0 < 0.5 -> must NOT merge

    v_piv = torch.tensor([2.0, 0.0, 0.0, 0.0])
    v_same = torch.tensor([4.0, 0.0, 0.0, 0.0])
    v_orth = torch.tensor([0.0, 99.0, 0.0, 0.0])

    k_all = torch.stack([k_piv, k_piv, k_same, k_orth, k_piv], dim=0).view(1, 1, 5, 4)
    v_all = torch.stack([v_piv, v_piv, v_same, v_orth, v_piv], dim=0).view(1, 1, 5, 4)
    state.k_cache = k_all.clone()
    state.v_cache = v_all.clone()
    state.cum_score = torch.tensor([[10.0, 5.0, 1.0, 0.5, 10.0]], dtype=torch.float32)

    state._evict_if_needed()

    assert state.k_cache.shape == (1, 1, 3, 4)
    assert state.merged_tokens_total == 1
    # Pivotal slot at index 1 should be exact midpoint of v_piv=[2,0,0,0] and v_same=[4,0,0,0] -> [3,0,0,0]
    merged_v = state.v_cache[0, 0, 1]
    assert torch.allclose(merged_v, torch.tensor([3.0, 0.0, 0.0, 0.0]), atol=1e-5), f"got {merged_v}"
    # Orthogonal evicted value (99.0 in dim 1) must not bleed into merged_v
    assert abs(float(merged_v[1])) < 1e-6


def test_kvmerger_multichunk_forward_and_live_bytes() -> None:
    """Multi-chunk prefill + decode stays strictly within target byte budget and produces finite outputs."""
    torch.manual_seed(42)
    num_kv_heads, num_q_heads, head_dim = 2, 4, 32
    cfg = FoldPolicyConfig(
        method="kvmerger_cosine",
        n_sink=4,
        window=16,
        target_budget_tokens=48,
    )
    budget = compute_memory_budget(cfg, num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_dim, kv_dtype_bytes=2)
    state = create_layer_state(0, num_kv_heads, num_q_heads, head_dim, cfg, budget)

    scaling = head_dim ** -0.5
    for step in range(4):
        q = torch.randn(1, num_q_heads, 32, head_dim, dtype=torch.bfloat16)
        k = torch.randn(1, num_kv_heads, 32, head_dim, dtype=torch.bfloat16)
        v = torch.randn(1, num_kv_heads, 32, head_dim, dtype=torch.bfloat16)
        pos = torch.arange(step * 32, (step + 1) * 32)
        out = state.forward_attention(q, k, v, None, None, pos, scaling, None, None, None, is_decode=False)
        assert out.shape == (1, 32, num_q_heads, head_dim)
        assert torch.isfinite(out).all()
        assert state.live_retained_bytes() <= budget["target_budget_bytes_per_layer"]
    assert state.compactions > 0
