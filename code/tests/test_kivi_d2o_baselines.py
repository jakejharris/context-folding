"""Unit tests for strict-byte KIVI-2bit, D2O, and H2O-Q4 baselines."""

from __future__ import annotations

import math
import torch

from src.baselines import (
    D2OMergeLayerState,
    H2OQ4LayerState,
    KIVI2BitLayerState,
    _kivi_dequant_blocks,
    _kivi_quant_block,
    create_layer_state,
)
from src.config import FoldPolicyConfig, assert_budget_compliance, compute_memory_budget


def _dummy_sdpa(attn_module, q, k, v, mask, dropout=0.0, scaling=None, is_causal=False):
    _, H_q, Q, d_h = q.shape
    _, H_kv, C, _ = k.shape
    G = H_q // H_kv
    k_rep = k.repeat_interleave(G, dim=1).to(torch.float32)
    v_rep = v.repeat_interleave(G, dim=1).to(torch.float32)
    sc = scaling if scaling is not None else 1.0 / math.sqrt(d_h)
    logits = torch.matmul(q.to(torch.float32), k_rep.transpose(-1, -2)) * sc
    if mask is not None:
        logits = logits + mask.to(torch.float32)
    probs = torch.softmax(logits, dim=-1)
    out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().to(q.dtype)
    return out, None


def test_kivi_2bit_pack_roundtrip_and_negative_control():
    torch.manual_seed(7)
    H_kv, G, d_h = 2, 128, 128
    k = torch.randn(H_kv, G, d_h, dtype=torch.bfloat16)
    v = torch.randn(H_kv, G, d_h, dtype=torch.bfloat16)
    kq, ksc, kz, vq, vsc, vz = _kivi_quant_block(k, v)
    assert kq.dtype == torch.uint8 and kq.shape == (H_kv, G // 4, d_h)
    assert vq.dtype == torch.uint8 and vq.shape == (H_kv, G, d_h // 4)
    dk, dv = _kivi_dequant_blocks(kq.unsqueeze(1), ksc.unsqueeze(1), kz.unsqueeze(1), vq, vsc, vz, torch.bfloat16)
    # 2-bit asymmetric error is bounded by <= 0.5 * scale (~(max-min)/6)
    k_err = (dk[0].float() - k.float()).abs().mean().item()
    v_err = (dv[0].float() - v.float()).abs().mean().item()
    assert k_err < 0.65 and v_err < 0.65
    # Rule-12 negative control: flipping a packed byte increases error
    kq_bad = kq.clone()
    kq_bad ^= 0xFF
    dk_bad, _ = _kivi_dequant_blocks(kq_bad.unsqueeze(1), ksc.unsqueeze(1), kz.unsqueeze(1), vq, vsc, vz, torch.bfloat16)
    assert (dk_bad[0].float() - k.float()).abs().mean().item() > k_err * 2.5


def test_kivi_2bit_strict_bytes_4k_and_16k():
    torch.manual_seed(11)
    H_q, H_kv, d_h = 16, 2, 128
    # 4K @ 15.0% -> 614 tokens budget: KIVI-2bit must keep 100% of 4096+64 tokens under strict bytes!
    cfg4 = FoldPolicyConfig(method="kivi_2bit", strict_byte_match=True, target_budget_tokens=614)
    b4 = compute_memory_budget(cfg4, num_layers=36, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
    assert_budget_compliance(b4)
    st4 = create_layer_state(0, H_kv, H_q, d_h, cfg4, b4)
    assert isinstance(st4, KIVI2BitLayerState)
    for start in range(0, 4160, 256):
        qlen = min(256, 4160 - start)
        q = torch.randn(1, H_q, qlen, d_h, dtype=torch.bfloat16)
        k = torch.randn(1, H_kv, qlen, d_h, dtype=torch.bfloat16)
        v = torch.randn(1, H_kv, qlen, d_h, dtype=torch.bfloat16)
        pos = torch.arange(start, start + qlen)
        out = st4.forward_attention(q, k, v, None, None, pos, 1.0 / math.sqrt(d_h), _dummy_sdpa, None, None)
        assert out.shape == (1, qlen, H_q, d_h)
        assert st4.live_retained_bytes() <= b4["target_budget_bytes_per_layer"]
        assert st4.live_retained_bytes() == st4.live_unique_storage_bytes()
    assert st4.compactions == 0  # 100% of 4,160 tokens retained with ZERO eviction!

    # 16K @ 12.5% -> 2048 tokens budget: strictly <= 12.5% bytes via oldest non-sink block eviction
    cfg16 = FoldPolicyConfig(method="kivi_2bit", strict_byte_match=True, target_budget_tokens=2048)
    b16 = compute_memory_budget(cfg16, num_layers=36, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
    assert_budget_compliance(b16)
    st16 = create_layer_state(0, H_kv, H_q, d_h, cfg16, b16)
    for start in range(0, 16384, 512):
        q = torch.randn(1, H_q, 512, d_h, dtype=torch.bfloat16)
        k = torch.randn(1, H_kv, 512, d_h, dtype=torch.bfloat16)
        v = torch.randn(1, H_kv, 512, d_h, dtype=torch.bfloat16)
        pos = torch.arange(start, start + 512)
        st16.forward_attention(q, k, v, None, None, pos, 1.0 / math.sqrt(d_h), _dummy_sdpa, None, None)
        assert st16.live_retained_bytes() <= b16["target_budget_bytes_per_layer"]
    assert st16.compactions > 0
    assert st16.k_q2 is not None and st16.k_q2.shape[1] * 128 >= 14000


def test_d2o_merge_and_h2o_q4_strict_bytes():
    torch.manual_seed(23)
    H_q, H_kv, d_h = 16, 2, 128
    for method, cls in (("d2o_merge", D2OMergeLayerState), ("h2o_q4", H2OQ4LayerState)):
        cfg = FoldPolicyConfig(
            method=method, n_sink=16, window=256, strict_byte_match=True, target_budget_tokens=614
        )
        b = compute_memory_budget(cfg, num_layers=36, num_kv_heads=H_kv, head_dim=d_h, kv_dtype_bytes=2)
        assert_budget_compliance(b)
        st = create_layer_state(1, H_kv, H_q, d_h, cfg, b)
        assert isinstance(st, cls)
        for start in range(0, 1280, 256):
            q = torch.randn(1, H_q, 256, d_h, dtype=torch.bfloat16)
            k = torch.randn(1, H_kv, 256, d_h, dtype=torch.bfloat16)
            v = torch.randn(1, H_kv, 256, d_h, dtype=torch.bfloat16)
            pos = torch.arange(start, start + 256)
            out = st.forward_attention(q, k, v, None, None, pos, 1.0 / math.sqrt(d_h), _dummy_sdpa, None, None)
            assert out.shape == (1, 256, H_q, d_h)
            assert st.live_retained_bytes() <= b["target_budget_bytes_per_layer"]
            assert st.live_retained_bytes() == st.live_unique_storage_bytes()
        assert st.compactions > 0 or method == "h2o_q4"
