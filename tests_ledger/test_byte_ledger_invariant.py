"""Strict all-buffer retained-session byte ledger invariant tests (with failure injection)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from kv_ledger.eq9 import compute_eq9_budget
from kv_ledger.ledger import ByteLedgerViolation, SessionByteLedger, unique_storage_bytes


@dataclass
class _MockLayerState:
    sink_kv: Any
    local_kv: Any
    slot_kv: Any
    slot_meta: Any
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class _MockSharedTape:
    uint24_ring: Any


def _make_clean_session() -> tuple[SessionByteLedger, list[_MockLayerState], _MockSharedTape, int, int]:
    """Build a small clean 2-layer + shared-tape session using pure Python bytearrays."""
    l0 = _MockLayerState(
        sink_kv=bytearray(256),
        local_kv=bytearray(512),
        slot_kv=bytearray(1024),
        slot_meta=bytearray(128),
    )
    l1 = _MockLayerState(
        sink_kv=bytearray(256),
        local_kv=bytearray(512),
        slot_kv=bytearray(264),
        slot_meta=bytearray(128),
    )
    tape = _MockSharedTape(uint24_ring=bytearray(144))
    l0_bytes = 256 + 512 + 1024 + 128
    l1_bytes = 256 + 512 + 264 + 128
    tape_bytes = 144
    total = l0_bytes + l1_bytes + tape_bytes
    ledger = SessionByteLedger(ledger_bytes=total, target_bytes=total + 64)
    return ledger, [l0, l1], tape, l0_bytes, l1_bytes


def test_clean_session_passes_strict_invariant() -> None:
    ledger, layers, tape, l0_b, l1_b = _make_clean_session()
    report = ledger.verify_session(
        layer_states=[
            (layers[0], [layers[0].sink_kv, layers[0].local_kv, layers[0].slot_kv, layers[0].slot_meta], l0_b),
            (layers[1], [layers[1].sink_kv, layers[1].local_kv, layers[1].slot_kv, layers[1].slot_meta], l1_b),
        ],
        shared_session_root=tape,
        shared_declared_buffers=[tape.uint24_ring],
        shared_expected_bytes=144,
        stage="clean_unit",
    )
    assert report.passed is True
    assert report.live_bytes == report.unique_bytes == report.expected_bytes == l0_b + l1_b + 144
    assert report.expected_bytes <= report.ledger_bytes <= report.target_bytes


def test_mutation_unledgered_private_buffer_fails_closed() -> None:
    """Injecting a hidden `_unledgered` buffer MUST fail `live == unique == expected` immediately."""
    ledger, layers, tape, l0_b, l1_b = _make_clean_session()
    layers[0]._hidden_cache = bytearray(16)  # type: ignore[attr-defined]
    with pytest.raises(ByteLedgerViolation, match="Strict layer byte violation"):
        ledger.verify_session(
            layer_states=[
                (layers[0], [layers[0].sink_kv, layers[0].local_kv, layers[0].slot_kv, layers[0].slot_meta], l0_b),
                (layers[1], [layers[1].sink_kv, layers[1].local_kv, layers[1].slot_kv, layers[1].slot_meta], l1_b),
            ],
            shared_session_root=tape,
            shared_declared_buffers=[tape.uint24_ring],
            shared_expected_bytes=144,
            stage="mutated_private",
        )


def test_mutation_oversized_backing_storage_view_fails_closed() -> None:
    """Slicing a narrow memoryview onto an oversized backing buffer MUST fail closed."""
    ledger, layers, tape, l0_b, l1_b = _make_clean_session()
    oversized = bytearray(256)
    layers[0].slot_meta = memoryview(oversized)[:128]
    with pytest.raises(ByteLedgerViolation, match="Strict layer byte violation"):
        ledger.verify_session(
            layer_states=[
                (layers[0], [layers[0].sink_kv, layers[0].local_kv, layers[0].slot_kv, layers[0].slot_meta], l0_b),
                (layers[1], [layers[1].sink_kv, layers[1].local_kv, layers[1].slot_kv, layers[1].slot_meta], l1_b),
            ],
            shared_session_root=tape,
            shared_declared_buffers=[tape.uint24_ring],
            shared_expected_bytes=144,
            stage="mutated_view",
        )


def test_mutation_over_target_budget_fails_closed() -> None:
    """Exceeding target_bytes by even 1 byte MUST fail closed."""
    _, layers, tape, l0_b, l1_b = _make_clean_session()
    total = l0_b + l1_b + 144
    tight_ledger = SessionByteLedger(ledger_bytes=total, target_bytes=total - 1)
    with pytest.raises(ByteLedgerViolation, match="Strict session byte invariant failed"):
        tight_ledger.verify_session(
            layer_states=[
                (layers[0], [layers[0].sink_kv, layers[0].local_kv, layers[0].slot_kv, layers[0].slot_meta], l0_b),
                (layers[1], [layers[1].sink_kv, layers[1].local_kv, layers[1].slot_kv, layers[1].slot_meta], l1_b),
            ],
            shared_session_root=tape,
            shared_declared_buffers=[tape.uint24_ring],
            shared_expected_bytes=144,
            stage="over_target",
        )


def test_shared_alias_deduplication_and_eq9_integration() -> None:
    """Shared views onto one backing buffer count once, and Eq. 9 caps satisfy ledger <= target."""
    backing = bytearray(1024)
    v1 = memoryview(backing)[:512]
    v2 = memoryview(backing)[512:]
    assert unique_storage_bytes([v1, v2]) == 1024

    b = compute_eq9_budget("qwen2.5-3b", "cf_count_realloc", context_length=4096, budget_pct=15.0)
    assert b.total_retained_bytes <= b.target_budget_bytes


def test_optional_torch_oversized_view_and_clone() -> None:
    """When PyTorch is installed, untyped_storage().nbytes() catches narrow views of oversized tensors."""
    torch = pytest.importorskip("torch")
    t_big = torch.zeros((16, 16), dtype=torch.float32)  # 1024 B backing storage
    t_view = t_big[:8, :]  # 512 B logical view, 1024 B physical storage
    state = _MockLayerState(
        sink_kv=torch.zeros((8,), dtype=torch.float32),
        local_kv=torch.zeros((8,), dtype=torch.float32),
        slot_kv=torch.zeros((8,), dtype=torch.float32),
        slot_meta=t_view,
    )
    led = SessionByteLedger(ledger_bytes=4096, target_bytes=4096)
    with pytest.raises(ByteLedgerViolation, match="Strict layer byte violation"):
        led.verify_layer(
            layer_idx=0,
            layer_state=state,
            declared_buffers=[state.sink_kv, state.local_kv, state.slot_kv, state.slot_meta],
            expected_bytes=32 + 32 + 32 + 512,
            stage="torch_oversized_view",
        )
    # Cloning detaches the oversized storage so live == unique == expected holds.
    state.slot_meta = t_view.clone()
    live = led.verify_layer(
        layer_idx=0,
        layer_state=state,
        declared_buffers=[state.sink_kv, state.local_kv, state.slot_kv, state.slot_meta],
        expected_bytes=32 + 32 + 32 + 512,
        stage="torch_clean_clone",
    )
    assert live == 608
