"""Strict all-buffer retained-session byte ledger invariant enforcement.

Enforces the exact Context Folding runtime invariant across every active
persistent per-session buffer:

    live == unique == expected <= ledger <= target

Key fail-closed guarantees (verified by failure-injection tests):
1. Unledgered private buffer detection: recursively inspects all object attributes
   (including `_private` fields, dicts, lists, and tuples) so hidden tensors or
   arrays cannot escape accounting.
2. Oversized backing-storage view detection: measures physical underlying storage
   bytes (`untyped_storage().nbytes()` for PyTorch tensors, root `base.nbytes`
   for NumPy arrays, underlying backing object size for `memoryview`), catching
   narrow slices of oversized allocations immediately.
3. Deduplicated physical storage accounting: shared views onto the same backing
   buffer are counted once, never double-counted and never under-counted.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Iterable

try:
    import numpy as _np
except Exception:  # pragma: no cover - numpy is optional
    _np = None

try:
    import torch as _torch
except Exception:  # pragma: no cover - torch is optional
    _torch = None


class ByteLedgerViolation(RuntimeError):
    """Raised immediately when `live == unique == expected <= ledger <= target` fails."""


def _is_buffer_object(obj: Any) -> bool:
    if _torch is not None and isinstance(obj, _torch.Tensor):
        return True
    if _np is not None and isinstance(obj, _np.ndarray):
        return True
    return isinstance(obj, (bytes, bytearray, memoryview))


def _logical_nbytes(obj: Any) -> int:
    """Logical byte length visible through the view/object itself."""
    if _torch is not None and isinstance(obj, _torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if _np is not None and isinstance(obj, _np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, memoryview):
        return int(obj.nbytes)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    raise TypeError(f"Unsupported buffer type for logical byte count: {type(obj).__name__}")


def _backing_storage_identity_and_bytes(obj: Any) -> tuple[tuple[str, int, int], int]:
    """Return `(unique_storage_key, physical_backing_nbytes)` for a buffer object."""
    if _torch is not None and isinstance(obj, _torch.Tensor):
        st = obj.untyped_storage()
        nbytes = int(st.nbytes())
        key = ("torch:" + str(obj.device), int(st.data_ptr()), nbytes)
        return key, nbytes
    if _np is not None and isinstance(obj, _np.ndarray):
        base = obj
        while isinstance(base.base, _np.ndarray):
            base = base.base
        ptr = int(base.__array_interface__["data"][0])
        nbytes = int(base.nbytes)
        return ("numpy", ptr, nbytes), nbytes
    if isinstance(obj, memoryview):
        owner = obj.obj
        if _np is not None and isinstance(owner, _np.ndarray):
            return _backing_storage_identity_and_bytes(owner)
        if isinstance(owner, (bytes, bytearray)):
            nbytes = len(owner)
            if isinstance(owner, bytearray) and nbytes > 0:
                ptr = ctypes.addressof((ctypes.c_char * nbytes).from_buffer(owner))
            else:
                ptr = id(owner)
            return ("pybuf", ptr, nbytes), nbytes
        return ("memview", id(owner), int(obj.nbytes)), int(obj.nbytes)
    if isinstance(obj, (bytes, bytearray)):
        nbytes = len(obj)
        if isinstance(obj, bytearray) and nbytes > 0:
            ptr = ctypes.addressof((ctypes.c_char * nbytes).from_buffer(obj))
        else:
            ptr = id(obj)
        return ("pybuf", ptr, nbytes), nbytes
    raise TypeError(f"Unsupported buffer type: {type(obj).__name__}")


def collect_strict_storage_objects(
    root: Any,
    *,
    exclude_ids: set[int] | None = None,
) -> list[Any]:
    """Recursively collect ALL owned buffers, including private (`_`) fields and nested containers."""
    visited: set[int] = set(exclude_ids or ())
    found: list[Any] = []

    def _walk(x: Any) -> None:
        if x is None:
            return
        oid = id(x)
        if oid in visited:
            return
        visited.add(oid)
        if _is_buffer_object(x):
            found.append(x)
            return
        if isinstance(x, dict):
            for v in x.values():
                _walk(v)
            return
        if isinstance(x, (list, tuple, set, frozenset)):
            for item in x:
                _walk(item)
            return
        if hasattr(x, "__dict__"):
            for v in vars(x).values():
                _walk(v)
        if hasattr(x, "__slots__"):
            slots = x.__slots__
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if hasattr(x, slot):
                    _walk(getattr(x, slot))

    _walk(root)
    return found


def unique_storage_bytes(objs: Any) -> int:
    """Compute exact deduplicated physical backing-storage bytes across all buffers."""
    buffers = objs if (isinstance(objs, list) and all(_is_buffer_object(x) for x in objs)) else collect_strict_storage_objects(objs)
    seen: set[tuple[str, int, int]] = set()
    total = 0
    for buf in buffers:
        key, nbytes = _backing_storage_identity_and_bytes(buf)
        if nbytes > 0 and key not in seen:
            seen.add(key)
            total += nbytes
    return total


@dataclass(frozen=True)
class LedgerAuditReport:
    """Result of enforcing `live == unique == expected <= ledger <= target`."""

    stage: str
    live_bytes: int
    unique_bytes: int
    expected_bytes: int
    ledger_bytes: int
    target_bytes: int
    per_layer_live_bytes: tuple[int, ...]
    shared_session_bytes: int
    passed: bool


class SessionByteLedger:
    """Strict all-buffer retained-session byte ledger for query-blind KV evaluation."""

    def __init__(self, *, ledger_bytes: int, target_bytes: int) -> None:
        if ledger_bytes < 0 or target_bytes < 0:
            raise ValueError("ledger_bytes and target_bytes must be non-negative")
        self.ledger_bytes = int(ledger_bytes)
        self.target_bytes = int(target_bytes)

    def verify_layer(
        self,
        *,
        layer_idx: int,
        layer_state: Any,
        declared_buffers: Iterable[Any],
        expected_bytes: int,
        stage: str = "runtime",
        exclude_ids: set[int] | None = None,
    ) -> int:
        """Verify `live == unique == expected` on one layer state object."""
        declared = [b for b in declared_buffers if b is not None]
        live_b = sum(_logical_nbytes(b) for b in declared)
        all_owned = collect_strict_storage_objects(layer_state, exclude_ids=exclude_ids)
        unique_b = unique_storage_bytes(all_owned)
        exp_b = int(expected_bytes)

        if live_b != exp_b or unique_b != live_b:
            raise ByteLedgerViolation(
                f"Strict layer byte violation at {stage} (layer {layer_idx}): "
                f"live={live_b}, unique={unique_b}, expected={exp_b}"
            )
        return live_b

    def verify_session(
        self,
        *,
        layer_states: Iterable[tuple[Any, Iterable[Any], int]],
        shared_session_root: Any = None,
        shared_declared_buffers: Iterable[Any] = (),
        shared_expected_bytes: int = 0,
        stage: str = "runtime",
        exclude_ids: set[int] | None = None,
    ) -> LedgerAuditReport:
        """Enforce `live == unique == expected <= ledger <= target` across the full session."""
        per_layer: list[int] = []
        total_live = 0
        total_expected = 0
        all_session_buffers: list[Any] = []

        for idx, (state_obj, declared_bufs, exp_b) in enumerate(layer_states):
            layer_live = self.verify_layer(
                layer_idx=idx,
                layer_state=state_obj,
                declared_buffers=declared_bufs,
                expected_bytes=exp_b,
                stage=stage,
                exclude_ids=exclude_ids,
            )
            per_layer.append(layer_live)
            total_live += layer_live
            total_expected += int(exp_b)
            all_session_buffers.extend(collect_strict_storage_objects(state_obj, exclude_ids=exclude_ids))

        shared_declared = [b for b in shared_declared_buffers if b is not None]
        shared_live = sum(_logical_nbytes(b) for b in shared_declared)
        shared_owned = (
            collect_strict_storage_objects(shared_session_root, exclude_ids=exclude_ids)
            if shared_session_root is not None
            else shared_declared
        )
        shared_unique = unique_storage_bytes(shared_owned)
        if shared_live != int(shared_expected_bytes) or shared_unique != shared_live:
            raise ByteLedgerViolation(
                f"Strict shared-session byte violation at {stage}: "
                f"live={shared_live}, unique={shared_unique}, expected={int(shared_expected_bytes)}"
            )
        all_session_buffers.extend(shared_owned)

        total_live += shared_live
        total_expected += int(shared_expected_bytes)
        total_unique = unique_storage_bytes(all_session_buffers)

        if not (
            total_live == total_unique == total_expected <= self.ledger_bytes <= self.target_bytes
        ):
            raise ByteLedgerViolation(
                f"Strict session byte invariant failed at {stage}: "
                f"live={total_live}, unique={total_unique}, expected={total_expected}, "
                f"ledger={self.ledger_bytes}, target={self.target_bytes}"
            )

        return LedgerAuditReport(
            stage=stage,
            live_bytes=total_live,
            unique_bytes=total_unique,
            expected_bytes=total_expected,
            ledger_bytes=self.ledger_bytes,
            target_bytes=self.target_bytes,
            per_layer_live_bytes=tuple(per_layer),
            shared_session_bytes=shared_live,
            passed=True,
        )
