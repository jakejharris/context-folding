"""Strict all-buffer retained-session KV byte ledger and confirm_v08 verification kit."""

from __future__ import annotations

from .eq9 import (
    MODEL_PRESETS,
    ArmSpec,
    Eq9Budget,
    LayerBudgetSpec,
    ModelGeometry,
    compute_eq9_budget,
    resolve_confirm_v08_window,
)
from .ledger import (
    ByteLedgerViolation,
    LedgerAuditReport,
    SessionByteLedger,
    collect_strict_storage_objects,
    unique_storage_bytes,
)
from .verify_confirm_v08 import (
    VerificationReport,
    reproduce_tables_1_and_2,
    verify_confirm_v08_artifacts,
)

__all__ = [
    "ArmSpec",
    "ByteLedgerViolation",
    "Eq9Budget",
    "LayerBudgetSpec",
    "LedgerAuditReport",
    "MODEL_PRESETS",
    "ModelGeometry",
    "SessionByteLedger",
    "VerificationReport",
    "collect_strict_storage_objects",
    "compute_eq9_budget",
    "reproduce_tables_1_and_2",
    "resolve_confirm_v08_window",
    "unique_storage_bytes",
    "verify_confirm_v08_artifacts",
]
