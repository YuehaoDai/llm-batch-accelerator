"""Optimization engine modules."""

from __future__ import annotations

from llm_batch_accelerator.engine.auditor import (
    BatchAuditor,
    compute_audit_report,
    inspect_dirty_archive_text,
)
from llm_batch_accelerator.engine.identity import (
    compute_request_hash,
    estimate_request_tokens,
)
from llm_batch_accelerator.engine.journal import DispatchJournal
from llm_batch_accelerator.engine.orchestrator import BatchAccelerator
from llm_batch_accelerator.engine.packer import DynamicPacker, PackedWave
from llm_batch_accelerator.engine.reconciler import (
    DirtyArchiveReconciler,
    ReconciliationResult,
)
from llm_batch_accelerator.engine.reuse import ReuseResolver
from llm_batch_accelerator.engine.sync_router import HybridSyncRouter
from llm_batch_accelerator.engine.tail_cut import TailCutDecision, TailCutEvaluator

__all__ = [
    "BatchAccelerator",
    "BatchAuditor",
    "DirtyArchiveReconciler",
    "DispatchJournal",
    "DynamicPacker",
    "HybridSyncRouter",
    "PackedWave",
    "ReconciliationResult",
    "ReuseResolver",
    "TailCutDecision",
    "TailCutEvaluator",
    "compute_audit_report",
    "compute_request_hash",
    "estimate_request_tokens",
    "inspect_dirty_archive_text",
]
