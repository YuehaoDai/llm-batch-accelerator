"""llm-batch-accelerator package."""

from llm_batch_accelerator.engine.auditor import BatchAuditor, compute_audit_report
from llm_batch_accelerator.engine.orchestrator import BatchAccelerator
from llm_batch_accelerator.models.events import (
    AuditReport,
    CollectPage,
    EngineEvent,
    ProgressCounts,
    RunReport,
    TickResult,
)
from llm_batch_accelerator.models.policies import (
    PackagingPolicy,
    RetryPolicy,
    SyncBudget,
    TailCutPolicy,
)
from llm_batch_accelerator.models.requests import (
    BatchItemResult,
    BatchRequest,
    ErrorDetail,
    TokenUsage,
    load_requests_jsonl,
)

__version__ = "0.1.1"

__all__ = [
    "AuditReport",
    "BatchAccelerator",
    "BatchAuditor",
    "BatchItemResult",
    "BatchRequest",
    "CollectPage",
    "EngineEvent",
    "ErrorDetail",
    "PackagingPolicy",
    "ProgressCounts",
    "RetryPolicy",
    "RunReport",
    "SyncBudget",
    "TailCutPolicy",
    "TickResult",
    "TokenUsage",
    "__version__",
    "compute_audit_report",
    "load_requests_jsonl",
]
