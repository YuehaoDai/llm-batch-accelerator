"""llm-batch-accelerator package."""

from llm_batch_accelerator.engine.auditor import BatchAuditor, compute_audit_report
from llm_batch_accelerator.models.events import AuditReport
from llm_batch_accelerator.models.policies import SyncBudget, TailCutPolicy

__version__ = "0.1.0"

__all__ = [
    "AuditReport",
    "BatchAuditor",
    "SyncBudget",
    "TailCutPolicy",
    "__version__",
    "compute_audit_report",
]
