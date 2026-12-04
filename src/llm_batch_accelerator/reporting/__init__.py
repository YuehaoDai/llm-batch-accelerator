"""Audit report renderers (terminal, share card, Markdown, self-contained HTML)."""

from __future__ import annotations

from llm_batch_accelerator.reporting.html import render_audit_html
from llm_batch_accelerator.reporting.markdown import render_audit_markdown
from llm_batch_accelerator.reporting.terminal import (
    render_audit_share_card,
    render_audit_terminal,
)

__all__ = [
    "render_audit_html",
    "render_audit_markdown",
    "render_audit_share_card",
    "render_audit_terminal",
]
