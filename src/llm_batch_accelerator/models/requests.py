"""Wire-level batch request, result, and JSONL loader models."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ItemSource = Literal["batch", "sync_fallback", "cache_completed", "adopted_inflight"]


class ErrorDetail(BaseModel):
    """Normalized per-item error payload."""

    code: str | None = None
    type: str | None = None
    message: str
    status_code: int | None = None
    retryable: bool = False


class TokenUsage(BaseModel):
    """Token accounting reported by provider responses."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class BatchRequest(BaseModel):
    """Provider-native wire-level request envelope."""

    custom_id: str = Field(min_length=1)
    endpoint: str = "/v1/chat/completions"
    body: dict[str, Any]
    method: Literal["POST"] = "POST"
    metadata: dict[str, str] = Field(default_factory=dict)

    def to_openai_jsonl_line(self) -> str:
        """Serialize as a compact OpenAI Batch JSONL input line."""
        return json.dumps(
            {
                "custom_id": self.custom_id,
                "method": self.method,
                "url": self.endpoint,
                "body": self.body,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        )


class BatchItemResult(BaseModel):
    """Normalized per-request outcome produced by batch, sync, cache, or adoption."""

    custom_id: str
    status: Literal["completed", "failed", "cancelled"]
    status_code: int | None = None
    body: dict[str, Any] | None = None
    error: ErrorDetail | None = None
    source: ItemSource
    request_hash: str
    provider_batch_id: str | None = None
    usage: TokenUsage | None = None
    completed_at: datetime | None = None

    def to_openai_output_dict(self, *, enriched: bool = False) -> dict[str, Any]:
        """Format result in native OpenAI Batch output JSONL shape (optionally enriched)."""
        response_obj: dict[str, Any] | None = None
        if self.status == "completed":
            response_obj = {
                "status_code": self.status_code if self.status_code is not None else 200,
                "body": self.body if self.body is not None else {},
            }

        payload: dict[str, Any] = {
            "id": f"lba_req_{self.custom_id}",
            "custom_id": self.custom_id,
            "response": response_obj,
            "error": self.error.model_dump(exclude_none=True) if self.error is not None else None,
        }
        if enriched:
            payload["lba_meta"] = {
                "source": self.source,
                "status": self.status,
                "request_hash": self.request_hash,
                "provider_batch_id": self.provider_batch_id,
                "usage": self.usage.model_dump() if self.usage is not None else None,
                "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            }
        return payload


def _is_native_envelope(obj: dict[str, Any]) -> bool:
    return (
        isinstance(obj.get("custom_id"), str)
        and isinstance(obj.get("body"), dict)
        and ("url" in obj or "endpoint" in obj or "method" in obj)
    )


def load_requests_jsonl(
    path: Path,
    *,
    endpoint: str | None = None,
    model: str | None = None,
) -> list[BatchRequest]:
    """Load native OpenAI Batch JSONL or explicit --endpoint simplified body JSONL.

    Native lines contain ``custom_id``, ``method``, ``url`` (or ``endpoint``), and ``body``.
    Simplified lines contain raw request bodies and require an explicit ``endpoint``.
    Mixed formats, duplicate ``custom_id`` values, or malformed JSON fail fast.
    """
    raw_text = path.read_text(encoding="utf-8")
    requests: list[BatchRequest] = []
    seen_ids: set[str] = set()
    detected_mode: str | None = None

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: malformed JSON ({exc.msg}).") from exc

        if not isinstance(parsed, dict):
            raise TypeError(f"{path}:{line_no}: expected a JSON object per line.")

        if _is_native_envelope(parsed):
            line_mode = "native"
        else:
            line_mode = "simplified"

        if detected_mode is None:
            detected_mode = line_mode
        elif detected_mode != line_mode:
            raise ValueError(
                f"{path}:{line_no}: mixed native OpenAI Batch envelopes and simplified "
                "request-body lines in the same file are not allowed."
            )

        if line_mode == "native":
            custom_id = str(parsed["custom_id"]).strip()
            if not custom_id:
                raise ValueError(f"{path}:{line_no}: custom_id cannot be empty.")
            method = str(parsed.get("method", "POST")).upper()
            if method != "POST":
                raise ValueError(f"{path}:{line_no}: unsupported HTTP method {method!r}; only POST is supported.")
            line_endpoint = parsed.get("url") or parsed.get("endpoint") or endpoint
            if not isinstance(line_endpoint, str) or not line_endpoint.strip():
                raise ValueError(f"{path}:{line_no}: missing 'url' or 'endpoint' in native envelope.")
            body = dict(parsed["body"])
            if model and "model" not in body:
                body["model"] = model
            raw_meta = parsed.get("metadata") or {}
            meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
            req = BatchRequest(
                custom_id=custom_id,
                endpoint=line_endpoint.strip(),
                body=body,
                method="POST",
                metadata=meta,
            )
        else:
            if not endpoint or not endpoint.strip():
                raise ValueError(
                    f"{path}:{line_no}: simplified JSONL lines require an explicit --endpoint "
                    "(or provide full OpenAI Batch envelopes with custom_id/method/url/body)."
                )
            body = dict(parsed)
            if model and "model" not in body:
                body["model"] = model
            custom_id = f"row-{line_no:06d}"
            req = BatchRequest(
                custom_id=custom_id,
                endpoint=endpoint.strip(),
                body=body,
                method="POST",
            )

        if req.custom_id in seen_ids:
            raise ValueError(f"{path}:{line_no}: duplicate custom_id {req.custom_id!r}.")
        seen_ids.add(req.custom_id)
        requests.append(req)

    return requests
