"""Deterministic wire-payload hashing and token estimation."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def compute_request_hash(
    provider: str,
    endpoint: str,
    method: str,
    body: dict[str, Any],
) -> str:
    """Compute canonical SHA-256 hash over provider + HTTP contract + wire body.

    Excludes caller-assigned ``custom_id`` and local ``metadata`` so identical payloads
    across runs or retries map to the same content-addressed key.
    """
    canonical = json.dumps(
        {
            "provider": provider.strip().lower(),
            "endpoint": endpoint.strip(),
            "method": method.strip().upper(),
            "body": body,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def estimate_request_tokens(body: dict[str, Any]) -> int:
    """Conservative token estimate from serialized payload bytes plus output cap."""
    raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    input_est = max(len(raw.encode("utf-8")) // 4, 1)
    output_cap = 0
    for key in ("max_completion_tokens", "max_tokens", "max_output_tokens"):
        val = body.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            output_cap = max(output_cap, val)
    return input_est + output_cap
