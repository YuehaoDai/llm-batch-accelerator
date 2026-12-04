"""Tests for JSONL loading, wire-hash identity, and request normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_batch_accelerator.engine.identity import (
    compute_request_hash,
    estimate_request_tokens,
)
from llm_batch_accelerator.models.requests import load_requests_jsonl


def test_compute_request_hash_excludes_custom_id_and_metadata() -> None:
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    h1 = compute_request_hash("openai", "/v1/chat/completions", "POST", body)
    h2 = compute_request_hash(
        "OPENAI",
        "/v1/chat/completions",
        "post",
        {"temperature": 0, "messages": [{"content": "hi", "role": "user"}], "model": "gpt-4o-mini"},
    )
    assert h1 == h2
    assert estimate_request_tokens({"model": "gpt-4o-mini", "max_completion_tokens": 128}) > 128


def test_load_native_and_simplified_jsonl(tmp_path: Path) -> None:
    native_file = tmp_path / "native.jsonl"
    native_file.write_text(
        json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": "gpt-4o-mini", "messages": []},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    reqs = load_requests_jsonl(native_file)
    assert len(reqs) == 1
    assert reqs[0].custom_id == "req-1"
    assert reqs[0].endpoint == "/v1/chat/completions"

    simple_file = tmp_path / "simple.jsonl"
    simple_file.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hello"}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--endpoint"):
        load_requests_jsonl(simple_file)

    simple_reqs = load_requests_jsonl(
        simple_file,
        endpoint="/v1/chat/completions",
        model="gpt-4o-mini",
    )
    assert simple_reqs[0].custom_id == "row-000001"
    assert simple_reqs[0].body["model"] == "gpt-4o-mini"


def test_load_requests_fails_fast_on_mixed_and_duplicate_ids(tmp_path: Path) -> None:
    mixed_file = tmp_path / "mixed.jsonl"
    mixed_file.write_text(
        json.dumps({"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", "body": {}})
        + "\n"
        + json.dumps({"messages": []})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mixed"):
        load_requests_jsonl(mixed_file, endpoint="/v1/chat/completions")

    dup_file = tmp_path / "dup.jsonl"
    line = json.dumps({"custom_id": "dup", "method": "POST", "url": "/v1/embeddings", "body": {}})
    dup_file.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate custom_id"):
        load_requests_jsonl(dup_file)
