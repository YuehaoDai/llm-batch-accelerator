"""Dynamic batch wave packer respecting count, byte, token, and concurrency limits."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from llm_batch_accelerator.models.policies import PackagingPolicy
from llm_batch_accelerator.models.state import ItemRecord


@dataclass(slots=True)
class PackedWave:
    """A single batch wave ready for submission to one provider endpoint."""

    endpoint: str
    items: list[ItemRecord]
    estimated_bytes: int
    estimated_tokens: int


class DynamicPacker:
    """Slices pending items into endpoint-homogeneous waves under hard limits."""

    def __init__(self, policy: PackagingPolicy) -> None:
        self.policy = policy

    def pack(
        self,
        pending_items: Sequence[ItemRecord],
        *,
        current_in_flight_batches: int = 0,
    ) -> list[PackedWave]:
        """Group pending items by endpoint and slice into capped waves."""
        if not pending_items:
            return []

        available_slots = max(self.policy.max_in_flight_batches - current_in_flight_batches, 0)
        if available_slots <= 0:
            return []

        by_endpoint: dict[str, list[ItemRecord]] = defaultdict(list)
        for item in pending_items:
            by_endpoint[item.endpoint].append(item)

        waves: list[PackedWave] = []
        for endpoint, group in by_endpoint.items():
            cur_items: list[ItemRecord] = []
            cur_bytes = 0
            cur_tokens = 0

            for item in group:
                line_bytes = (
                    len(
                        json.dumps(
                            {
                                "custom_id": item.custom_id,
                                "method": item.method,
                                "url": item.endpoint,
                                "body": item.body,
                            },
                            separators=(",", ":"),
                            ensure_ascii=False,
                        ).encode("utf-8")
                    )
                    + 1
                )
                item_tokens = max(item.estimated_tokens, 1)

                exceeds_count = len(cur_items) + 1 > self.policy.max_requests_per_batch
                exceeds_bytes = cur_bytes + line_bytes > self.policy.max_bytes_per_batch
                exceeds_tokens = cur_tokens + item_tokens > self.policy.max_estimated_tokens_per_batch

                if cur_items and (exceeds_count or exceeds_bytes or exceeds_tokens):
                    waves.append(
                        PackedWave(
                            endpoint=endpoint,
                            items=cur_items,
                            estimated_bytes=cur_bytes,
                            estimated_tokens=cur_tokens,
                        )
                    )
                    if len(waves) >= available_slots:
                        return waves
                    cur_items = []
                    cur_bytes = 0
                    cur_tokens = 0

                cur_items.append(item)
                cur_bytes += line_bytes
                cur_tokens += item_tokens

            if cur_items:
                waves.append(
                    PackedWave(
                        endpoint=endpoint,
                        items=cur_items,
                        estimated_bytes=cur_bytes,
                        estimated_tokens=cur_tokens,
                    )
                )
                if len(waves) >= available_slots:
                    return waves

        return waves
