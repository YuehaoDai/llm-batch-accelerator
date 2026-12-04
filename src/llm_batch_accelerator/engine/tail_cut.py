"""Adaptive 3-tier tail-cut evaluator with shadow/active modes and lineage caps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from llm_batch_accelerator.models.policies import TailCutPolicy, TailCutTier
from llm_batch_accelerator.models.state import ProgressSample, RemoteBatchRecord


@dataclass(slots=True)
class TailCutDecision:
    """Evaluation output for one in-flight remote batch."""

    action: str  # "none" | "shadow" | "cancel"
    tier_name: str | None = None
    reason: str = ""
    age_minutes: float = 0.0
    completion_ratio: float = 0.0
    stall_minutes: float = 0.0


def _compute_stall_minutes(
    samples: Sequence[ProgressSample],
    *,
    now: datetime,
) -> float:
    """Compute minutes elapsed since the last observed progress change."""
    if not samples:
        return 0.0
    latest = samples[-1]
    latest_finished = latest.completed_requests + latest.failed_requests
    last_change_at = samples[0].sampled_at
    for idx in range(len(samples) - 1, 0, -1):
        prev = samples[idx - 1]
        cur = samples[idx]
        cur_finished = cur.completed_requests + cur.failed_requests
        prev_finished = prev.completed_requests + prev.failed_requests
        if cur_finished != prev_finished:
            last_change_at = cur.sampled_at
            break
    if latest_finished == 0 and len(samples) == 1:
        return 0.0
    # If all samples had identical finished counts, stall duration starts at first sample
    if len(samples) > 1 and all(
        (s.completed_requests + s.failed_requests) == latest_finished for s in samples
    ):
        last_change_at = samples[0].sampled_at
    return max((now - last_change_at).total_seconds() / 60.0, 0.0)


class TailCutEvaluator:
    """Evaluates Ultra / Standard / High-Age tail-cut tiers against progress samples."""

    def __init__(self, policy: TailCutPolicy) -> None:
        self.policy = policy

    def evaluate(
        self,
        batch: RemoteBatchRecord,
        samples: Sequence[ProgressSample],
        *,
        now: datetime,
    ) -> TailCutDecision:
        """Determine whether an active remote batch has stalled past a policy tier."""
        if self.policy.mode == "off" or not self.policy.tiers:
            return TailCutDecision(action="none")

        if batch.local_state not in {"submitted", "in_progress"}:
            return TailCutDecision(action="none")

        if batch.tail_cut_triggered:
            return TailCutDecision(action="none")

        if batch.lineage_tail_cuts >= self.policy.max_tail_cuts:
            return TailCutDecision(
                action="none",
                reason="lineage_tail_cut_cap_reached",
            )

        if batch.total_requests <= 0:
            return TailCutDecision(action="none")

        finished = min(batch.completed_requests + batch.failed_requests, batch.total_requests)
        if finished >= batch.total_requests:
            return TailCutDecision(action="none")

        completion_ratio = finished / batch.total_requests
        origin_ts = batch.created_at
        if batch.remote_created_at is not None:
            origin_dt = datetime.fromtimestamp(batch.remote_created_at, tz=now.tzinfo)
            origin_ts = min(origin_ts, origin_dt)
        age_minutes = max((now - origin_ts).total_seconds() / 60.0, 0.0)
        stall_minutes = _compute_stall_minutes(samples, now=now)

        matched_tier: TailCutTier | None = None
        for tier in self.policy.tiers:
            if (
                age_minutes >= tier.min_age_minutes
                and completion_ratio >= tier.min_completion_ratio
                and stall_minutes >= tier.max_stall_minutes
            ):
                matched_tier = tier
                break

        if matched_tier is None:
            return TailCutDecision(
                action="none",
                age_minutes=age_minutes,
                completion_ratio=completion_ratio,
                stall_minutes=stall_minutes,
            )

        action = "shadow" if self.policy.mode == "shadow" else "cancel"
        if action == "shadow" and batch.tail_cut_shadow_logged:
            return TailCutDecision(
                action="none",
                tier_name=matched_tier.name,
                age_minutes=age_minutes,
                completion_ratio=completion_ratio,
                stall_minutes=stall_minutes,
            )

        return TailCutDecision(
            action=action,
            tier_name=matched_tier.name,
            reason=(
                f"Tier '{matched_tier.name}' matched: age={age_minutes:.1f}m "
                f"(>={matched_tier.min_age_minutes:.0f}m), "
                f"completion={completion_ratio * 100:.2f}% "
                f"(>={matched_tier.min_completion_ratio * 100:.1f}%), "
                f"stall={stall_minutes:.1f}m (>={matched_tier.max_stall_minutes:.0f}m)."
            ),
            age_minutes=age_minutes,
            completion_ratio=completion_ratio,
            stall_minutes=stall_minutes,
        )
