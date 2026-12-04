"""Tail-cut and hybrid sync guardrail policy models."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

TailCutMode = Literal["off", "shadow", "active"]
ReuseMode = Literal["off", "completed", "inflight"]

_PERCENT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)%$")
_USD_RE = re.compile(r"^\$([0-9]+(?:\.[0-9]+)?)$")
_REQ_RE = re.compile(r"^([0-9]+)req$", re.IGNORECASE)


class TailCutTier(BaseModel):
    """Single stall-detection threshold tier for adaptive tail-cutting."""

    name: str
    min_age_minutes: float = Field(ge=0)
    min_completion_ratio: float = Field(ge=0.0, le=1.0)
    max_stall_minutes: float = Field(ge=0)


class TailCutPolicy(BaseModel):
    """Multi-tier tail-cut configuration with shadow/active rollout control."""

    mode: TailCutMode = "active"
    max_tail_cuts: int = Field(default=3, ge=0)
    tiers: list[TailCutTier] = Field(default_factory=list)
    preset_name: str = "custom"

    @classmethod
    def off(cls) -> TailCutPolicy:
        """Return a policy that never triggers tail-cuts."""
        return cls(mode="off", max_tail_cuts=0, tiers=[], preset_name="off")

    @classmethod
    def conservative(cls, *, mode: TailCutMode = "active") -> TailCutPolicy:
        """Conservative thresholds favoring batch completion over aggressive speedups."""
        return cls(
            mode=mode,
            max_tail_cuts=2,
            preset_name="conservative",
            tiers=[
                TailCutTier(
                    name="ultra",
                    min_age_minutes=240.0,
                    min_completion_ratio=0.99,
                    max_stall_minutes=45.0,
                ),
                TailCutTier(
                    name="standard",
                    min_age_minutes=480.0,
                    min_completion_ratio=0.96,
                    max_stall_minutes=60.0,
                ),
                TailCutTier(
                    name="high_age",
                    min_age_minutes=960.0,
                    min_completion_ratio=0.90,
                    max_stall_minutes=90.0,
                ),
            ],
        )

    @classmethod
    def balanced(cls, *, mode: TailCutMode = "active") -> TailCutPolicy:
        """Default production-calibrated 3-tier tail-cut policy."""
        return cls(
            mode=mode,
            max_tail_cuts=3,
            preset_name="balanced",
            tiers=[
                TailCutTier(
                    name="ultra",
                    min_age_minutes=120.0,
                    min_completion_ratio=0.98,
                    max_stall_minutes=20.0,
                ),
                TailCutTier(
                    name="standard",
                    min_age_minutes=300.0,
                    min_completion_ratio=0.95,
                    max_stall_minutes=30.0,
                ),
                TailCutTier(
                    name="high_age",
                    min_age_minutes=720.0,
                    min_completion_ratio=0.85,
                    max_stall_minutes=45.0,
                ),
            ],
        )

    @classmethod
    def aggressive(cls, *, mode: TailCutMode = "active") -> TailCutPolicy:
        """Aggressive thresholds prioritizing predictable low turnaround."""
        return cls(
            mode=mode,
            max_tail_cuts=4,
            preset_name="aggressive",
            tiers=[
                TailCutTier(
                    name="ultra",
                    min_age_minutes=60.0,
                    min_completion_ratio=0.95,
                    max_stall_minutes=10.0,
                ),
                TailCutTier(
                    name="standard",
                    min_age_minutes=180.0,
                    min_completion_ratio=0.90,
                    max_stall_minutes=20.0,
                ),
                TailCutTier(
                    name="high_age",
                    min_age_minutes=480.0,
                    min_completion_ratio=0.80,
                    max_stall_minutes=30.0,
                ),
            ],
        )

    @classmethod
    def shadow(cls, preset: str = "balanced") -> TailCutPolicy:
        """Observe tail-cut triggers in shadow mode without cancelling batches."""
        policy = cls.from_preset(preset)
        return policy.model_copy(update={"mode": "shadow", "preset_name": f"{preset}:shadow"})

    @classmethod
    def from_preset(cls, name: str) -> TailCutPolicy:
        """Construct a TailCutPolicy from a named preset."""
        normalized = name.strip().lower()
        factories = {
            "off": cls.off,
            "conservative": cls.conservative,
            "balanced": cls.balanced,
            "aggressive": cls.aggressive,
            "shadow": cls.shadow,
        }
        factory = factories.get(normalized)
        if factory is None:
            valid = ", ".join(sorted(factories))
            raise ValueError(f"Unknown tail-cut policy preset {name!r}. Valid options: {valid}")
        return factory()


class SyncBudget(BaseModel):
    """Cost and volume guardrails for real-time synchronous tail finishing."""

    max_extra_cost_ratio: float | None = Field(default=0.01, ge=0.0)
    max_extra_cost_usd: float | None = Field(default=None, ge=0.0)
    max_tail_ratio: float = Field(default=0.10, ge=0.0, le=1.0)
    max_tail_items: int = Field(default=250, ge=0)
    fallback_to_batch_on_429: bool = True
    spec: str = "1%"

    @property
    def is_zero(self) -> bool:
        """Return True when real-time sync finishing is completely disabled."""
        return (
            (self.max_extra_cost_ratio is not None and self.max_extra_cost_ratio == 0.0)
            or (self.max_extra_cost_usd is not None and self.max_extra_cost_usd == 0.0)
            or self.max_tail_items == 0
        )

    @classmethod
    def parse(cls, spec: str) -> SyncBudget:
        """Parse human-friendly budget specs such as '1%', '0', '$5', or '250req'."""
        raw = spec.strip()
        if not raw:
            raise ValueError("Sync budget spec cannot be empty.")

        if raw in {"0", "0%"}:
            return cls(
                max_extra_cost_ratio=0.0,
                max_extra_cost_usd=0.0,
                max_tail_ratio=0.0,
                max_tail_items=0,
                spec=raw,
            )

        if pct_match := _PERCENT_RE.match(raw):
            pct = float(pct_match.group(1))
            if pct > 100.0:
                raise ValueError(f"Sync budget percentage cannot exceed 100%: {spec!r}")
            return cls(max_extra_cost_ratio=pct / 100.0, spec=raw)

        if usd_match := _USD_RE.match(raw):
            usd = float(usd_match.group(1))
            if usd == 0.0:
                return cls.parse("0")
            return cls(
                max_extra_cost_ratio=None,
                max_extra_cost_usd=usd,
                spec=raw,
            )

        if req_match := _REQ_RE.match(raw):
            count = int(req_match.group(1))
            if count == 0:
                return cls.parse("0")
            return cls(
                max_extra_cost_ratio=None,
                max_tail_items=count,
                spec=raw,
            )

        raise ValueError(
            f"Invalid sync budget spec {spec!r}. Expected formats like '1%', '0', '$5', or '250req'."
        )


class PackagingPolicy(BaseModel):
    """Batch packing ceilings and linger controls."""

    max_requests_per_batch: int = Field(default=5000, ge=1)
    max_bytes_per_batch: int = Field(default=90 * 1024 * 1024, ge=1024)
    max_estimated_tokens_per_batch: int = Field(default=1_800_000, ge=1)
    cold_linger_seconds: float = Field(default=0.0, ge=0.0)
    steady_linger_seconds: float = Field(default=0.0, ge=0.0)
    max_in_flight_batches: int = Field(default=8, ge=1)


class RetryPolicy(BaseModel):
    """Item retry, cancellation grace, sync concurrency, and poll interval rules."""

    max_item_attempts: int = Field(default=4, ge=1)
    cancelling_grace_seconds: float = Field(default=30.0, ge=0.0)
    sync_concurrency: int = Field(default=8, ge=1)
    sync_429_cooldown_seconds: float = Field(default=30.0, ge=0.0)
    poll_interval_min_seconds: float = Field(default=5.0, ge=0.0)
    poll_interval_max_seconds: float = Field(default=60.0, ge=0.0)
