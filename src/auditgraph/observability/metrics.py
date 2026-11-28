"""Lightweight execution timing and observability helpers."""

import time
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel, Field


class AuditTelemetry(BaseModel):
    """Per-stage execution timings and retrieval/verification counts."""

    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    claims_extracted: int = 0
    claims_verified: int = 0


@contextmanager
def track_stage(telemetry: AuditTelemetry, stage_name: str) -> Iterator[None]:
    """Record wall-clock milliseconds for a named pipeline stage."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        telemetry.stage_latencies_ms[stage_name] = elapsed_ms
