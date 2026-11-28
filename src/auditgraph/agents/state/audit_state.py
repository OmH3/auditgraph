"""Typed LangGraph state for bounded claim verification."""

from typing import TypedDict
from uuid import UUID

from auditgraph.core.schemas import Calculation, Claim, Evidence, Verification
from auditgraph.evidence.interpretation.interpreter import ExtractedPeriodFigures
from auditgraph.verification.compatibility.checker import CompatibilityResult


class AuditAgentState(TypedDict, total=False):
    """Explicit state passed between AuditGraph LangGraph nodes."""

    audit_id: UUID
    company_id: str
    claim: Claim
    search_queries: list[str]
    attempt: int
    max_retries: int
    evidence: list[Evidence]
    interpreted_figures: ExtractedPeriodFigures | None
    compatibility: CompatibilityResult | None
    calculation: Calculation | None
    verification: Verification | None
    trace_log: list[str]
