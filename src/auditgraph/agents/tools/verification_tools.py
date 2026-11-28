"""Narrowly scoped, deterministic verification tools for AuditGraph agents."""

from decimal import Decimal
from uuid import UUID

from auditgraph.core.schemas import Calculation, Evidence
from auditgraph.retrieval.fusion.rrf import fuse_evidence_rrf
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever
from auditgraph.verification.calculations.engine import (
    calculate_absolute_difference,
    calculate_growth_pct,
    calculate_margin_pct,
    calculate_percentage_point_change,
)
from auditgraph.verification.compatibility.checker import (
    CompatibilityContext,
    CompatibilityResult,
    check_metric_compatibility,
)


def search_multimodal_evidence(
    query: str,
    text_retriever: QdrantHybridTextRetriever,
    visual_retriever: QdrantVisualRetriever | None = None,
    company_id: UUID | None = None,
    limit: int = 5,
) -> list[Evidence]:
    """Run hybrid text search and optional ColPali visual search, fused via RRF."""
    text_hits = text_retriever.search(
        query=query, company_id=company_id, limit=limit, mode="hybrid"
    )
    if visual_retriever is None:
        return text_hits
    visual_hits = visual_retriever.search(query=query, company_id=company_id, limit=limit)
    return fuse_evidence_rrf([(text_hits, 1.0), (visual_hits, 0.8)], limit=limit)


def calculate_growth_tool(
    prior: Decimal, current: Decimal, evidence_ids: list[UUID]
) -> Calculation:
    """Tool wrapper for deterministic percentage growth calculation."""
    return calculate_growth_pct(prior=prior, current=current, evidence_ids=evidence_ids)


def calculate_margin_tool(
    numerator: Decimal, denominator: Decimal, evidence_ids: list[UUID]
) -> Calculation:
    """Tool wrapper for deterministic margin percentage calculation."""
    return calculate_margin_pct(
        numerator=numerator, denominator=denominator, evidence_ids=evidence_ids
    )


def calculate_pp_change_tool(
    prior_pct: Decimal, current_pct: Decimal, evidence_ids: list[UUID]
) -> Calculation:
    """Tool wrapper for deterministic percentage-point change calculation."""
    return calculate_percentage_point_change(
        prior_pct=prior_pct, current_pct=current_pct, evidence_ids=evidence_ids
    )


def calculate_abs_diff_tool(
    prior: Decimal, current: Decimal, evidence_ids: list[UUID], unit: str = "usd"
) -> Calculation:
    """Tool wrapper for deterministic absolute difference calculation."""
    return calculate_absolute_difference(
        prior=prior, current=current, evidence_ids=evidence_ids, unit=unit
    )


def validate_metric_compatibility_tool(
    claim_ctx: CompatibilityContext, evidence_ctx: CompatibilityContext
) -> CompatibilityResult:
    """Tool wrapper for strict metric/period/basis compatibility checking."""
    return check_metric_compatibility(claim_ctx, evidence_ctx)
