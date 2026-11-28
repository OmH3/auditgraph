"""Metric, period, unit, and accounting-basis compatibility checks."""

from pydantic import BaseModel, Field

from auditgraph.core.enums import AccountingBasis


class CompatibilityContext(BaseModel):
    """Comparable financial context for a claim or retrieved evidence fact."""

    company_id: str
    metric: str | None = None
    fiscal_period: str | None = None
    comparison_period: str | None = None
    basis: AccountingBasis = AccountingBasis.UNKNOWN
    currency: str = "USD"
    segment_scope: str = "consolidated"


class CompatibilityResult(BaseModel):
    """Outcome of metric comparability validation."""

    is_compatible: bool
    mismatch_reasons: list[str] = Field(default_factory=list)


def check_metric_compatibility(
    claim_ctx: CompatibilityContext,
    evidence_ctx: CompatibilityContext,
) -> CompatibilityResult:
    """Validate that claim and evidence figures are strictly comparable before verdicting."""
    reasons: list[str] = []

    if claim_ctx.company_id != evidence_ctx.company_id:
        reasons.append(
            f"Company mismatch: claim={claim_ctx.company_id} vs evidence={evidence_ctx.company_id}"
        )

    if claim_ctx.metric and evidence_ctx.metric and claim_ctx.metric != evidence_ctx.metric:
        reasons.append(f"Metric mismatch: {claim_ctx.metric} vs {evidence_ctx.metric}")

    if (
        claim_ctx.fiscal_period
        and evidence_ctx.fiscal_period
        and claim_ctx.fiscal_period != evidence_ctx.fiscal_period
    ):
        reasons.append(
            f"Fiscal period mismatch: {claim_ctx.fiscal_period} vs {evidence_ctx.fiscal_period}"
        )

    if (
        claim_ctx.basis != AccountingBasis.UNKNOWN
        and evidence_ctx.basis != AccountingBasis.UNKNOWN
        and claim_ctx.basis != evidence_ctx.basis
    ):
        reasons.append(f"Accounting basis mismatch: {claim_ctx.basis} vs {evidence_ctx.basis}")

    if claim_ctx.currency.upper() != evidence_ctx.currency.upper():
        reasons.append(f"Currency mismatch: {claim_ctx.currency} vs {evidence_ctx.currency}")

    if claim_ctx.segment_scope != evidence_ctx.segment_scope:
        reasons.append(
            f"Scope mismatch: {claim_ctx.segment_scope} vs {evidence_ctx.segment_scope}"
        )

    return CompatibilityResult(is_compatible=len(reasons) == 0, mismatch_reasons=reasons)
