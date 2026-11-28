"""Rule-based verdict classification using deterministic calculation outputs."""

from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel

from auditgraph.core.enums import ClaimType, VerdictStatus
from auditgraph.core.schemas import Calculation, Claim, Verification
from auditgraph.verification.calculations.engine import scale_to_base_usd
from auditgraph.verification.compatibility.checker import CompatibilityResult


class VerificationPolicy(BaseModel):
    """Documented numerical tolerance policy to prevent silent contradiction masking."""

    pct_tolerance: Decimal = Decimal("0.5")
    pp_tolerance: Decimal = Decimal("0.1")
    usd_relative_tolerance: Decimal = Decimal("0.01")


def classify_verdict(
    claim: Claim,
    evidence_ids: list[UUID],
    calculation: Calculation | None = None,
    compatibility: CompatibilityResult | None = None,
    policy: VerificationPolicy | None = None,
) -> Verification:
    """Classify a claim into SUPPORTED, CONTRADICTED, AMBIGUOUS, INSUFFICIENT, or NOT_VERIFIABLE."""
    active_policy = policy or VerificationPolicy()

    if claim.claim_type == ClaimType.QUALITATIVE:
        return Verification(
            claim_id=claim.id,
            verdict=VerdictStatus.NOT_VERIFIABLE,
            evidence_ids=evidence_ids,
            explanation=(
                "Statement is qualitative or subjective and outside numerical verification."
            ),
        )

    if compatibility is not None and not compatibility.is_compatible:
        reasons = "; ".join(compatibility.mismatch_reasons)
        return Verification(
            claim_id=claim.id,
            verdict=VerdictStatus.AMBIGUOUS,
            evidence_ids=evidence_ids,
            calculation_id=calculation.id if calculation else None,
            explanation=f"Evidence is not directly comparable: {reasons}.",
        )

    if not evidence_ids or calculation is None:
        return Verification(
            claim_id=claim.id,
            verdict=VerdictStatus.INSUFFICIENT_EVIDENCE,
            evidence_ids=evidence_ids,
            explanation="Insufficient verified figures retrieved to evaluate this claim.",
        )

    if claim.reported_value is None:
        # Directional/comparative claim without explicit figure (e.g. "debt declined")
        if _directional_match(claim.atomic_statement, calculation.output_value):
            return Verification(
                claim_id=claim.id,
                verdict=VerdictStatus.SUPPORTED,
                evidence_ids=evidence_ids,
                calculation_id=calculation.id,
                explanation=(
                    f"Directional claim agrees with deterministic calculation "
                    f"({calculation.operation}={calculation.output_value} {calculation.unit})."
                ),
            )
        return Verification(
            claim_id=claim.id,
            verdict=VerdictStatus.CONTRADICTED,
            evidence_ids=evidence_ids,
            calculation_id=calculation.id,
            explanation=(
                f"Directional claim conflicts with computed result "
                f"({calculation.operation}={calculation.output_value} {calculation.unit})."
            ),
        )

    claimed_val, claimed_unit = _align_units(
        claim.reported_value, claim.expected_unit or calculation.unit, calculation.unit
    )
    computed_val, computed_unit = _align_units(
        calculation.output_value, calculation.unit, claimed_unit
    )

    if claimed_unit != computed_unit:
        return Verification(
            claim_id=claim.id,
            verdict=VerdictStatus.AMBIGUOUS,
            evidence_ids=evidence_ids,
            calculation_id=calculation.id,
            explanation=(
                f"Unit mismatch between claimed ({claimed_unit}) and computed ({computed_unit})."
            ),
        )

    diff = abs(claimed_val - computed_val)
    tolerance = _tolerance_for_unit(claimed_unit, computed_val, active_policy)

    if diff <= tolerance:
        return Verification(
            claim_id=claim.id,
            verdict=VerdictStatus.SUPPORTED,
            evidence_ids=evidence_ids,
            calculation_id=calculation.id,
            explanation=(
                f"Claimed {claim.reported_value} {claim.expected_unit or ''} agrees with "
                f"computed {calculation.output_value} {calculation.unit} "
                f"(diff={diff}, tolerance={tolerance})."
            ),
        )

    return Verification(
        claim_id=claim.id,
        verdict=VerdictStatus.CONTRADICTED,
        evidence_ids=evidence_ids,
        calculation_id=calculation.id,
        explanation=(
            f"Claimed {claim.reported_value} {claim.expected_unit or ''} contradicts "
            f"computed {calculation.output_value} {calculation.unit} "
            f"(diff={diff}, tolerance={tolerance})."
        ),
    )


def _align_units(value: Decimal, unit: str, target_unit: str) -> tuple[Decimal, str]:
    norm = unit.strip().lower()
    target = target_unit.strip().lower()
    if norm.startswith("usd") and target.startswith("usd"):
        return scale_to_base_usd(value, norm)
    return value, norm


def _tolerance_for_unit(unit: str, baseline: Decimal, policy: VerificationPolicy) -> Decimal:
    if unit == "percent":
        return policy.pct_tolerance
    if unit == "percentage_points":
        return policy.pp_tolerance
    if unit == "usd":
        return max(Decimal("1"), abs(baseline) * policy.usd_relative_tolerance)
    return policy.pct_tolerance


def _directional_match(statement: str, computed: Decimal) -> bool:
    lower = statement.lower()
    if any(w in lower for w in ("declined", "decreased", "fell", "reduced", "dropped", "lower")):
        return computed < Decimal("0")
    if any(w in lower for w in ("grew", "increased", "expanded", "rose", "improved", "higher")):
        return computed > Decimal("0")
    return False
