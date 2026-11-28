"""Deterministic Decimal financial calculations (zero LLM arithmetic)."""

from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID

from auditgraph.core.exceptions import VerificationError
from auditgraph.core.schemas import Calculation

_SCALE_FACTORS: dict[str, Decimal] = {
    "usd": Decimal("1"),
    "usd_thousands": Decimal("1000"),
    "usd_millions": Decimal("1000000"),
    "usd_billions": Decimal("1000000000"),
}


def quantize_decimal(value: Decimal, places: str = "0.01") -> Decimal:
    """Round a Decimal consistently using financial half-up rounding."""
    return value.quantize(Decimal(places), rounding=ROUND_HALF_UP)


def scale_to_base_usd(value: Decimal, unit: str) -> tuple[Decimal, str]:
    """Normalize scaled USD units (thousands/millions/billions) to base USD."""
    normalized = unit.strip().lower()
    if normalized not in _SCALE_FACTORS:
        return value, normalized
    return value * _SCALE_FACTORS[normalized], "usd"


def calculate_absolute_difference(
    prior: Decimal,
    current: Decimal,
    evidence_ids: list[UUID],
    unit: str = "usd",
) -> Calculation:
    """Compute exact (current - prior) difference."""
    diff = quantize_decimal(current - prior)
    return Calculation(
        operation="absolute_difference",
        input_values={"prior": prior, "current": current},
        input_evidence_ids=evidence_ids,
        output_value=diff,
        unit=unit,
    )


def calculate_growth_pct(
    prior: Decimal,
    current: Decimal,
    evidence_ids: list[UUID],
) -> Calculation:
    """Compute relative percentage growth: ((current - prior) / prior) * 100."""
    if prior == Decimal("0"):
        raise VerificationError("Cannot compute percentage growth with zero prior-period value")
    if prior < Decimal("0"):
        raise VerificationError(
            "Relative percentage growth is undefined for negative base values; use absolute diff"
        )
    growth = quantize_decimal(((current - prior) / prior) * Decimal("100"))
    return Calculation(
        operation="relative_growth_pct",
        input_values={"prior": prior, "current": current},
        input_evidence_ids=evidence_ids,
        output_value=growth,
        unit="percent",
    )


def calculate_margin_pct(
    numerator: Decimal,
    denominator: Decimal,
    evidence_ids: list[UUID],
) -> Calculation:
    """Compute margin ratio percentage: (numerator / denominator) * 100."""
    if denominator <= Decimal("0"):
        raise VerificationError("Cannot compute margin percentage with non-positive revenue")
    margin = quantize_decimal((numerator / denominator) * Decimal("100"))
    return Calculation(
        operation="margin_pct",
        input_values={"numerator": numerator, "denominator": denominator},
        input_evidence_ids=evidence_ids,
        output_value=margin,
        unit="percent",
    )


def calculate_percentage_point_change(
    prior_pct: Decimal,
    current_pct: Decimal,
    evidence_ids: list[UUID],
) -> Calculation:
    """Compute percentage-point difference between two margin/rate percentages."""
    pp_change = quantize_decimal(current_pct - prior_pct)
    return Calculation(
        operation="percentage_point_change",
        input_values={"prior_pct": prior_pct, "current_pct": current_pct},
        input_evidence_ids=evidence_ids,
        output_value=pp_change,
        unit="percentage_points",
    )
