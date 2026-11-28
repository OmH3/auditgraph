"""Unit tests for claim extraction, normalization, and deterministic verification."""

from decimal import Decimal
from uuid import uuid4

import pytest

from auditgraph.claims.extraction.extractor import ClaimExtractor
from auditgraph.claims.normalization.normalizer import canonicalize_metric, normalize_claim
from auditgraph.core.enums import AccountingBasis, ClaimType, VerdictStatus
from auditgraph.core.exceptions import VerificationError
from auditgraph.core.schemas import Claim
from auditgraph.verification.calculations.engine import (
    calculate_growth_pct,
    calculate_margin_pct,
    calculate_percentage_point_change,
    scale_to_base_usd,
)
from auditgraph.verification.compatibility.checker import (
    CompatibilityContext,
    check_metric_compatibility,
)
from auditgraph.verification.verdicts.classifier import classify_verdict


def test_atomic_claim_extraction_and_normalization() -> None:
    """Verify compound sentences split into atomic claims with normalized metrics & periods."""
    transcript = (
        "Jane Doe - CEO: In Q3 FY2025, sales grew 20%, operating margin expanded by "
        "2 percentage points, and long-term debt declined by 10%.\n"
        "Jane Doe - CEO: Our business is stronger than ever.\n"
    )
    extractor = ClaimExtractor()
    raw = extractor.extract_claims(transcript, audit_id=uuid4(), source_document_id=uuid4())
    normalized = [normalize_claim(c) for c in raw]

    assert len(normalized) == 4
    assert normalized[0].speaker == "Jane Doe - CEO"
    assert normalized[0].metric == "revenue"
    assert normalized[0].reported_value == Decimal("20")
    assert normalized[0].fiscal_period == "FY2025-Q3"
    assert normalized[0].comparison_period == "FY2024-Q3"

    assert normalized[1].metric == "operating_margin"
    assert normalized[1].expected_unit == "percentage_points"

    assert normalized[2].metric == "debt"
    assert normalized[2].reported_value == Decimal("-10")

    assert normalized[3].claim_type == ClaimType.QUALITATIVE
    assert canonicalize_metric("Operating Profit") == "operating_income"


def test_deterministic_calculations_and_edge_cases() -> None:
    """Verify exact Decimal math and explicit guards for zero/negative denominators."""
    ev_id = uuid4()
    growth = calculate_growth_pct(Decimal("8.0"), Decimal("9.6"), [ev_id])
    assert growth.output_value == Decimal("20.00")

    margin = calculate_margin_pct(Decimal("2.4"), Decimal("9.6"), [ev_id])
    assert margin.output_value == Decimal("25.00")

    pp = calculate_percentage_point_change(Decimal("20.0"), Decimal("22.0"), [ev_id])
    assert pp.output_value == Decimal("2.00")

    scaled, unit = scale_to_base_usd(Decimal("9.6"), "usd_billions")
    assert scaled == Decimal("9600000000.0")
    assert unit == "usd"

    with pytest.raises(VerificationError):
        calculate_growth_pct(Decimal("0"), Decimal("5.0"), [ev_id])
    with pytest.raises(VerificationError):
        calculate_growth_pct(Decimal("-2.0"), Decimal("4.0"), [ev_id])
    with pytest.raises(VerificationError):
        calculate_margin_pct(Decimal("1.0"), Decimal("0"), [ev_id])


def test_compatibility_prevents_false_contradictions() -> None:
    """Verify GAAP vs Non-GAAP or period mismatches return AMBIGUOUS, not CONTRADICTED."""
    ev_id = uuid4()
    claim = Claim(
        audit_id=uuid4(),
        source_document_id=uuid4(),
        source_span="line:1",
        original_statement="Non-GAAP operating margin expanded 5 percentage points.",
        atomic_statement="Non-GAAP operating margin expanded 5 percentage points.",
        claim_type=ClaimType.NUMERICAL,
        metric="operating_margin",
        reported_value=Decimal("5"),
        expected_unit="percentage_points",
        fiscal_period="FY2025",
        basis=AccountingBasis.NON_GAAP,
    )
    compat = check_metric_compatibility(
        CompatibilityContext(
            company_id="co1",
            metric="operating_margin",
            fiscal_period="FY2025",
            basis=AccountingBasis.NON_GAAP,
        ),
        CompatibilityContext(
            company_id="co1",
            metric="operating_margin",
            fiscal_period="FY2025",
            basis=AccountingBasis.GAAP,
        ),
    )
    assert not compat.is_compatible

    calc = calculate_percentage_point_change(Decimal("20.0"), Decimal("22.0"), [ev_id])
    verdict = classify_verdict(claim, [ev_id], calculation=calc, compatibility=compat)
    assert verdict.verdict == VerdictStatus.AMBIGUOUS
