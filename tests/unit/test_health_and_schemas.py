"""Phase 0 unit tests for FastAPI health endpoint and core Pydantic schemas."""

from decimal import Decimal
from uuid import uuid4

from fastapi.testclient import TestClient

from auditgraph.api.main import app
from auditgraph.core.enums import ClaimType, VerdictStatus
from auditgraph.core.schemas import Calculation, Claim, Company, Verification


def test_health_endpoint_returns_ok() -> None:
    """Verify /health returns 200 and expected metadata."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "AuditGraph"


def test_claim_and_calculation_decimal_precision() -> None:
    """Verify Claim and Calculation preserve exact Decimal values."""
    company = Company(name="Example Corp", ticker="EXMP", cik="0000123456")
    assert len(company.cik) == 10

    claim = Claim(
        audit_id=uuid4(),
        source_document_id=uuid4(),
        source_span="Q3 Call, para 4",
        original_statement="Revenue grew 20% YoY.",
        atomic_statement="Revenue grew 20% year-over-year.",
        claim_type=ClaimType.NUMERICAL,
        metric="revenue",
        reported_value=Decimal("20.0"),
        expected_unit="percent",
        fiscal_period="FY2025-Q3",
    )
    calc = Calculation(
        operation="yoy_growth_pct",
        input_values={"prior": Decimal("8.0"), "current": Decimal("9.6")},
        input_evidence_ids=[uuid4()],
        output_value=Decimal("20.0"),
        unit="percent",
    )
    verif = Verification(
        claim_id=claim.id,
        verdict=VerdictStatus.SUPPORTED,
        calculation_id=calc.id,
        explanation="Calculated 20.0% matches claimed 20.0%.",
    )
    assert verif.verdict == VerdictStatus.SUPPORTED
    assert calc.output_value == Decimal("20.0")
