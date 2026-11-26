"""Core Pydantic data contracts shared across AuditGraph stages."""

from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from auditgraph.core.enums import (
    AccountingBasis,
    AuditRunStatus,
    ClaimType,
    DocumentType,
    ProcessingStatus,
    VerdictStatus,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Company(BaseModel):
    """Publicly traded company identity."""

    id: UUID = Field(default_factory=uuid4)
    name: str
    ticker: str
    cik: str = Field(description="10-digit zero-padded SEC Central Index Key")


class Document(BaseModel):
    """Ingested financial filing or transcript with provenance metadata."""

    id: UUID = Field(default_factory=uuid4)
    company_id: UUID
    document_type: DocumentType
    source_url: str | None = None
    original_filename: str
    checksum: str
    filing_date: date | None = None
    reporting_period: str | None = None
    processing_status: ProcessingStatus = ProcessingStatus.PENDING
    created_at: datetime = Field(default_factory=_utcnow)


class Claim(BaseModel):
    """Atomic verifiable claim extracted from an earnings call or presentation."""

    id: UUID = Field(default_factory=uuid4)
    audit_id: UUID
    source_document_id: UUID
    source_span: str
    speaker: str | None = None
    original_statement: str
    atomic_statement: str
    claim_type: ClaimType
    metric: str | None = None
    reported_value: Decimal | None = None
    expected_unit: str | None = None
    fiscal_period: str | None = None
    comparison_period: str | None = None
    basis: AccountingBasis = AccountingBasis.UNKNOWN
    ambiguity_flags: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    """Retrieved textual, tabular, or visual evidence with exact provenance."""

    id: UUID = Field(default_factory=uuid4)
    source_document_id: UUID
    page_number: int | None = None
    page_image_uri: str | None = None
    retrieval_channel: str
    retrieval_score: float
    content: str
    reporting_period: str | None = None


class Calculation(BaseModel):
    """Deterministic financial calculation record (Decimal-backed)."""

    id: UUID = Field(default_factory=uuid4)
    operation: str
    input_values: dict[str, Decimal]
    input_evidence_ids: list[UUID]
    output_value: Decimal
    unit: str
    calculation_version: str = "0.1.0"


class Verification(BaseModel):
    """Final verdict and explanation for an atomic claim."""

    id: UUID = Field(default_factory=uuid4)
    claim_id: UUID
    verdict: VerdictStatus
    evidence_ids: list[UUID] = Field(default_factory=list)
    calculation_id: UUID | None = None
    explanation: str
    verified_at: datetime = Field(default_factory=_utcnow)


class AuditRun(BaseModel):
    """Top-level audit workflow execution record."""

    id: UUID = Field(default_factory=uuid4)
    company_id: UUID
    status: AuditRunStatus = AuditRunStatus.PENDING
    source_document_ids: list[UUID] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None
    failure_details: str | None = None


class HealthResponse(BaseModel):
    """API health check response contract."""

    status: str
    app_name: str
    environment: str
    version: str
