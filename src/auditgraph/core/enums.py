"""Domain enumerations for AuditGraph."""

from enum import StrEnum


class DocumentType(StrEnum):
    """Supported financial source document types."""

    SEC_10K = "10-K"
    SEC_10Q = "10-Q"
    SEC_8K = "8-K"
    TRANSCRIPT = "TRANSCRIPT"
    PRESENTATION = "PRESENTATION"


class ProcessingStatus(StrEnum):
    """Ingestion lifecycle status for a document."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class ClaimType(StrEnum):
    """Classification of extracted executive statements."""

    NUMERICAL = "NUMERICAL"
    COMPARATIVE = "COMPARATIVE"
    TREND = "TREND"
    SEGMENT = "SEGMENT"
    DISCLOSURE = "DISCLOSURE"
    QUALITATIVE = "QUALITATIVE"


class AccountingBasis(StrEnum):
    """Accounting basis for financial metrics."""

    GAAP = "GAAP"
    NON_GAAP = "NON_GAAP"
    ADJUSTED = "ADJUSTED"
    CONSTANT_CURRENCY = "CONSTANT_CURRENCY"
    UNKNOWN = "UNKNOWN"


class VerdictStatus(StrEnum):
    """Verification outcome for a factual claim."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_VERIFIABLE = "NOT_VERIFIABLE"


class AuditRunStatus(StrEnum):
    """Execution status of an end-to-end audit run."""

    PENDING = "PENDING"
    INGESTING = "INGESTING"
    EXTRACTING = "EXTRACTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    PARTIAL_COMPLETION = "PARTIAL_COMPLETION"
    FAILED = "FAILED"
