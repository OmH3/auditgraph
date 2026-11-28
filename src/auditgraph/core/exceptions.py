"""Domain exceptions for AuditGraph."""


class AuditGraphError(Exception):
    """Base exception for all AuditGraph domain errors."""


class SecEdgarError(AuditGraphError):
    """Raised when SEC EDGAR API requests or parsing fail."""


class IngestionError(AuditGraphError):
    """Raised when document parsing or page rendering fails."""


class RetrievalError(AuditGraphError):
    """Raised when text or visual retrieval operations fail."""


class ExtractionError(AuditGraphError):
    """Raised when claim extraction or normalization fails."""


class VerificationError(AuditGraphError):
    """Raised when deterministic financial verification fails."""


class PersistenceError(AuditGraphError):
    """Raised when database persistence operations fail."""


class ReportError(AuditGraphError):
    """Raised when report generation or export fails."""
