"""Domain exceptions for AuditGraph."""


class AuditGraphError(Exception):
    """Base exception for all AuditGraph domain errors."""


class SecEdgarError(AuditGraphError):
    """Raised when SEC EDGAR API requests or parsing fail."""


class IngestionError(AuditGraphError):
    """Raised when document parsing or page rendering fails."""
