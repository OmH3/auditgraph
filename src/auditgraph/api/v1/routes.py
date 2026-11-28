"""FastAPI v1 API routes for documents, audits, verifications, evidence, and reports."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
)
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from auditgraph.core.enums import DocumentType
from auditgraph.core.exceptions import IngestionError, ReportError
from auditgraph.core.schemas import (
    AuditRun,
    Calculation,
    Claim,
    Document,
    Evidence,
    Verification,
)
from auditgraph.persistence.repositories.store import AuditRepository, HumanReviewRecord
from auditgraph.reports.generator import (
    AuditReport,
    build_audit_report,
    export_report_html,
    export_report_json,
)
from auditgraph.services.audit_service import AuditService

router = APIRouter(prefix="/api/v1", tags=["auditgraph-v1"])


class ErrorResponse(BaseModel):
    """Standard API error envelope."""

    detail: str


class DocumentUploadResponse(BaseModel):
    """Response returned after document upload and indexing."""

    document: Document
    company_id: UUID


class CreateAuditRequest(BaseModel):
    """Request payload to initiate an asynchronous audit run."""

    company_id: UUID
    transcript_document_id: UUID
    source_document_ids: list[UUID] = Field(default_factory=list)
    reference_period: str | None = None


class ClaimVerificationResponse(BaseModel):
    """Detailed verification result with calculation trace and evidence provenance."""

    verification: Verification
    calculation: Calculation | None = None
    evidences: list[Evidence] = Field(default_factory=list)


class HumanReviewRequest(BaseModel):
    """Request payload for submitting an analyst review decision."""

    claim_id: UUID
    reviewer: str
    decision: Literal["APPROVE", "OVERRIDE_SUPPORTED", "OVERRIDE_CONTRADICTED", "NEEDS_FOLLOWUP"]
    notes: str = ""


class _Container:
    service: AuditService | None = None
    repo: AuditRepository | None = None


_container = _Container()


def configure_dependencies(service: AuditService, repo: AuditRepository) -> None:
    """Bind service and repository instances into the v1 router container."""
    _container.service = service
    _container.repo = repo


def get_audit_service() -> AuditService:
    """Dependency returning configured AuditService."""
    if _container.service is None:
        raise HTTPException(status_code=500, detail="AuditService is not configured")
    return _container.service


def get_repo() -> AuditRepository:
    """Dependency returning configured AuditRepository."""
    if _container.repo is None:
        raise HTTPException(status_code=500, detail="AuditRepository is not configured")
    return _container.repo


@router.post(
    "/documents",
    summary="Upload and index a source financial document or transcript",
    description=(
        "### Functional Overview\n"
        "Uploads a PDF, HTML, or text financial filing/transcript, computes SHA-256 checksum, "
        "runs dual-representation ingestion (Docling + PyMuPDF), and indexes text/visual pages.\n\n"
        "### Validation Behavior\n"
        "- Unsupported file extensions or oversized payloads (>25MB) -> 400"
    ),
    response_model=DocumentUploadResponse,
    response_description="Ingested Document record and resolved company_id",
    status_code=201,
    responses={400: {"model": ErrorResponse, "description": "Invalid document upload"}},
    operation_id="upload_document",
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    company_name: Annotated[str, Form(...)],
    ticker: Annotated[str, Form(...)],
    cik: Annotated[str, Form(...)],
    document_type: Annotated[DocumentType, Form(...)],
    reporting_period: Annotated[str | None, Form()] = None,
    service: AuditService = Depends(get_audit_service),  # noqa: B008
) -> DocumentUploadResponse:
    """Upload, validate, parse, and index a source document."""
    try:
        content = await file.read()
        company = service.register_company(name=company_name, ticker=ticker, cik=cik)
        doc = service.ingest_uploaded_bytes(
            filename=file.filename or "upload.txt",
            content=content,
            company_id=company.id,
            document_type=document_type,
            reporting_period=reporting_period,
        )
        return DocumentUploadResponse(document=doc, company_id=company.id)
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/documents/{document_id}",
    summary="Retrieve document metadata and ingestion status",
    description=(
        "### Functional Overview\n"
        "Returns provenance metadata and processing status for an ingested document."
    ),
    response_model=Document,
    responses={404: {"model": ErrorResponse, "description": "Document not found"}},
    operation_id="get_document",
)
def get_document(
    document_id: UUID,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> Document:
    """Return metadata for a stored document."""
    entry = repo.get_document(document_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return entry[0]


@router.post(
    "/audits",
    summary="Initiate an asynchronous evidence-backed audit run",
    description=(
        "### Functional Overview\n"
        "Creates an AuditRun in PENDING state and schedules the LangGraph claim verification "
        "workflow asynchronously via FastAPI BackgroundTasks.\n\n"
        "### Status Lifecycle\n"
        "`PENDING -> INGESTING -> EXTRACTING -> VERIFYING -> COMPLETED` (or `FAILED`)."
    ),
    response_model=AuditRun,
    status_code=202,
    operation_id="create_audit",
)
def create_audit(
    payload: CreateAuditRequest,
    background_tasks: BackgroundTasks,
    service: AuditService = Depends(get_audit_service),  # noqa: B008
) -> AuditRun:
    """Create an AuditRun and execute verification asynchronously."""
    doc_ids = list(payload.source_document_ids)
    if payload.transcript_document_id not in doc_ids:
        doc_ids.insert(0, payload.transcript_document_id)
    run = service.start_audit(company_id=payload.company_id, source_document_ids=doc_ids)
    background_tasks.add_task(
        service.execute_audit,
        run.id,
        payload.transcript_document_id,
        payload.reference_period,
    )
    return run


@router.get(
    "/audits/{audit_id}",
    summary="Get audit run status and lifecycle timestamps",
    description="### Functional Overview\nRetrieves current AuditRun status and failure details.",
    response_model=AuditRun,
    responses={404: {"model": ErrorResponse, "description": "Audit run not found"}},
    operation_id="get_audit",
)
def get_audit(
    audit_id: UUID,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> AuditRun:
    """Return audit run status."""
    run = repo.get_audit_run(audit_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Audit run not found")
    return run


@router.get(
    "/audits/{audit_id}/claims",
    summary="List extracted and normalized claims for an audit",
    description="### Functional Overview\nReturns all atomic Claim records extracted in an audit.",
    response_model=list[Claim],
    operation_id="list_audit_claims",
)
def list_audit_claims(
    audit_id: UUID,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> list[Claim]:
    """Return all claims belonging to an audit run."""
    return repo.get_claims_for_audit(audit_id)


@router.get(
    "/claims/{claim_id}/verification",
    summary="Get claim verdict, deterministic calculation trace, and evidence",
    description=(
        "### Functional Overview\n"
        "Returns the Verification verdict, Decimal Calculation trace, and linked Evidence records."
    ),
    response_model=ClaimVerificationResponse,
    responses={404: {"model": ErrorResponse, "description": "Verification not found"}},
    operation_id="get_claim_verification",
)
def get_claim_verification(
    claim_id: UUID,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> ClaimVerificationResponse:
    """Return full verification provenance for a claim."""
    result = repo.get_verification_by_claim(claim_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Claim verification not found")
    verification, calculation, evidences = result
    return ClaimVerificationResponse(
        verification=verification,
        calculation=calculation,
        evidences=evidences,
    )


@router.get(
    "/evidence/{evidence_id}",
    summary="Retrieve a specific evidence record and source provenance",
    description="### Functional Overview\nFetches a single Evidence item by UUID.",
    response_model=Evidence,
    responses={404: {"model": ErrorResponse, "description": "Evidence not found"}},
    operation_id="get_evidence",
)
def get_evidence(
    evidence_id: UUID,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> Evidence:
    """Return an Evidence record by ID."""
    ev = repo.get_evidence(evidence_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Evidence not found")
    return ev


@router.get(
    "/audits/{audit_id}/report",
    summary="Get the canonical structured audit report",
    description=(
        "### Functional Overview\n"
        "Builds and returns the canonical AuditReport including executive summary and findings."
    ),
    response_model=AuditReport,
    responses={404: {"model": ErrorResponse, "description": "Audit report not found"}},
    operation_id="get_audit_report",
)
def get_audit_report(
    audit_id: UUID,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> AuditReport:
    """Return canonical AuditReport."""
    try:
        return build_audit_report(audit_id, repo)
    except ReportError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/audits/{audit_id}/export",
    summary="Export the audit report as JSON or HTML",
    description=(
        "### Functional Overview\n"
        "Renders the canonical AuditReport into downloadable JSON or XSS-safe HTML."
    ),
    responses={404: {"model": ErrorResponse, "description": "Audit report not found"}},
    operation_id="export_audit_report",
)
def export_audit_report(
    audit_id: UUID,
    format: Literal["json", "html"] = Query("json"),
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> Response:
    """Export canonical report in JSON or HTML format."""
    try:
        report = build_audit_report(audit_id, repo)
    except ReportError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if format == "html":
        return HTMLResponse(content=export_report_html(report))
    return PlainTextResponse(content=export_report_json(report), media_type="application/json")


@router.post(
    "/audits/{audit_id}/review",
    summary="Submit a human analyst review decision for an audit claim",
    description=(
        "### Functional Overview\n"
        "Records an analyst review decision and notes for ambiguous or high-risk findings."
    ),
    response_model=HumanReviewRecord,
    status_code=201,
    responses={404: {"model": ErrorResponse, "description": "Audit run not found"}},
    operation_id="submit_human_review",
)
def submit_human_review(
    audit_id: UUID,
    payload: HumanReviewRequest,
    repo: AuditRepository = Depends(get_repo),  # noqa: B008
) -> HumanReviewRecord:
    """Persist a human review decision."""
    if repo.get_audit_run(audit_id) is None:
        raise HTTPException(status_code=404, detail="Audit run not found")
    return repo.save_human_review(
        audit_id=audit_id,
        claim_id=payload.claim_id,
        reviewer=payload.reviewer,
        decision=payload.decision,
        notes=payload.notes,
    )
