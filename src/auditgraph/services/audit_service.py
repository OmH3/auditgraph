"""Application service layer orchestrating ingestion, retrieval, and verification."""

import hashlib
import logging
from pathlib import Path
from uuid import UUID

from auditgraph.agents.graphs.verification_graph import ClaimVerificationWorkflow
from auditgraph.claims.extraction.extractor import ClaimExtractor
from auditgraph.claims.normalization.normalizer import normalize_claim
from auditgraph.core.enums import AuditRunStatus, DocumentType, ProcessingStatus
from auditgraph.core.exceptions import IngestionError
from auditgraph.core.schemas import AuditRun, Company, Document
from auditgraph.ingestion.normalization.pipeline import ingest_local_document
from auditgraph.ingestion.parsers.docling_parser import DoclingDocumentParser, ExtractedElement
from auditgraph.observability.metrics import AuditTelemetry, track_stage
from auditgraph.persistence.repositories.store import AuditRepository
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever, VisualPageRecord

logger = logging.getLogger("auditgraph.services.audit")

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".htm", ".html"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


class AuditService:
    """Coordinates document ingestion, indexing, and LangGraph audit execution."""

    def __init__(
        self,
        repo: AuditRepository,
        text_retriever: QdrantHybridTextRetriever,
        visual_retriever: QdrantVisualRetriever,
        data_dir: Path,
        parser: DoclingDocumentParser | None = None,
    ) -> None:
        self._repo = repo
        self._text_retriever = text_retriever
        self._visual_retriever = visual_retriever
        self._data_dir = data_dir
        self._parser = parser
        self._extractor = ClaimExtractor()

    def register_company(self, name: str, ticker: str, cik: str) -> Company:
        """Persist or fetch a company record."""
        company = Company(name=name, ticker=ticker.upper(), cik=cik.zfill(10))
        return self._repo.upsert_company(company)

    def ingest_uploaded_bytes(
        self,
        filename: str,
        content: bytes,
        company_id: UUID,
        document_type: DocumentType,
        reporting_period: str | None = None,
    ) -> Document:
        """Validate, store, parse, and index an uploaded financial document or transcript."""
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise IngestionError(f"Unsupported file extension: {suffix}")
        if len(content) > MAX_UPLOAD_BYTES:
            raise IngestionError("Uploaded file exceeds 25 MB limit")

        uploads_dir = self._data_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        checksum = hashlib.sha256(content).hexdigest()
        safe_filename = f"{checksum[:12]}_{Path(filename).name}"
        file_path = uploads_dir / safe_filename
        file_path.write_bytes(content)

        if suffix in {".txt", ".md"}:
            doc = Document(
                company_id=company_id,
                document_type=document_type,
                original_filename=Path(filename).name,
                checksum=checksum,
                reporting_period=reporting_period,
                processing_status=ProcessingStatus.READY,
            )
            self._repo.save_document(doc, local_path=str(file_path))
            if document_type != DocumentType.TRANSCRIPT:
                text = content.decode("utf-8", errors="replace")
                elements = [
                    ExtractedElement(
                        element_type="paragraph", text_content=p.strip(), page_number=1
                    )
                    for p in text.split("\n\n")
                    if p.strip()
                ]
                self._text_retriever.index_elements(
                    doc.id, company_id, elements, reporting_period=reporting_period
                )
            return doc

        ingested = ingest_local_document(
            file_path=file_path,
            company_id=company_id,
            document_type=document_type,
            artifacts_dir=self._data_dir / "artifacts",
            reporting_period=reporting_period,
            parser=self._parser,
        )
        self._repo.save_document(ingested.document, local_path=str(file_path))
        self._text_retriever.index_elements(
            ingested.document.id,
            company_id,
            ingested.elements,
            reporting_period=reporting_period,
        )
        if ingested.rendered_pages:
            page_records = [
                VisualPageRecord(
                    document_id=ingested.document.id,
                    company_id=company_id,
                    page_number=p.page_number,
                    image_path=p.image_path,
                    reporting_period=reporting_period,
                    caption_hint=self._page_hint(ingested.elements, p.page_number),
                )
                for p in ingested.rendered_pages
            ]
            self._visual_retriever.index_pages(page_records)
        return ingested.document

    def start_audit(self, company_id: UUID, source_document_ids: list[UUID]) -> AuditRun:
        """Create and persist a PENDING AuditRun record."""
        run = AuditRun(
            company_id=company_id,
            status=AuditRunStatus.PENDING,
            source_document_ids=source_document_ids,
        )
        return self._repo.create_audit_run(run)

    def execute_audit(
        self,
        audit_id: UUID,
        transcript_document_id: UUID,
        reference_period: str | None = None,
    ) -> AuditTelemetry:
        """Execute claim extraction, normalization, and LangGraph verification."""
        telemetry = AuditTelemetry()
        run = self._repo.get_audit_run(audit_id)
        if run is None:
            return telemetry

        try:
            self._repo.update_audit_status(audit_id, AuditRunStatus.INGESTING)
            doc_entry = self._repo.get_document(transcript_document_id)
            if doc_entry is None:
                raise IngestionError(f"Transcript document {transcript_document_id} not found")
            transcript_doc, local_path = doc_entry
            if local_path is None:
                raise IngestionError(f"Transcript document {transcript_document_id} has no file")
            transcript_text = Path(local_path).read_text(encoding="utf-8", errors="replace")

            self._repo.update_audit_status(audit_id, AuditRunStatus.EXTRACTING)
            with track_stage(telemetry, "extract_and_normalize"):
                raw_claims = self._extractor.extract_claims(
                    transcript_text=transcript_text,
                    audit_id=audit_id,
                    source_document_id=transcript_doc.id,
                )
                claims = [normalize_claim(c, reference_period=reference_period) for c in raw_claims]
                telemetry.claims_extracted = len(claims)

            self._repo.update_audit_status(audit_id, AuditRunStatus.VERIFYING)
            workflow = ClaimVerificationWorkflow(
                text_retriever=self._text_retriever,
                visual_retriever=self._visual_retriever,
            )
            with track_stage(telemetry, "langgraph_verify"):
                for claim in claims:
                    state = workflow.run(claim, run.company_id)
                    verification = state.get("verification")
                    if verification is None:
                        continue
                    self._repo.save_claim_result(
                        audit_id=audit_id,
                        claim=claim,
                        evidences=state.get("evidence", []),
                        calculation=state.get("calculation"),
                        verification=verification,
                    )
                    telemetry.claims_verified += 1

            self._repo.update_audit_status(audit_id, AuditRunStatus.COMPLETED)
            logger.info("Audit %s completed (%d claims)", audit_id, telemetry.claims_verified)
            return telemetry
        except Exception as exc:
            logger.exception("Audit %s failed: %s", audit_id, exc)
            self._repo.update_audit_status(audit_id, AuditRunStatus.FAILED, str(exc))
            return telemetry

    @staticmethod
    def _page_hint(elements: list[ExtractedElement], page_number: int) -> str:
        snippets = [
            el.text_content[:160]
            for el in elements
            if el.page_number == page_number
        ]
        return " ".join(snippets)[:500]
