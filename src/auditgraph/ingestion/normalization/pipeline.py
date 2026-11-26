"""Dual-representation ingestion pipeline combining Docling and PyMuPDF."""

import hashlib
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field

from auditgraph.core.enums import DocumentType, ProcessingStatus
from auditgraph.core.schemas import Document
from auditgraph.ingestion.parsers.docling_parser import DoclingDocumentParser, ExtractedElement
from auditgraph.ingestion.rendering.page_renderer import RenderedPage, render_pdf_pages


class IngestedDocument(BaseModel):
    """Unified output of Stage 2: structured elements + visual page images."""

    document: Document
    markdown_text: str
    elements: list[ExtractedElement] = Field(default_factory=list)
    rendered_pages: list[RenderedPage] = Field(default_factory=list)


def ingest_local_document(
    file_path: Path,
    company_id: UUID,
    document_type: DocumentType,
    artifacts_dir: Path,
    reporting_period: str | None = None,
    parser: DoclingDocumentParser | None = None,
) -> IngestedDocument:
    """Ingest a local PDF/HTML document into both structured and visual representations."""
    checksum = hashlib.sha256(file_path.read_bytes()).hexdigest()
    doc_record = Document(
        company_id=company_id,
        document_type=document_type,
        original_filename=file_path.name,
        checksum=checksum,
        reporting_period=reporting_period,
        processing_status=ProcessingStatus.PROCESSING,
    )

    active_parser = parser or DoclingDocumentParser()
    parsed = active_parser.parse(file_path)

    rendered_pages: list[RenderedPage] = []
    if file_path.suffix.lower() == ".pdf":
        pages_dir = artifacts_dir / str(doc_record.id) / "pages"
        rendered_pages = render_pdf_pages(file_path, pages_dir)

    doc_record.processing_status = ProcessingStatus.READY
    return IngestedDocument(
        document=doc_record,
        markdown_text=parsed.markdown_text,
        elements=parsed.elements,
        rendered_pages=rendered_pages,
    )
