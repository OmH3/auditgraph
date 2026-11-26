"""Unit tests for Stage 2 dual-representation ingestion (PyMuPDF + Docling)."""

from pathlib import Path
from uuid import uuid4

import pymupdf  # type: ignore[import-untyped]

from auditgraph.core.enums import DocumentType, ProcessingStatus
from auditgraph.ingestion.normalization.pipeline import ingest_local_document
from auditgraph.ingestion.rendering.page_renderer import render_pdf_pages


def _create_sample_financial_pdf(pdf_path: Path) -> None:
    """Create a synthetic 1-page financial PDF with heading, text, and table-like rows."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Consolidated Statements of Operations", fontsize=14)
    page.insert_text((72, 110), "Metric                 FY2024      FY2025", fontsize=11)
    page.insert_text((72, 130), "Total Revenue          $8.0B       $9.6B", fontsize=11)
    page.insert_text((72, 150), "Operating Income       $1.6B       $2.4B", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()


def test_render_pdf_pages_creates_png(tmp_path: Path) -> None:
    """Verify PyMuPDF renders each PDF page into a valid PNG with dimensions."""
    pdf_path = tmp_path / "sample.pdf"
    _create_sample_financial_pdf(pdf_path)

    pages = render_pdf_pages(pdf_path, tmp_path / "pages", dpi=100)
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert pages[0].image_path.exists()
    assert pages[0].width > 0 and pages[0].height > 0


def test_ingest_local_document_dual_representation(tmp_path: Path) -> None:
    """Verify ingest_local_document produces both structured elements and page images."""
    pdf_path = tmp_path / "filing.pdf"
    _create_sample_financial_pdf(pdf_path)

    ingested = ingest_local_document(
        file_path=pdf_path,
        company_id=uuid4(),
        document_type=DocumentType.SEC_10K,
        artifacts_dir=tmp_path / "artifacts",
        reporting_period="FY2025",
    )

    assert ingested.document.processing_status == ProcessingStatus.READY
    assert len(ingested.document.checksum) == 64
    assert len(ingested.rendered_pages) == 1
    assert "Consolidated Statements of Operations" in ingested.markdown_text
    assert len(ingested.elements) >= 1
