"""Unit tests for Qdrant hybrid text retrieval, ColPali-style visual retrieval, and RRF."""

from pathlib import Path
from uuid import uuid4

import pymupdf

from auditgraph.ingestion.parsers.docling_parser import ExtractedElement
from auditgraph.ingestion.rendering.page_renderer import render_pdf_pages
from auditgraph.retrieval.fusion.rrf import fuse_evidence_rrf
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever, VisualPageRecord


def test_hybrid_text_retriever_modes_and_filtering() -> None:
    """Verify dense, sparse, and RRF hybrid search plus company metadata filtering."""
    retriever = QdrantHybridTextRetriever()
    company_a = uuid4()
    company_b = uuid4()
    doc_a = uuid4()
    doc_b = uuid4()

    retriever.index_elements(
        document_id=doc_a,
        company_id=company_a,
        reporting_period="FY2025",
        elements=[
            ExtractedElement(
                element_type="table",
                text_content="Total Revenue | FY2024: $8.0B | FY2025: $9.6B",
                page_number=2,
            ),
            ExtractedElement(
                element_type="paragraph",
                text_content="Long-term debt decreased from $5.0B to $4.0B.",
                page_number=5,
            ),
        ],
    )
    retriever.index_elements(
        document_id=doc_b,
        company_id=company_b,
        reporting_period="FY2025",
        elements=[
            ExtractedElement(
                element_type="table",
                text_content="Total Revenue | FY2024: $100B | FY2025: $101B",
                page_number=1,
            ),
        ],
    )

    for mode in ("dense", "sparse", "hybrid"):
        hits = retriever.search("Total Revenue FY2025", company_id=company_a, mode=mode)
        assert len(hits) >= 1
        assert all(h.source_document_id == doc_a for h in hits)
        assert "Revenue" in hits[0].content


def test_visual_retriever_and_rrf_fusion(tmp_path: Path) -> None:
    """Verify Qdrant MAX_SIM visual search and RRF fusion across channels."""
    pdf_path = tmp_path / "charts.pdf"
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Operating Margin Trend Chart FY2025", fontsize=14)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Shareholder Legal Notices", fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    rendered = render_pdf_pages(pdf_path, tmp_path / "pages", dpi=96)
    company_id = uuid4()
    doc_id = uuid4()

    text_ret = QdrantHybridTextRetriever()
    text_ret.index_elements(
        document_id=doc_id,
        company_id=company_id,
        elements=[
            ExtractedElement(
                element_type="paragraph",
                text_content="Operating Margin expanded to 22.0% in FY2025.",
                page_number=1,
            )
        ],
    )

    vis_ret = QdrantVisualRetriever()
    vis_ret.index_pages(
        [
            VisualPageRecord(
                document_id=doc_id,
                company_id=company_id,
                page_number=rendered[0].page_number,
                image_path=rendered[0].image_path,
                caption_hint="Operating Margin Trend Chart FY2025",
            ),
            VisualPageRecord(
                document_id=doc_id,
                company_id=company_id,
                page_number=rendered[1].page_number,
                image_path=rendered[1].image_path,
                caption_hint="Shareholder Legal Notices",
            ),
        ]
    )

    t_hits = text_ret.search("Operating Margin FY2025", company_id=company_id)
    v_hits = vis_ret.search("Operating Margin Chart", company_id=company_id)
    assert len(v_hits) >= 1
    assert v_hits[0].page_number == 1
    assert v_hits[0].page_image_uri is not None

    fused = fuse_evidence_rrf([(t_hits, 1.0), (v_hits, 0.8)], limit=5)
    assert len(fused) >= 1
    assert fused[0].page_image_uri is not None
