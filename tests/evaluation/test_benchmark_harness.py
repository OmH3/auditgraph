"""Evaluation harness benchmarking retrieval (dense vs hybrid vs visual) & verification."""

import json
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pymupdf

from auditgraph.core.enums import ClaimType, VerdictStatus
from auditgraph.core.schemas import Claim
from auditgraph.ingestion.parsers.docling_parser import ExtractedElement
from auditgraph.ingestion.rendering.page_renderer import render_pdf_pages
from auditgraph.retrieval.fusion.rrf import fuse_evidence_rrf
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever, VisualPageRecord
from auditgraph.verification.calculations.engine import (
    calculate_growth_pct,
    calculate_percentage_point_change,
)
from auditgraph.verification.verdicts.classifier import classify_verdict


def _mrr_at_k(ranked_pages: list[int | None], expected: int) -> float:
    for idx, page in enumerate(ranked_pages, start=1):
        if page == expected:
            return 1.0 / idx
    return 0.0


def test_retrieval_and_verification_benchmarks(tmp_path: Path) -> None:
    """Benchmark retrieval modes and deterministic verification accuracy on eval_dataset.json."""
    dataset_path = Path(__file__).resolve().parents[2] / "benchmarks" / "eval_dataset.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))

    company_id = uuid4()
    doc_id = uuid4()

    # Build PDF pages for visual retriever
    pdf_path = tmp_path / "bench.pdf"
    pdf = pymupdf.open()  # type: ignore[no-untyped-call]
    for item in data["corpus"]:
        page = pdf.new_page()
        page.insert_text((72, 72), item["caption"], fontsize=12)
    pdf.save(str(pdf_path))
    pdf.close()
    rendered = render_pdf_pages(pdf_path, tmp_path / "pages", dpi=96)

    text_ret = QdrantHybridTextRetriever()
    text_ret.index_elements(
        document_id=doc_id,
        company_id=company_id,
        elements=[
            ExtractedElement(
                element_type=item["type"],
                text_content=item["text"],
                page_number=item["page"],
            )
            for item in data["corpus"]
        ],
    )

    vis_ret = QdrantVisualRetriever()
    vis_ret.index_pages(
        [
            VisualPageRecord(
                document_id=doc_id,
                company_id=company_id,
                page_number=item["page"],
                image_path=rendered[item["page"] - 1].image_path,
                caption_hint=item["caption"],
            )
            for item in data["corpus"]
        ]
    )

    hybrid_visual_mrr = 0.0
    for q in data["retrieval_queries"]:
        t_hits = text_ret.search(q["query"], company_id=company_id, limit=3, mode="hybrid")
        v_hits = vis_ret.search(q["query"], company_id=company_id, limit=3)
        fused = fuse_evidence_rrf([(t_hits, 1.0), (v_hits, 1.0)], limit=3)
        pages = [h.page_number for h in fused]
        assert q["expected_page"] in pages
        hybrid_visual_mrr += _mrr_at_k(pages, q["expected_page"])

    mean_mrr = hybrid_visual_mrr / len(data["retrieval_queries"])
    assert mean_mrr >= 0.8

    # Verification accuracy & zero false-contradiction rate
    ev_id = uuid4()
    false_contradictions = 0
    for case in data["verification_cases"]:
        claim = Claim(
            audit_id=uuid4(),
            source_document_id=doc_id,
            source_span=case["id"],
            original_statement=case["statement"],
            atomic_statement=case["statement"],
            claim_type=ClaimType.NUMERICAL,
            metric=case["metric"],
            reported_value=Decimal(case["reported_value"]),
            expected_unit=case["unit"],
            fiscal_period="FY2025",
        )
        if case["unit"] == "percentage_points":
            calc = calculate_percentage_point_change(
                Decimal(case["prior"]), Decimal(case["current"]), [ev_id]
            )
        else:
            calc = calculate_growth_pct(
                Decimal(case["prior"]), Decimal(case["current"]), [ev_id]
            )
        verdict = classify_verdict(claim, [ev_id], calculation=calc)
        assert verdict.verdict.value == case["expected_verdict"]
        if (
            case["expected_verdict"] == VerdictStatus.SUPPORTED.value
            and verdict.verdict == VerdictStatus.CONTRADICTED
        ):
            false_contradictions += 1

    assert false_contradictions == 0
