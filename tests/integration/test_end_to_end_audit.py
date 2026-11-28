"""End-to-end vertical-slice integration test through FastAPI v1 API."""

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from auditgraph.api.main import create_app
from auditgraph.api.v1.routes import get_audit_service
from auditgraph.core.enums import AuditRunStatus, VerdictStatus
from auditgraph.persistence.repositories.store import AuditRepository
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever
from auditgraph.services.audit_service import AuditService


def _create_filing_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    lines = [
        "Consolidated Statements of Operations (GAAP)",
        "Metric              FY2024      FY2025",
        "Total Revenue       $8.0B       $9.6B",
        "Operating Margin    20.0%       22.0%",
        "Long-Term Debt      $5.0B       $4.0B",
    ]
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 22
    doc.save(str(pdf_path))
    doc.close()


def test_end_to_end_five_claim_vertical_slice(tmp_path: Path) -> None:
    """Upload 10-K PDF + 5-claim transcript, run audit, verify verdicts, report, and review."""
    app = create_app(database_url=f"sqlite+pysqlite:///{tmp_path / 'test.db'}")
    # Isolate data_dir in tmp_path
    repo = AuditRepository(database_url=f"sqlite+pysqlite:///{tmp_path / 'test.db'}")
    service = AuditService(
        repo=repo,
        text_retriever=QdrantHybridTextRetriever(),
        visual_retriever=QdrantVisualRetriever(),
        data_dir=tmp_path / "data",
    )
    from auditgraph.api.v1.routes import configure_dependencies

    configure_dependencies(service=service, repo=repo)
    assert get_audit_service() is service

    client = TestClient(app)

    pdf_path = tmp_path / "exmp_10k.pdf"
    _create_filing_pdf(pdf_path)

    # 1. Upload 10-K PDF
    with pdf_path.open("rb") as f:
        doc_resp = client.post(
            "/api/v1/documents",
            data={
                "company_name": "Example Corp",
                "ticker": "EXMP",
                "cik": "123456",
                "document_type": "10-K",
                "reporting_period": "FY2025",
            },
            files={"file": ("exmp_10k.pdf", f, "application/pdf")},
        )
    assert doc_resp.status_code == 201
    filing_id = doc_resp.json()["document"]["id"]
    company_id = doc_resp.json()["company_id"]

    # 2. Upload 5-claim earnings call transcript
    transcript_text = (
        b"CEO: In FY2025, total revenue grew 20%. "
        b"Operating margin expanded by 5 percentage points. "
        b"Long-term debt declined by 20%. "
        b"Free cash flow grew 15%. "
        b"Our business is stronger than ever.\n"
    )
    tx_resp = client.post(
        "/api/v1/documents",
        data={
            "company_name": "Example Corp",
            "ticker": "EXMP",
            "cik": "123456",
            "document_type": "TRANSCRIPT",
            "reporting_period": "FY2025",
        },
        files={"file": ("q4_call.txt", transcript_text, "text/plain")},
    )
    assert tx_resp.status_code == 201
    transcript_id = tx_resp.json()["document"]["id"]

    # 3. Start Audit (TestClient runs BackgroundTasks synchronously before returning)
    audit_resp = client.post(
        "/api/v1/audits",
        json={
            "company_id": company_id,
            "transcript_document_id": transcript_id,
            "source_document_ids": [filing_id],
            "reference_period": "FY2025",
        },
    )
    assert audit_resp.status_code == 202
    audit_id = audit_resp.json()["id"]

    status_resp = client.get(f"/api/v1/audits/{audit_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == AuditRunStatus.COMPLETED.value

    # 4. Inspect claims and verifications
    claims_resp = client.get(f"/api/v1/audits/{audit_id}/claims")
    assert claims_resp.status_code == 200
    claims = claims_resp.json()
    assert len(claims) == 5

    # 5. Canonical report + HTML export
    report_resp = client.get(f"/api/v1/audits/{audit_id}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    summary = report["summary"]
    assert summary["total_claims"] == 5
    assert summary["supported"] == 2  # Revenue 20% + Debt -20%
    assert summary["contradicted"] == 1  # Operating margin 5pp vs actual 2pp
    assert summary["insufficient_evidence"] == 1  # Free cash flow not in filing
    assert summary["not_verifiable"] == 1  # Stronger than ever

    # Check claim verification detail & evidence endpoint
    first_claim_id = claims[0]["id"]
    verif_resp = client.get(f"/api/v1/claims/{first_claim_id}/verification")
    assert verif_resp.status_code == 200
    ev_ids = verif_resp.json()["verification"]["evidence_ids"]
    if ev_ids:
        ev_resp = client.get(f"/api/v1/evidence/{ev_ids[0]}")
        assert ev_resp.status_code == 200

    html_resp = client.get(f"/api/v1/audits/{audit_id}/export?format=html")
    assert html_resp.status_code == 200
    assert "Example Corp" in html_resp.text
    assert VerdictStatus.CONTRADICTED.value in html_resp.text

    # 6. Human review submission
    review_resp = client.post(
        f"/api/v1/audits/{audit_id}/review",
        json={
            "claim_id": first_claim_id,
            "reviewer": "analyst@example.com",
            "decision": "APPROVE",
            "notes": "Verified against page 1 financial table.",
        },
    )
    assert review_resp.status_code == 201
