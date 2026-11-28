# AuditGraph

**Vision-Native Multimodal RAG & Agentic Contradiction Engine** for investigating executive financial claims against SEC filings and earnings call transcripts.

## Architecture

`SEC EDGAR / Uploads -> Dual Ingestion (Docling + PyMuPDF) -> Hybrid Text + ColPali Visual Retrieval (Qdrant + RRF) -> Atomic Claim Extraction & Normalization -> Bounded LangGraph Workflow -> Deterministic Decimal Verification -> Canonical JSON / HTML Audit Report`

## Quickstart

1. Start optional external Postgres + Qdrant (defaults to local SQLite + in-memory Qdrant):
   ```powershell
   docker compose up -d
   ```
2. Install dependencies:
   ```powershell
   uv sync --extra dev
   ```
3. Run the API server:
   ```powershell
   uv run uvicorn auditgraph.api.main:app --reload
   ```
4. Run full verification (tests, benchmarks, linter, type checker):
   ```powershell
   uv run pytest -v
   uv run ruff check src tests
   uv run mypy src
   ```

## API Endpoints (`/api/v1`)

- `GET /health` — Service health check
- `POST /api/v1/documents` — Upload and index a filing (PDF/HTML) or transcript (TXT/MD)
- `GET /api/v1/documents/{document_id}` — Get document metadata and status
- `POST /api/v1/audits` — Launch asynchronous LangGraph audit run (`202 Accepted`)
- `GET /api/v1/audits/{audit_id}` — Get audit status (`PENDING -> INGESTING -> EXTRACTING -> VERIFYING -> COMPLETED`)
- `GET /api/v1/audits/{audit_id}/claims` — List extracted atomic claims
- `GET /api/v1/claims/{claim_id}/verification` — Verdict, Decimal calculation trace, and evidence provenance
- `GET /api/v1/evidence/{evidence_id}` — Inspect raw evidence item
- `GET /api/v1/audits/{audit_id}/report` — Canonical structured JSON audit report
- `GET /api/v1/audits/{audit_id}/export?format=json|html` — Exportable audit report
- `POST /api/v1/audits/{audit_id}/review` — Submit human analyst review decision
