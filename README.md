# AuditGraph

Vision-Native Multimodal RAG & Agentic Contradiction Engine for investigating financial claims against SEC filings and earnings call transcripts.

## Quickstart (Phase 0)

1. Copy environment variables:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start PostgreSQL and Qdrant:
   ```powershell
   docker compose up -d
   ```
3. Install dependencies and run the API:
   ```powershell
   uv sync --extra dev
   uv run uvicorn auditgraph.api.main:app --reload
   ```
4. Run tests & linter:
   ```powershell
   uv run pytest
   uv run ruff check src tests
   ```
