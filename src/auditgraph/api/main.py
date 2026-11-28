"""FastAPI application entrypoint for AuditGraph."""

import logging

from fastapi import FastAPI

from auditgraph import __version__
from auditgraph.api.v1.routes import configure_dependencies
from auditgraph.api.v1.routes import router as v1_router
from auditgraph.config.settings import get_settings
from auditgraph.core.schemas import HealthResponse
from auditgraph.persistence.repositories.store import AuditRepository
from auditgraph.retrieval.text.retriever import QdrantHybridTextRetriever
from auditgraph.retrieval.visual.retriever import QdrantVisualRetriever
from auditgraph.services.audit_service import AuditService

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("auditgraph.api")


def create_app(
    database_url: str = "sqlite+pysqlite:///./auditgraph_local.db",
) -> FastAPI:
    """Create and wire the AuditGraph FastAPI application."""
    application = FastAPI(
        title=settings.app_name,
        description="Vision-Native Multimodal RAG & Agentic Contradiction Engine",
        version=__version__,
    )
    repo = AuditRepository(database_url=database_url)
    text_retriever = QdrantHybridTextRetriever()
    visual_retriever = QdrantVisualRetriever()
    service = AuditService(
        repo=repo,
        text_retriever=text_retriever,
        visual_retriever=visual_retriever,
        data_dir=settings.data_dir,
    )
    configure_dependencies(service=service, repo=repo)
    application.include_router(v1_router)

    @application.get(
        "/health",
        summary="Service health check",
        description=(
            "### Functional Overview\n"
            "Returns the runtime status, application name, environment, and version.\n\n"
            "### Validation Behavior\n"
            "- Always returns HTTP 200 when the API process is responsive."
        ),
        response_model=HealthResponse,
        response_description="Current API health status",
        status_code=200,
        operation_id="health_check",
    )
    def health_check() -> HealthResponse:
        """Return service health metadata for readiness and liveness probes."""
        logger.debug("Health check requested")
        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            environment=settings.app_env,
            version=__version__,
        )

    return application


app = create_app()
