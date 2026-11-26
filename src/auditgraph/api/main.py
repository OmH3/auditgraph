"""FastAPI application entrypoint for AuditGraph."""

import logging

from fastapi import FastAPI

from auditgraph import __version__
from auditgraph.config.settings import get_settings
from auditgraph.core.schemas import HealthResponse

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("auditgraph.api")

app = FastAPI(
    title=settings.app_name,
    description="Vision-Native Multimodal RAG & Agentic Contradiction Engine",
    version=__version__,
)


@app.get(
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
