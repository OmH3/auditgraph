"""PDF page rendering using PyMuPDF for AuditGraph's visual representation."""

import logging
from pathlib import Path

import pymupdf
from pydantic import BaseModel

from auditgraph.core.exceptions import IngestionError

logger = logging.getLogger("auditgraph.ingestion.rendering")


class RenderedPage(BaseModel):
    """Metadata and local path for a rendered PDF page image."""

    page_number: int
    image_path: Path
    width: int
    height: int
    dpi: int


def render_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    dpi: int = 150,
) -> list[RenderedPage]:
    """Render every page of a PDF file to PNG images and return page metadata."""
    if not pdf_path.exists():
        raise IngestionError(f"PDF file not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[RenderedPage] = []

    try:
        with pymupdf.open(pdf_path) as doc:  # type: ignore[no-untyped-call]
            zoom = dpi / 72.0
            matrix = pymupdf.Matrix(zoom, zoom)  # type: ignore[no-untyped-call]
            for idx, page in enumerate(doc, start=1):
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                image_path = output_dir / f"page_{idx:04d}.png"
                pixmap.save(str(image_path))
                rendered.append(
                    RenderedPage(
                        page_number=idx,
                        image_path=image_path,
                        width=pixmap.width,
                        height=pixmap.height,
                        dpi=dpi,
                    )
                )
        logger.info("Rendered %d pages from %s", len(rendered), pdf_path.name)
        return rendered
    except Exception as exc:
        logger.error("Failed rendering PDF %s: %s", pdf_path, exc)
        raise IngestionError(f"Failed rendering PDF {pdf_path}: {exc}") from exc
