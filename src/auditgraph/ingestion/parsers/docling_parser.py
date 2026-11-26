"""Layout-aware document parsing using Docling."""

import logging
from pathlib import Path
from typing import Any

from docling.document_converter import DocumentConverter
from pydantic import BaseModel, Field

from auditgraph.core.exceptions import IngestionError

logger = logging.getLogger("auditgraph.ingestion.parser")


class ExtractedElement(BaseModel):
    """Structured element extracted from a financial document with provenance."""

    element_type: str
    text_content: str
    page_number: int | None = None
    bounding_box: tuple[float, float, float, float] | None = None
    table_metadata: dict[str, Any] | None = None


class ParsedDocument(BaseModel):
    """Structured text, headings, and tables extracted by Docling."""

    source_path: Path
    markdown_text: str
    elements: list[ExtractedElement] = Field(default_factory=list)


class DoclingDocumentParser:
    """Wrapper around Docling's DocumentConverter preserving table structure and provenance."""

    def __init__(self) -> None:
        self._converter = DocumentConverter()

    def parse(self, source_path: Path) -> ParsedDocument:
        """Parse a PDF, HTML, or Markdown file into structured elements."""
        if not source_path.exists():
            raise IngestionError(f"Source file not found: {source_path}")

        try:
            result = self._converter.convert(str(source_path))
            doc = result.document
            elements: list[ExtractedElement] = []

            for item, _level in doc.iterate_items():
                label = str(getattr(item, "label", "paragraph")).lower()
                prov = getattr(item, "prov", []) or []
                page_no = int(prov[0].page_no) if prov and hasattr(prov[0], "page_no") else None
                bbox = self._extract_bbox(prov)

                if "table" in label and hasattr(item, "export_to_dataframe"):
                    df = item.export_to_dataframe()
                    markdown_table = df.to_markdown(index=False) if not df.empty else ""
                    elements.append(
                        ExtractedElement(
                            element_type="table",
                            text_content=markdown_table,
                            page_number=page_no,
                            bounding_box=bbox,
                            table_metadata={
                                "columns": [str(c) for c in df.columns],
                                "num_rows": int(len(df)),
                                "num_cols": int(len(df.columns)),
                            },
                        )
                    )
                else:
                    text = str(getattr(item, "text", "")).strip()
                    if not text:
                        continue
                    elem_type = "heading" if "header" in label or "title" in label else "paragraph"
                    elements.append(
                        ExtractedElement(
                            element_type=elem_type,
                            text_content=text,
                            page_number=page_no,
                            bounding_box=bbox,
                        )
                    )

            return ParsedDocument(
                source_path=source_path,
                markdown_text=doc.export_to_markdown(),
                elements=elements,
            )
        except Exception as exc:
            logger.error("Docling failed parsing %s: %s", source_path, exc)
            raise IngestionError(f"Docling failed parsing {source_path}: {exc}") from exc

    @staticmethod
    def _extract_bbox(prov: list[Any]) -> tuple[float, float, float, float] | None:
        """Extract (l, t, r, b) bounding box from Docling provenance if available."""
        if not prov or not hasattr(prov[0], "bbox") or prov[0].bbox is None:
            return None
        bbox = prov[0].bbox
        return (float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b))
