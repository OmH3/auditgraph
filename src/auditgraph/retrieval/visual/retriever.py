"""Vision-native document page retrieval using Qdrant multi-vector MAX_SIM."""

import logging
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import UUID, uuid4

from PIL import Image
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from auditgraph.core.exceptions import RetrievalError
from auditgraph.core.schemas import Evidence
from auditgraph.retrieval.text.embedder import DeterministicHashEmbedder

logger = logging.getLogger("auditgraph.retrieval.visual")


class VisualPageRecord(BaseModel):
    """Page image metadata indexed for visual retrieval."""

    document_id: UUID
    company_id: UUID
    page_number: int
    image_path: Path
    reporting_period: str | None = None
    caption_hint: str = ""


class VisualEmbedder(Protocol):
    """Protocol for ColPali-style multi-vector page image embedders."""

    @property
    def dimension(self) -> int:
        """Per-patch token vector dimensionality."""
        ...

    def encode_images(self, pages: list[VisualPageRecord]) -> list[list[list[float]]]:
        """Encode each rendered page into a list of patch vectors."""
        ...

    def encode_query(self, query: str) -> list[list[float]]:
        """Encode a text query into query token vectors for MaxSim matching."""
        ...


class PatchSignatureVisualEmbedder:
    """Lightweight multi-vector embedder combining visual grid patches and page hints.

    Produces 128-dim multi-vector token representations compatible with Qdrant's
    MAX_SIM comparator for fast CPU testing without downloading multi-GB VLM weights.
    """

    def __init__(self, dimension: int = 128, grid_size: int = 3) -> None:
        self._dimension = dimension
        self._grid_size = grid_size
        self._token_embedder = DeterministicHashEmbedder(dimension=dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode_images(self, pages: list[VisualPageRecord]) -> list[list[list[float]]]:
        encoded: list[list[list[float]]] = []
        for page in pages:
            patch_vectors = self._image_grid_vectors(page.image_path)
            if page.caption_hint.strip():
                for token in page.caption_hint.split():
                    patch_vectors.append(self._token_embedder.embed_query(token))
            encoded.append(patch_vectors)
        return encoded

    def encode_query(self, query: str) -> list[list[float]]:
        words = [w for w in query.strip().split() if w]
        if not words:
            return [[0.0] * self._dimension]
        return [self._token_embedder.embed_query(word) for word in words]

    def _image_grid_vectors(self, image_path: Path) -> list[list[float]]:
        if not image_path.exists():
            return [[0.0] * self._dimension]

        with Image.open(image_path) as img:
            gray = img.convert("L").resize((self._grid_size * 8, self._grid_size * 8))
            pixels = cast(list[int], list(gray.get_flattened_data()))
            width = gray.width

        vectors: list[list[float]] = []
        cell_w = 8
        for gy in range(self._grid_size):
            for gx in range(self._grid_size):
                vec = [0.0] * self._dimension
                for dy in range(cell_w):
                    for dx in range(cell_w):
                        val = pixels[(gy * cell_w + dy) * width + (gx * cell_w + dx)] / 255.0
                        slot = (dy * cell_w + dx) % self._dimension
                        vec[slot] += val
                norm = sum(v * v for v in vec) ** 0.5
                if norm > 0.0:
                    vec = [v / norm for v in vec]
                vectors.append(vec)
        return vectors


class ColPaliVisualEmbedder:
    """Lazy-loading Hugging Face ColPali multi-vector embedder (vidore/colpali-v1.2-hf)."""

    def __init__(self, model_name: str = "vidore/colpali-v1.2-hf", device: str = "cpu") -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None
        self._processor: Any = None

    @property
    def dimension(self) -> int:
        return 128

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import ColPaliForRetrieval, ColPaliProcessor

        dtype = torch.bfloat16 if self._device != "cpu" else torch.float32
        self._processor = ColPaliProcessor.from_pretrained(self._model_name)
        loaded = ColPaliForRetrieval.from_pretrained(
            self._model_name, torch_dtype=dtype, device_map=self._device
        )
        loaded.eval()  # type: ignore[no-untyped-call]
        self._model = loaded

    def encode_images(self, pages: list[VisualPageRecord]) -> list[list[list[float]]]:
        import torch

        self._load()
        images = [Image.open(p.image_path).convert("RGB") for p in pages]
        batch = self._processor.process_images(images).to(self._device)
        with torch.no_grad():
            outputs = self._model(**batch).embeddings.cpu().float().numpy().tolist()
        return [[list(map(float, tok)) for tok in page_vecs] for page_vecs in outputs]

    def encode_query(self, query: str) -> list[list[float]]:
        import torch

        self._load()
        batch = self._processor.process_queries([query]).to(self._device)
        with torch.no_grad():
            outputs = self._model(**batch).embeddings.cpu().float().numpy().tolist()[0]
        return [list(map(float, tok)) for tok in outputs]


class QdrantVisualRetriever:
    """Vision-native page retriever using Qdrant multi-vector MaxSim late interaction."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        collection_name: str = "auditgraph_visual",
        embedder: VisualEmbedder | None = None,
    ) -> None:
        self._client = client or QdrantClient(":memory:")
        self._collection_name = collection_name
        self._embedder: VisualEmbedder = embedder or PatchSignatureVisualEmbedder()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection_name):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                "colpali": models.VectorParams(
                    size=self._embedder.dimension,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                )
            },
        )

    def index_pages(self, pages: list[VisualPageRecord]) -> int:
        """Index rendered page images into Qdrant multi-vector collection."""
        if not pages:
            return 0

        multi_vectors = self._embedder.encode_images(pages)
        points: list[models.PointStruct] = []
        for page, page_vecs in zip(pages, multi_vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=str(uuid4()),
                    vector={"colpali": page_vecs},
                    payload={
                        "document_id": str(page.document_id),
                        "company_id": str(page.company_id),
                        "page_number": page.page_number,
                        "image_path": str(page.image_path),
                        "reporting_period": page.reporting_period,
                        "caption_hint": page.caption_hint,
                    },
                )
            )

        self._client.upsert(collection_name=self._collection_name, points=points)
        logger.info("Indexed %d visual pages into Qdrant", len(points))
        return len(points)

    def search(
        self,
        query: str,
        company_id: UUID | None = None,
        document_id: UUID | None = None,
        limit: int = 5,
    ) -> list[Evidence]:
        """Search rendered pages via MaxSim late interaction."""
        if not query.strip():
            return []

        must: list[models.Condition] = []
        if company_id is not None:
            must.append(
                models.FieldCondition(
                    key="company_id",
                    match=models.MatchValue(value=str(company_id)),
                )
            )
        if document_id is not None:
            must.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=str(document_id)),
                )
            )
        query_filter = models.Filter(must=must) if must else None

        try:
            query_vecs = self._embedder.encode_query(query)
            res = self._client.query_points(
                collection_name=self._collection_name,
                query=query_vecs,
                using="colpali",
                query_filter=query_filter,
                limit=limit,
            )
        except Exception as exc:
            logger.error("Qdrant visual search failed: %s", exc)
            raise RetrievalError(f"Qdrant visual search failed: {exc}") from exc

        evidences: list[Evidence] = []
        for point in res.points:
            payload = point.payload or {}
            page_no = payload.get("page_number")
            hint = str(payload.get("caption_hint", "")).strip()
            content = hint or f"Rendered visual evidence on page {page_no}"
            evidences.append(
                Evidence(
                    source_document_id=UUID(str(payload["document_id"])),
                    page_number=page_no,
                    page_image_uri=str(payload.get("image_path", "")),
                    retrieval_channel="visual_colpali",
                    retrieval_score=float(point.score),
                    content=content,
                    reporting_period=payload.get("reporting_period"),
                )
            )
        return evidences
