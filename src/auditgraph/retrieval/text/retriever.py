"""Hybrid text retriever backed by Qdrant (dense + sparse BM25 + RRF)."""

import logging
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from auditgraph.core.exceptions import RetrievalError
from auditgraph.core.schemas import Evidence
from auditgraph.ingestion.parsers.docling_parser import ExtractedElement
from auditgraph.retrieval.text.embedder import (
    DeterministicHashEmbedder,
    SparseBM25Encoder,
    TextEmbedder,
)

logger = logging.getLogger("auditgraph.retrieval.text")


class TextChunk(BaseModel):
    """Indexed textual or tabular chunk with provenance metadata."""

    chunk_id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    company_id: UUID
    page_number: int | None = None
    element_type: str
    content: str
    reporting_period: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QdrantHybridTextRetriever:
    """Qdrant-backed retriever supporting dense, sparse, and RRF hybrid search."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        collection_name: str = "auditgraph_text",
        embedder: TextEmbedder | None = None,
        sparse_encoder: SparseBM25Encoder | None = None,
    ) -> None:
        self._client = client or QdrantClient(":memory:")
        self._collection_name = collection_name
        self._embedder: TextEmbedder = embedder or DeterministicHashEmbedder()
        self._sparse = sparse_encoder or SparseBM25Encoder()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection_name):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self._embedder.dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(),
            },
        )

    def index_elements(
        self,
        document_id: UUID,
        company_id: UUID,
        elements: list[ExtractedElement],
        reporting_period: str | None = None,
    ) -> list[TextChunk]:
        """Index structured Docling elements into Qdrant, preserving tables intact."""
        chunks: list[TextChunk] = []
        for elem in elements:
            content = elem.text_content.strip()
            if not content:
                continue
            chunks.append(
                TextChunk(
                    document_id=document_id,
                    company_id=company_id,
                    page_number=elem.page_number,
                    element_type=elem.element_type,
                    content=content,
                    reporting_period=reporting_period,
                    metadata=elem.table_metadata or {},
                )
            )

        if not chunks:
            return []

        dense_vectors = self._embedder.embed_documents([c.content for c in chunks])
        points: list[models.PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vectors, strict=True):
            sparse_idx, sparse_vals = self._sparse.encode(chunk.content)
            points.append(
                models.PointStruct(
                    id=str(chunk.chunk_id),
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(indices=sparse_idx, values=sparse_vals),
                    },
                    payload={
                        "document_id": str(chunk.document_id),
                        "company_id": str(chunk.company_id),
                        "page_number": chunk.page_number,
                        "element_type": chunk.element_type,
                        "content": chunk.content,
                        "reporting_period": chunk.reporting_period,
                        "metadata": chunk.metadata,
                    },
                )
            )

        self._client.upsert(collection_name=self._collection_name, points=points)
        logger.info("Indexed %d text chunks for document %s", len(points), document_id)
        return chunks

    def search(
        self,
        query: str,
        company_id: UUID | None = None,
        document_id: UUID | None = None,
        reporting_period: str | None = None,
        limit: int = 5,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
    ) -> list[Evidence]:
        """Search indexed chunks using dense, sparse, or RRF hybrid retrieval."""
        if not query.strip():
            return []

        query_filter = self._build_filter(company_id, document_id, reporting_period)
        dense_vec = self._embedder.embed_query(query)
        sparse_idx, sparse_vals = self._sparse.encode(query)

        try:
            if mode == "dense":
                res = self._client.query_points(
                    collection_name=self._collection_name,
                    query=dense_vec,
                    using="dense",
                    query_filter=query_filter,
                    limit=limit,
                )
            elif mode == "sparse":
                res = self._client.query_points(
                    collection_name=self._collection_name,
                    query=models.SparseVector(indices=sparse_idx, values=sparse_vals),
                    using="sparse",
                    query_filter=query_filter,
                    limit=limit,
                )
            else:
                res = self._client.query_points(
                    collection_name=self._collection_name,
                    prefetch=[
                        models.Prefetch(query=dense_vec, using="dense", limit=max(limit * 3, 10)),
                        models.Prefetch(
                            query=models.SparseVector(indices=sparse_idx, values=sparse_vals),
                            using="sparse",
                            limit=max(limit * 3, 10),
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    query_filter=query_filter,
                    limit=limit,
                )
        except Exception as exc:
            logger.error("Qdrant text search failed: %s", exc)
            raise RetrievalError(f"Qdrant text search failed: {exc}") from exc

        evidences: list[Evidence] = []
        for point in res.points:
            payload = point.payload or {}
            evidences.append(
                Evidence(
                    source_document_id=UUID(str(payload["document_id"])),
                    page_number=payload.get("page_number"),
                    retrieval_channel=f"text_{mode}",
                    retrieval_score=float(point.score),
                    content=str(payload.get("content", "")),
                    reporting_period=payload.get("reporting_period"),
                )
            )
        return evidences

    @staticmethod
    def _build_filter(
        company_id: UUID | None,
        document_id: UUID | None,
        reporting_period: str | None,
    ) -> models.Filter | None:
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
        if reporting_period is not None:
            must.append(
                models.FieldCondition(
                    key="reporting_period",
                    match=models.MatchValue(value=reporting_period),
                )
            )
        return models.Filter(must=must) if must else None
