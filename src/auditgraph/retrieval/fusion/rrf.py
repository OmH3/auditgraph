"""Reciprocal Rank Fusion (RRF) for combining text and visual retrieval channels."""

from uuid import UUID

from auditgraph.core.schemas import Evidence


def fuse_evidence_rrf(
    ranked_lists: list[tuple[list[Evidence], float]],
    rrf_k: int = 60,
    limit: int = 10,
) -> list[Evidence]:
    """Merge ranked Evidence lists from multiple channels using weighted RRF.

    Deduplicates results sharing the same (source_document_id, page_number, content prefix)
    while retaining the highest-information fields (such as page_image_uri and full content).
    """
    scores: dict[tuple[UUID, int | None, str], float] = {}
    best_item: dict[tuple[UUID, int | None, str], Evidence] = {}
    channels_seen: dict[tuple[UUID, int | None, str], list[str]] = {}
    page_images: dict[tuple[UUID, int], str] = {}

    for evidence_list, weight in ranked_lists:
        for rank, item in enumerate(evidence_list, start=1):
            if item.page_number is not None and item.page_image_uri:
                page_images.setdefault(
                    (item.source_document_id, item.page_number),
                    item.page_image_uri,
                )
            key = (item.source_document_id, item.page_number, item.content[:80])
            scores[key] = scores.get(key, 0.0) + weight / (rrf_k + rank)
            channels_seen.setdefault(key, [])
            if item.retrieval_channel not in channels_seen[key]:
                channels_seen[key].append(item.retrieval_channel)

            if key not in best_item:
                best_item[key] = item.model_copy()
            else:
                existing = best_item[key]
                if not existing.page_image_uri and item.page_image_uri:
                    existing.page_image_uri = item.page_image_uri
                if len(item.content) > len(existing.content):
                    existing.content = item.content

    ordered_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    fused: list[Evidence] = []
    for key in ordered_keys[:limit]:
        ev = best_item[key]
        if not ev.page_image_uri and ev.page_number is not None:
            ev.page_image_uri = page_images.get((ev.source_document_id, ev.page_number))
        ev.retrieval_score = scores[key]
        ev.retrieval_channel = "+".join(channels_seen[key])
        fused.append(ev)
    return fused
