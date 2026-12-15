"""Hybrid retrieval: dense (Chroma + MMR) and sparse (SQLite FTS5 BM25), fused with RRF, then reranked."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .models import Models
from .store import Chunk, Store

_COMPARISON_MARKERS = ("compared to", "in contrast", "difference", "whereas", "unlike", "outperform", "versus")


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """score(id) = Σ 1 / (k + rank + 1) over every list the id appears in."""
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item] += 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def mmr(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int, lambda_mult: float = 0.6) -> list[int]:
    """Maximal Marginal Relevance: relevant to the query, but not redundant with each other."""
    if len(doc_vecs) == 0:
        return []
    relevance = doc_vecs @ query_vec
    selected = [int(np.argmax(relevance))]
    candidates = set(range(len(doc_vecs))) - set(selected)
    while candidates and len(selected) < k:
        cand = np.fromiter(candidates, dtype=int)
        redundancy = (doc_vecs[cand] @ doc_vecs[selected].T).max(axis=1)
        best = cand[int(np.argmax(lambda_mult * relevance[cand] - (1 - lambda_mult) * redundancy))]
        selected.append(int(best))
        candidates.remove(int(best))
    return selected


class Retriever:
    def __init__(self, store: Store, models: Models):
        self.store = store
        self.models = models

    def _dense(self, vec: np.ndarray, k: int, doc_ids: Sequence[str] | None) -> list[str]:
        ids, vecs = self.store.vector_search(vec, k * 3, doc_ids)
        return [ids[i] for i in mmr(vec, vecs, k)]

    def search(
        self,
        queries: Sequence[str],
        k: int,
        doc_ids: Sequence[str] | None = None,
        header_boost: bool = False,
    ) -> list[str]:
        """Run every query variant through both retrievers and fuse everything with RRF."""
        vectors = self.models.embed_queries(list(queries))
        ranked_lists: list[list[str]] = []
        for query, vec in zip(queries, vectors):
            dense = self._dense(vec, k * 2, doc_ids)
            sparse = self.store.keyword_search(query, k * 2, doc_ids)
            ranked_lists.append(reciprocal_rank_fusion([dense, sparse]))
        if header_boost:
            # Only first-page chunks that actually match the question — never all of them.
            ranked_lists.append(self.store.keyword_search(queries[0], k, doc_ids, headers_only=True))
        return reciprocal_rank_fusion(ranked_lists)

    def diversify(
        self,
        query: str,
        chunk_ids: list[str],
        doc_ids: Sequence[str] | None,
        target_docs: int,
        per_doc: int,
    ) -> list[str]:
        """Make sure multi-document questions see evidence from several relevant documents."""
        chunks = self.store.get_chunks(chunk_ids)
        present = list(dict.fromkeys(chunks[c].doc_id for c in chunk_ids if c in chunks))
        if len(present) >= target_docs:
            return chunk_ids

        vec = self.models.embed_queries([query])[0]
        if doc_ids and len(doc_ids) <= target_docs:
            # The user picked the documents explicitly: cover each one of them.
            wanted = [d for d in doc_ids if d not in present]
        else:
            # Discover the next most relevant documents from a wider neighbourhood.
            wide_ids, _ = self.store.vector_search(vec, 100, doc_ids)
            wide = self.store.get_chunks(wide_ids)
            wanted = []
            for cid in wide_ids:
                d = wide[cid].doc_id if cid in wide else None
                if d and d not in present and d not in wanted:
                    wanted.append(d)
            wanted = wanted[: target_docs - len(present)]

        extra: list[str] = []
        for doc_id in wanted:
            extra.extend(self._dense(vec, per_doc, [doc_id]))
        return list(dict.fromkeys(chunk_ids + extra))

    def rerank(
        self,
        query: str,
        chunk_ids: Sequence[str],
        top_k: int,
        comparison: bool = False,
        header_boost: bool = False,
    ) -> list[ScoredChunk]:
        chunks_by_id = self.store.get_chunks(chunk_ids)
        chunks = [chunks_by_id[c] for c in chunk_ids if c in chunks_by_id]
        if not chunks:
            return []
        scores = self.models.rerank(query, [c.text for c in chunks]).astype(float)
        for i, chunk in enumerate(chunks):
            text = chunk.text.lower()
            if comparison:
                hits = sum(marker in text for marker in _COMPARISON_MARKERS)
                scores[i] *= 1 + 0.05 * min(hits, 3)
            if header_boost and chunk.is_header:
                scores[i] *= 1.2
        order = np.argsort(-scores)[:top_k]
        return [ScoredChunk(chunks[i], float(min(scores[i], 1.0))) for i in order]
