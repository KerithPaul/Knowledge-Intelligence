"""Dense search, BM25, RRF, then a cross-encoder rerank.

Passage text comes from the chunk file indexing reads. The Qdrant payload
is used to read ``chunk_id`` and the dense score. A point whose chunk id
is missing from that file is a stale index.

`top_n` is the candidate cut for each list and for the fused list. The
reranker scores those candidates. `top_k` is how many it returns.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from rag.core.config import PROJECT_ROOT, Settings
from rag.core.errors import RetrievalError
from rag.core.interfaces import EmbeddingClient, LLMClient, Reranker
from rag.core.trace import RequestTrace, open_span
from rag.indexing.records import ChunkRecord, load_chunk_records, validate_records
from rag.retrieval.bm25 import BM25Hit, BM25Index
from rag.retrieval.dense import DenseHit, dense_search, require_collection
from rag.retrieval.filters import MetadataFilter
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.hyde import HyDEExpander
from rag.retrieval.multi_query import MultiQueryExpander
from rag.retrieval.prf import PRFExpander
from rag.retrieval.types import RetrievedChunk


@dataclass(frozen=True)
class _Fused:
    record: ChunkRecord
    rrf_score: float
    dense_score: float | None
    dense_rank: int | None
    bm25_score: float | None
    bm25_rank: int | None


class Retriever:
    """Search one indexed corpus. Build it once and call `retrieve` per query."""

    def __init__(
        self,
        records: Sequence[ChunkRecord],
        *,
        embedder: EmbeddingClient,
        client: QdrantClient,
        reranker: Reranker,
        settings: Settings,
        llm: LLMClient | None = None,
    ) -> None:
        validate_records(records)
        if embedder.dimension != settings.embeddings.dimension:
            raise RetrievalError(
                f"embedder dimension is {embedder.dimension}, "
                f"settings say {settings.embeddings.dimension}"
            )
        self._records = list(records)
        self._by_id = {record.chunk_id: record for record in self._records}
        retrieval = settings.retrieval
        self._bm25 = BM25Index.build(
            self._records,
            k1=retrieval.bm25_k1,
            b=retrieval.bm25_b,
        )
        self._embedder = embedder
        self._client = client
        self._reranker = reranker
        self._settings = settings
        self._hyde: HyDEExpander | None = (
            HyDEExpander(llm, max_tokens=retrieval.hyde.max_tokens)
            if retrieval.hyde.enabled and llm is not None
            else None
        )
        self._multi_query: MultiQueryExpander | None = (
            MultiQueryExpander(max_variants=retrieval.multi_query.max_variants)
            if retrieval.multi_query.enabled
            else None
        )
        # PRF is built after self._bm25 so it can hold a reference to it.
        self._prf: PRFExpander | None = (
            PRFExpander(
                self._bm25,
                feedback_docs=retrieval.prf.feedback_docs,
                expansion_terms=retrieval.prf.expansion_terms,
            )
            if retrieval.prf.enabled
            else None
        )

    def retrieve(
        self,
        query: str,
        *,
        metadata_filter: MetadataFilter | None = None,
        top_n: int | None = None,
        top_k: int | None = None,
        trace: RequestTrace | None = None,
    ) -> list[RetrievedChunk]:
        """Return reranked chunks, best first. An unknown query term still searches densely."""

        cleaned = query.strip()
        if not cleaned:
            raise ValueError("query text is empty")
        pool = self._settings.retrieval.top_n if top_n is None else top_n
        keep = self._settings.retrieval.top_k if top_k is None else top_k
        if pool <= 0 or keep <= 0:
            raise ValueError("top_n and top_k must be positive")
        if keep > pool:
            raise ValueError("top_k must be less than or equal to top_n")
        allowed = self._allowed(metadata_filter)

        # HyDE: generate a hypothetical passage to embed for the original query.
        # Falls back to plain query embedding when disabled or the LLM call fails.
        dense_text = cleaned
        hyde_active = False
        if self._hyde is not None:
            with open_span(trace, "retrieval.hyde", observation="span") as span:
                hypothetical = self._hyde.expand(cleaned, trace=trace)
                hyde_active = hypothetical is not None
                span.set(generated=hyde_active)
            if hypothetical is not None:
                dense_text = hypothetical

        # Multi-query: deterministic reformulations of the original query.
        # variants[0] is always cleaned; additional variants get query embedding.
        variants: list[str] = (
            self._multi_query.expand(cleaned)
            if self._multi_query is not None
            else [cleaned]
        )

        # Dense search: one pass per variant.
        # variants[0] uses HyDE text (or plain query); rest always use query embedding.
        all_dense_hits: list[list[DenseHit]] = []
        with open_span(trace, "retrieval.dense", observation="retriever") as span:
            for i, variant in enumerate(variants):
                if i == 0:
                    vec = (
                        self._embedder.embed_passages([dense_text], trace=trace)[0]
                        if hyde_active
                        else self._embedder.embed_query(variant, trace=trace)
                    )
                else:
                    vec = self._embedder.embed_query(variant, trace=trace)
                hits = dense_search(
                    self._client,
                    self._settings.qdrant,
                    vec,
                    limit=pool,
                    metadata_filter=metadata_filter,
                )
                for hit in hits:
                    if hit.chunk_id not in self._by_id:
                        raise RetrievalError(
                            f"Qdrant returned chunk {hit.chunk_id}, which is not in the chunk file. "
                            "Run python -m rag.indexing before searching."
                        )
                all_dense_hits.append(hits)
            span.set(
                count=sum(len(h) for h in all_dense_hits),
                collection=self._settings.qdrant.collection,
            )

        # PRF: expand the original query with high-IDF terms from its top BM25 hits.
        # Dense search is unaffected; this only extends the keyword signal.
        bm25_base = (
            self._prf.expand(cleaned, allowed=allowed)
            if self._prf is not None
            else cleaned
        )

        # BM25 search: PRF-expanded original + additional multi-query variants (plain).
        all_bm25_hits: list[list[BM25Hit]] = []
        with open_span(trace, "retrieval.bm25", observation="retriever") as span:
            bm25_queries = [bm25_base] + variants[1:]
            for bm25_q in bm25_queries:
                all_bm25_hits.append(self._bm25.search(bm25_q, limit=pool, allowed=allowed))
            span.set(count=sum(len(h) for h in all_bm25_hits))

        # RRF: merge every dense and BM25 ranked list.
        with open_span(trace, "retrieval.rrf", observation="span") as span:
            all_rankings = (
                [[hit.chunk_id for hit in h] for h in all_dense_hits]
                + [[hit.chunk_id for hit in h] for h in all_bm25_hits]
            )
            fused = reciprocal_rank_fusion(
                all_rankings,
                k=self._settings.retrieval.rrf_k,
                limit=pool,
            )
            span.set(count=len(fused), k=self._settings.retrieval.rrf_k)
        if not fused:
            with open_span(trace, "retrieval.rerank", observation="span") as span:
                span.set(count=0)
            return []

        # Score metadata is taken from the first variant (original query) so the
        # displayed dense/BM25 ranks reflect the unmodified query, not reformulations.
        dense_by_id = {hit.chunk_id: hit for hit in all_dense_hits[0]}
        bm25_by_id = {hit.chunk_id: hit for hit in all_bm25_hits[0]}
        candidates = [
            _fuse_one(chunk_id, score, dense_by_id, bm25_by_id, self._by_id)
            for chunk_id, score in fused
        ]
        texts = [candidate.record.text for candidate in candidates]
        rerank_queries = (
            variants
            if self._settings.retrieval.multi_query.rerank_all_variants
            else [cleaned]
        )
        # Score every candidate against each query and keep the best score, so
        # a reformulation the reranker likes can rescue a chunk it dislikes
        # under the user's original wording.
        rerank_scores: list[float] = []
        for index, rerank_query in enumerate(rerank_queries):
            scores = self._reranker.score(rerank_query, texts, trace=trace)
            if len(scores) != len(candidates):
                raise RetrievalError(
                    f"reranker returned {len(scores)} scores for {len(candidates)} candidates"
                )
            rerank_scores = (
                list(scores)
                if index == 0
                else [max(old, new) for old, new in zip(rerank_scores, scores, strict=True)]
            )
        if len(rerank_scores) != len(candidates):
            raise RetrievalError(
                f"reranker returned {len(rerank_scores)} scores for {len(candidates)} candidates"
            )
        order = sorted(
            zip(candidates, rerank_scores, strict=True),
            key=lambda item: (-item[1], -item[0].rrf_score, item[0].record.chunk_id),
        )
        chosen = order[:keep]
        return [
            _to_result(rank, candidate, score)
            for rank, (candidate, score) in enumerate(chosen, start=1)
        ]

    def _allowed(self, metadata_filter: MetadataFilter | None) -> set[str] | None:
        if metadata_filter is None or metadata_filter.is_empty():
            return None
        return {record.chunk_id for record in self._records if metadata_filter.matches(record)}


def open_retriever(
    settings: Settings,
    *,
    processed_dir: Path | None = None,
    records: Sequence[ChunkRecord] | None = None,
    embedder: EmbeddingClient | None = None,
    client: QdrantClient | None = None,
    reranker: Reranker | None = None,
    llm: LLMClient | None = None,
) -> Retriever:
    """Load the chunk file, check it matches Qdrant, and build a retriever.

    The weights for the embedder and the reranker load on the first query.
    When hyde.enabled is true, an LLM client is built and passed to the retriever.
    """

    from rag.core.clients import build_embedding_client, build_llm_client, build_reranker
    from rag.indexing.store import build_qdrant_client

    directory = processed_dir if processed_dir is not None else PROJECT_ROOT / "data" / "processed"
    loaded = (
        list(records) if records is not None else load_chunk_records(directory / "chunks.jsonl")
    )
    vector_client = embedder if embedder is not None else build_embedding_client(settings)
    qdrant = client if client is not None else build_qdrant_client(settings.qdrant)
    ranker = reranker if reranker is not None else build_reranker(settings)
    require_collection(qdrant, settings.qdrant, len(loaded))
    llm_client: LLMClient | None = None
    if settings.retrieval.hyde.enabled:
        llm_client = llm if llm is not None else build_llm_client(settings)
    return Retriever(
        loaded,
        embedder=vector_client,
        client=qdrant,
        reranker=ranker,
        settings=settings,
        llm=llm_client,
    )


def _fuse_one(chunk_id, rrf_score, dense_by_id, bm25_by_id, by_id) -> _Fused:
    record = by_id.get(chunk_id)
    if record is None:
        raise RetrievalError(
            f"fused chunk {chunk_id} is not in the chunk file. "
            "Run python -m rag.indexing before searching."
        )
    dense = dense_by_id.get(chunk_id)
    bm25 = bm25_by_id.get(chunk_id)
    return _Fused(
        record=record,
        rrf_score=rrf_score,
        dense_score=None if dense is None else dense.score,
        dense_rank=None if dense is None else dense.rank,
        bm25_score=None if bm25 is None else bm25.score,
        bm25_rank=None if bm25 is None else bm25.rank,
    )


def _to_result(rank: int, candidate: _Fused, rerank_score: float) -> RetrievedChunk:
    record = candidate.record
    return RetrievedChunk(
        rank=rank,
        chunk_id=record.chunk_id,
        source=record.source,
        doc_title=record.doc_title,
        heading_path=record.heading_path,
        text=record.text,
        token_count=record.token_count,
        index=record.index,
        oversized=record.oversized,
        orphan=record.orphan,
        dense_score=candidate.dense_score,
        dense_rank=candidate.dense_rank,
        bm25_score=candidate.bm25_score,
        bm25_rank=candidate.bm25_rank,
        rrf_score=candidate.rrf_score,
        rerank_score=rerank_score,
    )
