"""Pseudo-Relevance Feedback (PRF) for BM25 query expansion.

Classic IR technique, adapted for a small technical corpus. Steps:

1. Run a lightweight BM25 search with the original query (the "first pass").
2. Treat the top-k hits as relevant — the "feedback documents".
3. Extract the highest-IDF terms from those documents that are NOT already
   in the original query.
4. Append those terms to the query and hand the expanded string back to the
   main BM25 search.

The intuition: if the user asks "how does session management work?" and the
top BM25 hits contain "sqlite fts5 session_db", those corpus-specific terms
are almost certainly the right vocabulary to add. The corpus is its own best
expansion dictionary. Zero tokens, zero latency beyond one extra BM25 pass.

Dense search is left unchanged; this only extends the keyword signal.
"""

from rag.indexing.sparse import tokenize
from rag.retrieval.bm25 import BM25Index


class PRFExpander:
    """Expand a BM25 query using corpus vocabulary from the top feedback docs."""

    def __init__(
        self,
        bm25: BM25Index,
        *,
        feedback_docs: int = 3,
        expansion_terms: int = 5,
    ) -> None:
        self._bm25 = bm25
        self._feedback_docs = feedback_docs
        self._expansion_terms = expansion_terms

    def expand(self, query: str, *, allowed: set[str] | None = None) -> str:
        """Return the query extended with high-IDF terms from the feedback documents.

        Returns the original query unchanged when the first-pass search finds
        nothing or the feedback documents contribute no new vocabulary.
        """
        feedback_hits = self._bm25.search(query, limit=self._feedback_docs, allowed=allowed)
        if not feedback_hits:
            return query
        feedback_ids = {hit.chunk_id for hit in feedback_hits}
        query_tokens = set(tokenize(query))
        expansion = self._bm25.high_idf_terms(
            feedback_ids, query_tokens, top_n=self._expansion_terms
        )
        if not expansion:
            return query
        return query + " " + " ".join(expansion)
