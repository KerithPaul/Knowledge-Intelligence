"""PRFExpander and BM25Index.high_idf_terms expand BM25 queries from corpus vocabulary."""

import pytest

from rag.indexing.records import ChunkRecord
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.prf import PRFExpander


def _record(chunk_id: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        source="doc.md",
        doc_title="Doc",
        heading_path=("Doc",),
        text=text,
        token_count=10,
        index=0,
        oversized=False,
        orphan=False,
    )


# ---------------------------------------------------------------------------
# BM25Index.high_idf_terms
# ---------------------------------------------------------------------------


def test_rare_terms_rank_above_common_terms() -> None:
    index = BM25Index.build(
        [
            _record("d1", "rare_term common common common"),
            _record("d2", "other_rare common common"),
            _record("d3", "common common common common"),
        ],
        k1=1.2,
        b=0.75,
    )
    # rare_term appears only in d1 → highest IDF among d1's tokens
    terms = index.high_idf_terms({"d1"}, exclude_tokens=set(), top_n=2)
    assert terms[0] == "rare_term"


def test_exclude_tokens_are_not_returned() -> None:
    index = BM25Index.build(
        [_record("d1", "cat dog rare_term")],
        k1=1.2,
        b=0.75,
    )
    terms = index.high_idf_terms({"d1"}, exclude_tokens={"cat", "dog"}, top_n=5)
    assert "cat" not in terms
    assert "dog" not in terms
    assert "rare_term" in terms


def test_unknown_chunk_id_returns_empty() -> None:
    index = BM25Index.build(
        [_record("d1", "cat dog")],
        k1=1.2,
        b=0.75,
    )
    assert index.high_idf_terms({"does_not_exist"}, exclude_tokens=set(), top_n=5) == []


def test_top_n_limits_the_result() -> None:
    index = BM25Index.build(
        [_record("d1", "alpha beta gamma delta epsilon")],
        k1=1.2,
        b=0.75,
    )
    terms = index.high_idf_terms({"d1"}, exclude_tokens=set(), top_n=2)
    assert len(terms) <= 2


def test_top_n_zero_raises() -> None:
    index = BM25Index.build([_record("d1", "cat")], k1=1.2, b=0.75)
    with pytest.raises(ValueError, match="top_n"):
        index.high_idf_terms({"d1"}, exclude_tokens=set(), top_n=0)


# ---------------------------------------------------------------------------
# PRFExpander
# ---------------------------------------------------------------------------


def test_expansion_adds_corpus_terms_not_in_query() -> None:
    index = BM25Index.build(
        [
            _record("d1", "aiagent run_agent session storage sqlite"),
            _record("d2", "aiagent prompt assembly tool dispatch"),
            _record("d3", "gateway runner platform adapters"),
        ],
        k1=1.2,
        b=0.75,
    )
    prf = PRFExpander(index, feedback_docs=1, expansion_terms=3)
    expanded = prf.expand("aiagent")
    assert expanded.startswith("aiagent")
    assert len(expanded.split()) > 1


def test_query_tokens_not_duplicated_in_expansion() -> None:
    index = BM25Index.build(
        [_record("d1", "session storage sqlite fts5 database")],
        k1=1.2,
        b=0.75,
    )
    prf = PRFExpander(index, feedback_docs=1, expansion_terms=5)
    expanded = prf.expand("session storage")
    tokens = expanded.split()
    assert tokens.count("session") == 1
    assert tokens.count("storage") == 1


def test_no_bm25_hits_returns_original_unchanged() -> None:
    index = BM25Index.build(
        [_record("d1", "completely unrelated content here")],
        k1=1.2,
        b=0.75,
    )
    prf = PRFExpander(index, feedback_docs=1, expansion_terms=3)
    result = prf.expand("xyzzy ???")
    assert result == "xyzzy ???"


def test_allowed_filter_restricts_feedback_documents() -> None:
    index = BM25Index.build(
        [
            _record("allowed", "aiagent session storage sqlite"),
            _record("blocked", "aiagent gateway runner platform"),
        ],
        k1=1.2,
        b=0.75,
    )
    prf = PRFExpander(index, feedback_docs=2, expansion_terms=10)
    expanded = prf.expand("aiagent", allowed={"allowed"})
    # terms from the blocked chunk must not appear
    assert "gateway" not in expanded
    assert "runner" not in expanded
    assert "platform" not in expanded
