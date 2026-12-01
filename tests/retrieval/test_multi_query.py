"""MultiQueryExpander generates deterministic query reformulations."""

import pytest

from rag.retrieval.multi_query import MultiQueryExpander


def test_original_query_is_always_first() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("how does session storage work?")
    assert result[0] == "how does session storage work?"


def test_noun_phrase_strips_stop_words() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("how does session storage work?")
    noun_phrase = result[1]
    assert "session" in noun_phrase
    assert "storage" in noun_phrase
    assert "how" not in noun_phrase
    assert "does" not in noun_phrase


def test_internals_cue_produces_internals_suffix() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("how does the agent work?")
    assert any("internals" in v for v in result)


def test_config_cue_produces_configuration_suffix() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("how do I configure the gateway?")
    assert any("configuration" in v for v in result)


def test_what_is_query_produces_definition_suffix() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("what is AIAgent?")
    assert any("definition" in v or "overview" in v for v in result)


def test_no_duplicates_in_result() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("session storage")
    assert len(result) == len(set(result))


def test_max_variants_is_respected() -> None:
    expander = MultiQueryExpander(max_variants=2)
    result = expander.expand("how does session storage work?")
    assert len(result) <= 2


def test_all_content_query_still_returns_original() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("SQLite FTS5 session storage")
    assert result[0] == "SQLite FTS5 session storage"
    assert len(result) >= 1


def test_empty_query_does_not_crash() -> None:
    expander = MultiQueryExpander(max_variants=3)
    # whitespace-only → still returns something
    result = expander.expand("   ")
    assert isinstance(result, list)
    assert len(result) >= 1


def test_max_variants_less_than_one_raises() -> None:
    with pytest.raises(ValueError, match="max_variants"):
        MultiQueryExpander(max_variants=0)


def test_at_most_three_variants_by_default() -> None:
    expander = MultiQueryExpander(max_variants=3)
    result = expander.expand("how does session storage work in Hermes?")
    assert len(result) <= 3
