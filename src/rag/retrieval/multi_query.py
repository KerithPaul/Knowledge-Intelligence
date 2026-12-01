"""Deterministic multi-query expansion — no LLM, no network, zero token cost.

User queries are written in natural language ("how does the agent loop work?").
Documentation chunks are written in technical prose ("AIAgent run cycle internals").
They share almost no surface vocabulary, so a single embedding often misses the
right chunk. Multi-query bridges this by producing 2-3 reformulations that push
toward the documentation vocabulary.

Three templates, always in this order:
1. Original query (unchanged).
2. Noun phrase: stop words and question words stripped, leaving content tokens.
3. Intent-expanded: noun phrase + a domain suffix inferred from the question type.
   "work/function" cues → "internals implementation"
   "configure/settings" cues → "configuration settings"
   "what is/define" cues → "overview definition"
   anything else → "reference guide"

Duplicates and empty strings are silently dropped. The list never exceeds
`max_variants` entries. The original is always the first element.
"""

import re

_TOKEN = re.compile(r"[a-z0-9_]+")

_STOP_WORDS = frozenset({
    "what", "how", "why", "when", "where", "which", "who",
    "does", "do", "can", "is", "are", "was", "were",
    "i", "my", "our", "me", "we", "this", "that",
    "the", "a", "an", "in", "of", "to", "for", "with", "about",
    "get", "make", "use",
})

_INTERNALS_CUES = frozenset({
    "work", "works", "function", "functions",
    "behave", "behaves", "structured",
    "implement", "implements", "implemented",
})
_CONFIG_CUES = frozenset({
    "configure", "configuration", "setup",
    "enable", "disable", "install",
    "setting", "settings", "option", "options",
})
_DEFINITION_CUES = frozenset({
    "define", "definition", "explain", "explanation",
    "overview", "mean", "means", "describe",
})


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _infer_suffix(token_set: set[str]) -> str:
    if token_set & _INTERNALS_CUES:
        return "internals implementation"
    if token_set & _CONFIG_CUES:
        return "configuration settings"
    if "what" in token_set or token_set & _DEFINITION_CUES:
        return "overview definition"
    return "reference guide"


class MultiQueryExpander:
    """Expand a user query into several reformulations without any LLM call."""

    def __init__(self, *, max_variants: int = 3) -> None:
        if max_variants < 1:
            raise ValueError("max_variants must be at least 1")
        self._max = max_variants

    def expand(self, query: str) -> list[str]:
        """Return up to max_variants unique reformulations, original query first."""
        tokens = _tokenize(query)
        content = [t for t in tokens if t not in _STOP_WORDS]

        seen: set[str] = set()
        result: list[str] = []

        def _add(text: str) -> None:
            norm = text.strip()
            if norm and norm not in seen and len(result) < self._max:
                seen.add(norm)
                result.append(norm)

        _add(query)

        if content:
            _add(" ".join(content))

        if content:
            suffix = _infer_suffix(set(tokens))
            _add(" ".join(content) + " " + suffix)

        return result if result else [query]
