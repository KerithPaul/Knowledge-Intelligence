"""HyDE — generate a hypothetical document, then embed it for dense retrieval.

A "What is X?" query embeds poorly against documentation chunks because the
query vocabulary ("what", "is") doesn't overlap with documentation vocabulary
("subsystems", "internals", "overview"). HyDE bridges that gap: the LLM writes
a short passage that *would* answer the question, and we embed that passage
(with the passage prefix, not the query prefix) for dense search. BM25 still
uses the original query, so the two signals stay complementary.

Failure is non-fatal: if the LLM call times out or returns empty text, expand()
returns None and the caller falls back to normal query embedding.
"""

import logging

from rag.core.interfaces import LLMClient, LLMMessage
from rag.core.trace import RequestTrace

# Corpus-aware system prompt: naming the domain lets the LLM use the right
# vocabulary (AIAgent, GatewayRunner, run_agent.py, FTS5, etc.) instead of
# generic AI-assistant terms that don't align with the indexed chunks.
_SYSTEM = (
    "You are a technical writer for the Hermes AI agent project and the OpenAI Python SDK. "
    "Hermes is an open-source AI agent with a CLI, messaging gateway, and API server. "
    "Its core components include AIAgent (run_agent.py), tool dispatch, prompt assembly, "
    "SQLite session storage with FTS5, and 20+ messaging platform adapters."
)
_USER_TEMPLATE = (
    "Write a short technical documentation passage (3–5 sentences) that directly "
    "answers the question below. Write as a paragraph from the official documentation, "
    "using specific technical terms from the codebase where appropriate. "
    "Do not start with 'I' or reference yourself.\n\n"
    "Question: {query}\n\nPassage:"
)

logger = logging.getLogger(__name__)


class HyDEExpander:
    """Expand a query into a hypothetical answer passage for dense retrieval."""

    def __init__(self, llm: LLMClient, *, max_tokens: int = 400) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    def expand(self, query: str, *, trace: RequestTrace | None = None) -> str | None:
        """Return a hypothetical passage, or None when the LLM call fails."""
        try:
            response = self._llm.complete(
                [
                    LLMMessage(role="system", content=_SYSTEM),
                    LLMMessage(role="user", content=_USER_TEMPLATE.format(query=query)),
                ],
                temperature=0.0,
                max_tokens=self._max_tokens,
                # Reasoning mode wastes most of a small token budget on internal
                # chain-of-thought before writing the passage. HyDE is a simple
                # generation task; skip it so the full budget goes to output.
                disable_reasoning=True,
                trace=trace,
            )
            text = response.content.strip()
            return text if text else None
        except Exception:
            logger.warning(
                "HyDE expansion failed for query %r; falling back to query embedding", query
            )
            return None
