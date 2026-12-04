"""The object `analyze()` returns.

OWNERSHIP NOTE
--------------
Defining what a report actually contains is **Task #4 (Ravi)**, not Task #5.
What lives here is the minimum structure needed for `analyze()` to have a
return type at all, so that the pipeline can be wired and tested before the
real schema lands.

Treat these as placeholders with a stable name, not as the final design. When
Task #4 is done, the fields below should be replaced by the agreed report
schema; `analyze()` itself should not need to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schema import Conversation


@dataclass(frozen=True)
class Evidence:
    """One comment cited in support of a claim.

    Filled in by the retrieval stage (Task #6). `score` is the retrieval
    similarity, kept so a reader can tell a strong citation from a weak one.
    """

    utterance_id: str
    text: str
    score: float | None = None


@dataclass(frozen=True)
class Claim:
    """A claim the synthesis stage (Task #7) asserts about the discussion.

    Every claim carries its own evidence: a claim without `evidence` is
    ungrounded, which is exactly what the hallucination-rate metric measures.
    """

    text: str
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Report:
    """The toolkit's output for a single thread.

    `conversation` is the enriched Conversation itself — every stage's output
    is already on it (`discourse_act`, `quality_score`, `embedding`, and
    `metadata`), so nothing is lost by the summary fields being provisional.
    """

    conversation: Conversation
    claims: list[Claim] = field(default_factory=list)
    themes: list[dict[str, Any]] = field(default_factory=list)
    summary: str | None = None
    stages_run: list[str] = field(default_factory=list)
    stages_skipped: dict[str, str] = field(default_factory=dict)

    @property
    def conversation_id(self) -> str:
        return self.conversation.id

    def __len__(self) -> int:
        """Number of utterances analyzed."""
        return len(self.conversation)
