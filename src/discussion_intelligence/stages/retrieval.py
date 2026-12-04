"""Retrieval stage — NOT BUILT. Task #6, owner: Thomas, due 11/28.

THE SLOT
--------
Given a claim or report section, find the comments that support it.

WHAT EXISTS ALREADY
-------------------
* `utterance.embedding` is populated by `EmbeddingStage`, so the thread is
  already a searchable vector set by the time this stage runs.
* `artifacts/evaluation.py` already provides `retrieval_recall_at_k`, which is
  the metric the task asks for. It does not need to be written.

HOW TO FILL IT IN
-----------------
Replace the body of `run` with a real implementation. Keep the contract:
take a Conversation, enrich it, return it. Suggested home for output is
`conversation.metadata["retrieval"]`. A claim's citations in the report schema
(`discussion_intelligence.report`, #37) are the answer key for Recall@k.
"""

from __future__ import annotations

from ..schema import Conversation
from .base import Stage, StageNotImplementedError


class RetrievalStage(Stage):
    """Placeholder for evidence retrieval (Task #6, Thomas)."""

    name = "retrieval"

    def run(self, conversation: Conversation) -> Conversation:
        raise StageNotImplementedError(
            "Evidence retrieval is not built yet (Task #6, owner: Thomas). "
            "Utterance embeddings are already populated by EmbeddingStage, and "
            "retrieval_recall_at_k() already exists in artifacts/evaluation.py."
        )
