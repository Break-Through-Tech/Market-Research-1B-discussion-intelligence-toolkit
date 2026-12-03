"""Synthesis stage — NOT BUILT. Task #7, owner: Daniel, due 11/28.

THE SLOT
--------
Generate the report from retrieved evidence, with every major claim citing the
comment IDs it rests on. "Grounded" means no sentence may assert anything that
is not in the retrieved evidence — that constraint is what the hallucination
rate measures.

WHAT EXISTS ALREADY
-------------------
* `artifacts/llm_access_guide.md` covers model access for this stage: local
  open-weight models first (Qwen2.5-7B-Instruct on a free Colab T4), API
  fallbacks only for faster iteration.
* `Claim` and `Evidence` in `discussion_intelligence.report` are the shapes to
  emit, pending Task #4's final report schema.

HOW TO FILL IT IN
-----------------
Replace the body of `run`. Keep the contract. Write claims to
`conversation.metadata["synthesis"]` or, once the report schema is settled,
have the pipeline carry them onto `Report.claims`.

The guide is explicit that synthesis stays separate from classification: do not
reuse the discourse classifier here.
"""

from __future__ import annotations

from ..schema import Conversation
from .base import Stage, StageNotImplementedError


class SynthesisStage(Stage):
    """Placeholder for grounded LLM synthesis (Task #7, Daniel)."""

    name = "synthesis"

    def run(self, conversation: Conversation) -> Conversation:
        raise StageNotImplementedError(
            "Grounded LLM synthesis is not built yet (Task #7, owner: Daniel). "
            "See artifacts/llm_access_guide.md for model access, and "
            "discussion_intelligence.report.Claim/Evidence for the output shape."
        )
