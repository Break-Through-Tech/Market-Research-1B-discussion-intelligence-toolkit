"""Quality stage — wraps `artifacts/conversation_quality.py` (Norah, PR #18).

Writes `utterance.quality_score`, the probability that a comment is civil, in
[0.0, 1.0].

Not in `default_stages()`, because it needs a model that has already been fit.
Construct it with one and pass it to `analyze()`.

KNOWN LIMITATION
----------------
This scores civility only. A polite but useless comment scores well. The
four-dimension rubric (civility, relevance, reasoning, constructiveness) is
Norah's PR #31, still open at the time of writing; when its scorer lands, this
stage should carry all four dimensions rather than one. `quality_score` keeps
the aggregate; per-dimension scores belong in `utterance.metadata["quality"]`.
"""

from __future__ import annotations

from typing import Any

from ..schema import Conversation
from .base import Stage


class QualityStage(Stage):
    """Score each utterance's quality with a fitted `QualityModel`.

    Args:
        model: A fitted `QualityModel` whose pipeline accepts a list of strings
            (the text model path). The feature-model path takes a DataFrame of
            structural features instead and is not wired here — see
            `conversation_quality.feature_model`.
    """

    name = "quality"

    def __init__(self, model: Any) -> None:
        if not hasattr(model, "quality_scores"):
            raise TypeError(
                "QualityStage needs a fitted QualityModel (it must expose "
                f"quality_scores); got {type(model).__name__}."
            )
        self.model = model

    def run(self, conversation: Conversation) -> Conversation:
        utterances = [u for u in conversation.utterances if (u.text_clean or u.text).strip()]
        if not utterances:
            return conversation

        texts = [(u.text_clean or u.text) for u in utterances]
        scores = self.model.quality_scores(texts)

        for utterance, score in zip(utterances, scores):
            # Utterance validates on assignment: a score outside [0, 1] raises here.
            utterance.quality_score = float(score)

        conversation.metadata["quality_dimensions"] = ["civility"]
        return conversation
