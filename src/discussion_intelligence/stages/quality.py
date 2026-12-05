"""Quality stage — scores each comment on the four-dimension rubric.

Wraps the TF-IDF scorer in `artifacts/quality_scorer.py` (#31, #35), frozen in
issue #36. It predicts civility, relevance, reasoning and constructiveness on
the rubric's 0-2 scale, plus the probability that a comment makes no claim
(`reasoning_na_prob`).

The scorer is a shortlist tool, not a judge: it is weak on its own (Spearman
0.37-0.66 against LLM labels). Synthesis (#39) picks the strongest claims from
each theme's top-scoring comments.

Writes:
  * `utterance.metadata["quality"]`: the four scores and `reasoning_na_prob`.
  * `utterance.quality_score`: the shortlist ranking score in [0, 1] — the mean
    of reasoning and constructiveness, divided by 2. When the comment likely
    makes no claim (`reasoning_na_prob` > 0.5), constructiveness alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema import Conversation
from .base import Stage

NA_THRESHOLD = 0.5


def ranking_score(scores: dict[str, float]) -> float:
    """The [0, 1] score used to shortlist comments, from rubric scores on 0-2."""
    if scores["reasoning_na_prob"] > NA_THRESHOLD:
        value = scores["constructiveness"] / 2
    else:
        value = (scores["reasoning"] + scores["constructiveness"]) / 4
    return min(max(value, 0.0), 1.0)


class QualityStage(Stage):
    """Score each comment with the frozen `QualityScorer`.

    Args:
        scorer: A fitted `QualityScorer` (or anything with the same `score`
            method). When None, loads the frozen file.
        path: Override the scorer file's location.
        verify: Check the file's hash against the manifest before loading.
    """

    name = "quality"

    def __init__(self, scorer: Any | None = None, *, path: str | Path | None = None,
                 verify: bool = True) -> None:
        if scorer is not None and not hasattr(scorer, "score"):
            raise TypeError(f"QualityStage needs a QualityScorer; got {type(scorer).__name__}.")
        self._scorer = scorer
        self.path = path
        self.verify = verify

    @property
    def scorer(self):
        if self._scorer is None:
            from .._compat import ensure_artifacts_importable
            from ..models import verified_path

            ensure_artifacts_importable()
            from quality_scorer import QualityScorer

            self._scorer = QualityScorer.load(verified_path("comment_quality", self.path, verify=self.verify))
        return self._scorer

    def run(self, conversation: Conversation) -> Conversation:
        import pandas as pd

        def text(u):
            return (u.text_clean or u.text) if u is not None else ""

        utterances = [u for u in conversation.utterances if not u.is_deleted and text(u).strip()]
        if not utterances:
            return conversation
        by_id = {u.id: u for u in conversation.utterances}
        root = text(conversation.root()) if conversation.utterances else ""
        frame = pd.DataFrame({
            "reply": [text(u) for u in utterances],
            "parent": [text(by_id.get(u.parent_id)) for u in utterances],
            "thread_start": [root] * len(utterances),
        })
        scored = self.scorer.score(frame)
        dims = ("civility", "relevance", "reasoning", "constructiveness")
        for utterance, (_, row) in zip(utterances, scored.iterrows()):
            scores = {d: round(float(row[f"{d}_score"]), 4) for d in dims}
            scores["reasoning_na_prob"] = round(float(row["reasoning_na_prob"]), 4)
            utterance.metadata["quality"] = scores
            # Utterance validates on assignment: a score outside [0, 1] raises here.
            utterance.quality_score = ranking_score(scores)
        conversation.metadata["quality_dimensions"] = list(dims)
        return conversation

    def describe(self) -> dict:
        return {"model": "TF-IDF rubric scorer", "hash_checked": self.verify,
                "quality_score": "(reasoning + constructiveness) / 4; constructiveness / 2 if no claim"}
