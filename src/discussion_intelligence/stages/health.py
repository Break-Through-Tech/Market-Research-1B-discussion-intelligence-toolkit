"""Health stage — the thread's derailment-risk band (MVP conversation health).

Wraps `DerailmentRiskModel` in `artifacts/derailment_risk.py` (#41), frozen in
issue #36. Writes `conversation.metadata["derailment_risk"]`:
`{"risk", "band", "model", "trained_on"}`; the report shows the band.

The model was trained on r/changemyview only (test ROC AUC 0.67), so the band
is a coarse signal, especially on other platforms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema import Conversation
from .base import Stage


class HealthStage(Stage):
    """Score the thread's derailment risk with the frozen `DerailmentRiskModel`.

    Args:
        model: A `DerailmentRiskModel` (or anything with `annotate`). When
            None, loads the frozen file.
        path: Override the model file's location.
        verify: Check the file's hash against the manifest before loading.
    """

    name = "health"

    def __init__(self, model: Any | None = None, *, path: str | Path | None = None,
                 verify: bool = True) -> None:
        if model is not None and not hasattr(model, "annotate"):
            raise TypeError(f"HealthStage needs a DerailmentRiskModel; got {type(model).__name__}.")
        self._model = model
        self.path = path
        self.verify = verify

    @property
    def model(self):
        if self._model is None:
            from .._compat import ensure_artifacts_importable
            from ..models import verified_path

            ensure_artifacts_importable()
            from derailment_risk import DerailmentRiskModel

            self._model = DerailmentRiskModel.load(
                verified_path("conversation_health", self.path, verify=self.verify))
        return self._model

    def run(self, conversation: Conversation) -> Conversation:
        if not conversation.utterances:
            return conversation
        return self.model.annotate(conversation)

    def describe(self) -> dict:
        return {"model": "derailment-risk-mvp", "hash_checked": self.verify}
