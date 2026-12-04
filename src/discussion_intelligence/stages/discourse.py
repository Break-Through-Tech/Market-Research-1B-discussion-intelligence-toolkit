"""Discourse stage — wraps `artifacts/discourse_transformer.py` (Jay, PR #21).

Writes `utterance.discourse_act`: question, answer, agreement, disagreement,
elaboration, and so on.

The checkpoint is the parent-context model frozen in issue #36, kept out of
Git (about 255 MB). `default_stages()` includes this stage when the checkpoint
is at `data/local/discourse_transformer/parent_context/best`; its folder hash is
checked against `reports/pipeline-components.json` before loading.

Parent context: PR #24 (Daniel) showed that giving the model the comment being
replied to raises test macro F1 from 0.4996 to 0.5766. A checkpoint records
whether it was trained that way in its `discourse_settings.json`; this stage
reads that setting and supplies parent text when the checkpoint expects it.
"""

from __future__ import annotations

from pathlib import Path

from ..schema import Conversation
from .base import Stage


class DiscourseStage(Stage):
    """Label each utterance with its discourse act.

    Args:
        checkpoint: Directory holding a fine-tuned checkpoint and its
            `discourse_settings.json`. Defaults to the frozen checkpoint.
        verify: Check the checkpoint's folder hash against the manifest.
        batch_size: Utterances per forward pass.
        device: Torch device override; defaults to CUDA when available.
    """

    name = "discourse"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        batch_size: int = 32,
        device: str | None = None,
        verify: bool = True,
    ) -> None:
        from ..models import DEFAULT_PATHS

        self.checkpoint = Path(checkpoint) if checkpoint is not None else DEFAULT_PATHS["discourse"]
        self.verify = verify
        self.batch_size = batch_size
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from ..models import verified_path

            verified_path("discourse", self.checkpoint, verify=self.verify)
            from .._compat import ensure_artifacts_importable

            ensure_artifacts_importable()
            from discourse_transformer import DiscourseTransformer

            self._model = DiscourseTransformer(str(self.checkpoint), device=self.device)
        return self._model

    def run(self, conversation: Conversation) -> Conversation:
        utterances = [u for u in conversation.utterances if (u.text_clean or u.text).strip()]
        if not utterances:
            return conversation

        model = self.model
        texts = [(u.text_clean or u.text) for u in utterances]

        if model.settings.get("parent_context"):
            by_id = {u.id: u for u in conversation.utterances}
            parents = []
            for utterance in utterances:
                parent = by_id.get(utterance.parent_id) if utterance.parent_id else None
                parents.append((parent.text_clean or parent.text) if parent else "")
            predictions = model._predict(texts, parents, self.batch_size)
        else:
            predictions = model.predict(texts, batch_size=self.batch_size)

        for utterance, label in zip(utterances, predictions):
            utterance.discourse_act = label

        conversation.metadata["discourse_checkpoint"] = str(self.checkpoint)
        return conversation

    def describe(self) -> dict:
        return {"model": "DistilBERT, parent context", "checkpoint": self.checkpoint.name,
                "hash_checked": self.verify}
