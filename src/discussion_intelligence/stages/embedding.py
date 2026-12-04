"""Embedding stage — wraps `artifacts/embeddings.py` (Ravi, PR #17).

Writes `utterance.embedding`, the schema slot that already exists for it.
"""

from __future__ import annotations

from ..schema import Conversation
from .base import Stage

#: Chosen in the embedding comparison (PR #17): best quality/cost tradeoff.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingStage(Stage):
    """Embed every utterance's text into `utterance.embedding`.

    The underlying `SentenceTransformerEmbedder` loads its model lazily, so
    constructing this stage is cheap; the model is fetched on first `run` and
    reused for every conversation afterwards.

    Args:
        model_name: A sentence-transformers model name.
        batch_size: Texts encoded per forward pass.
        skip_empty: Leave `embedding` as None for blank or deleted comments
            rather than embedding an empty string.
        revision: Hugging Face commit of the model. Defaults to the revision
            frozen in reports/pipeline-components.json for the default model.
    """

    name = "embedding"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        batch_size: int = 64,
        skip_empty: bool = True,
        revision: str | None = None,
    ) -> None:
        from ..models import embedding_revision

        if revision is None and model_name == DEFAULT_MODEL:
            revision = embedding_revision()
        self.revision = revision
        self.model_name = model_name
        self.batch_size = batch_size
        self.skip_empty = skip_empty
        self._embedder = None

    @property
    def embedder(self):
        if self._embedder is None:
            from .._compat import ensure_artifacts_importable

            ensure_artifacts_importable()
            from embeddings import SentenceTransformerEmbedder

            self._embedder = SentenceTransformerEmbedder(
                self.model_name, batch_size=self.batch_size, revision=self.revision
            )
        return self._embedder

    def run(self, conversation: Conversation) -> Conversation:
        targets = [
            utterance
            for utterance in conversation.utterances
            if not (self.skip_empty and not (utterance.text_clean or utterance.text).strip())
        ]
        if not targets:
            return conversation

        texts = [(u.text_clean or u.text) for u in targets]
        vectors = self.embedder.embed(texts)
        for utterance, vector in zip(targets, vectors):
            utterance.embedding = [float(value) for value in vector]

        conversation.metadata.setdefault("embedding_model", self.model_name)
        return conversation

    def describe(self) -> dict:
        return {"model": self.model_name, "revision": self.revision}
