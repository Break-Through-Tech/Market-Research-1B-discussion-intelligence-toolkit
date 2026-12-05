"""Retrieval stage and `search()` — find the comments behind a claim or question (issue #38).

Wraps `artifacts/retrieval.py`: BM25 keyword scores and embedding similarity,
combined by reciprocal rank fusion (`hybrid`, the default). On the evaluation
in `reports/retrieval/` it ties with embeddings alone and beats keywords alone.

`RetrievalStage` runs after synthesis and widens each claim's evidence
(`artifacts/claim_support.py`): it retrieves the top comments for the claim
from the whole thread, and one Claude call per thread confirms which of them
make or support it, with exact quotes. Confirmed comments become ordinary,
quote-checked citations, so `n_speakers` shows how widely a point is made, not
only among the comments synthesis saw. Similarity alone is not used to decide:
it kept mostly comments on the same topic that made a different point.

`search(thread, "what do people say about parking?")` ranks a thread's
comments against any question; run `analyze()` first so comments have
embeddings, otherwise it falls back to keyword search.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from ..schema import Conversation
from .base import Stage, anthropic_client, api_access_errors

Embed = Callable[[Sequence[str]], Any]
_EMBEDDERS: dict[tuple[str, str | None], Any] = {}


def _default_embed(conversation: Conversation) -> Embed | None:
    """Embed queries with the model that embedded the comments (None if they have no embeddings)."""
    from .._compat import ensure_artifacts_importable
    from ..models import embedding_revision
    from .embedding import DEFAULT_MODEL

    model = conversation.metadata.get("embedding_model")
    if model is None:
        return None
    revision = embedding_revision() if model == DEFAULT_MODEL else None
    if (model, revision) not in _EMBEDDERS:
        ensure_artifacts_importable()
        from embeddings import SentenceTransformerEmbedder

        _EMBEDDERS[(model, revision)] = SentenceTransformerEmbedder(model, revision=revision)
    return _EMBEDDERS[(model, revision)].embed


def search(conversation: Conversation, query: str, *, k: int = 10, method: str = "hybrid",
           embed: Embed | None = None) -> list[dict[str, Any]]:
    """The `k` comments most relevant to `query`, best first: `{utterance_id, score, rank}`."""
    from .._compat import ensure_artifacts_importable

    ensure_artifacts_importable()
    from retrieval import ThreadIndex

    index = ThreadIndex.from_conversation(conversation)
    embed = embed or (_default_embed(conversation) if index.vectors is not None else None)
    vector = embed([query])[0] if embed is not None and method != "bm25" else None
    if vector is None and method == "dense":
        raise ValueError("dense search needs comment embeddings; run analyze() first")
    return [hit.__dict__ for hit in index.search(query, vector, k=k, method=method)]


class RetrievalStage(Stage):
    """Add more quote-checked citations to each synthesized claim: retrieve, then verify.

    For each claim, the top `k` comments it doesn't cite (hybrid search over the
    whole thread) go to one Claude call per thread, which confirms those that
    make or support the claim and quotes them. Confirmed comments become
    citations; `n_speakers` is recomputed. Needs API access, like synthesis.

    Args:
        client: An `anthropic.Anthropic` client (or a stand-in); created on first use when None.
        k: Candidates per claim.
        method: `hybrid`, `dense` or `bm25` ranking.
        embed: Function turning texts into vectors; defaults to the comments' embedding model.
        model, effort: Claude model and reasoning effort for the verification call.
    """

    name = "retrieval"

    def __init__(self, client: Any | None = None, *, k: int | None = None, method: str = "hybrid",
                 embed: Embed | None = None, model: str | None = None, effort: str | None = None) -> None:
        from .._compat import ensure_artifacts_importable

        ensure_artifacts_importable()
        import claim_support

        self._client = client
        self.k = k or claim_support.DEFAULT_CANDIDATES
        self.method, self.embed = method, embed
        self.model = model or claim_support.DEFAULT_MODEL
        self.effort = effort or claim_support.DEFAULT_EFFORT

    @property
    def client(self):
        if self._client is None:
            self._client = anthropic_client("Claim support")
        return self._client

    def run(self, conversation: Conversation) -> Conversation:
        import claim_support
        from ..report import THEMES_KEY

        themes = conversation.metadata.get(THEMES_KEY) or []
        claims = [claim for theme in themes for claim in theme.claims]
        if not claims:
            conversation.metadata["retrieval"] = {"status": "skipped", "reason": "no claims to support"}
            return conversation
        embed = self.embed
        if embed is None and all(u.embedding is not None for u in conversation.utterances if not u.is_deleted):
            embed = _default_embed(conversation)
        with api_access_errors():
            info = claim_support.support_claims(conversation, claims, self.client, k=self.k, method=self.method,
                                                embed=embed, model=self.model, effort=self.effort)
        conversation.metadata["retrieval"] = {"status": "ok", **info}
        return conversation

    def describe(self) -> dict:
        return {"method": self.method, "k": self.k, "model": self.model, "effort": self.effort}
