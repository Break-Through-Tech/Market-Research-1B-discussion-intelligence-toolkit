"""Synthesis stage — writes each theme's summary and strongest claims with Claude.

Wraps `artifacts/synthesis.py` (issue #39). For every theme from
`ClusteringStage`, one Claude call writes a label, a summary and up to five
claims, each citing comments with exact quotes; quotes are checked against the
comments before anything is kept. The themes go to
`conversation.metadata[THEMES_KEY]`, where `build_report` picks them up, and a
record of calls, token use and problems to `conversation.metadata["synthesis"]`.

Needs Anthropic API access: `ant auth login`, or set ANTHROPIC_API_KEY. Without
it the stage is skipped (reported in `Report.run` and `limitations`), so the
rest of the pipeline still runs offline. Comment text is sent to the API;
usernames are not.
"""

from __future__ import annotations

from typing import Any

from ..schema import Conversation
from .base import Stage, StageUnavailableError


class SynthesisStage(Stage):
    """Grounded theme summaries and claims (Task #7).

    Args:
        client: An `anthropic.Anthropic` client (or a stand-in with
            `messages.create`). Created on first use when None.
        model: Claude model ID.
        effort: Reasoning effort, `low` to `max`.
        shortlist_size: Top comments per theme, by `quality_score`, shown to the model.
    """

    name = "synthesis"

    def __init__(self, client: Any | None = None, *, model: str | None = None,
                 effort: str | None = None, shortlist_size: int | None = None) -> None:
        from .._compat import ensure_artifacts_importable

        ensure_artifacts_importable()
        import synthesis

        self._client = client
        self.model = model or synthesis.DEFAULT_MODEL
        self.effort = effort or synthesis.DEFAULT_EFFORT
        self.shortlist_size = shortlist_size or synthesis.SHORTLIST

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic

                self._client = anthropic.Anthropic()
            except Exception as exc:  # noqa: BLE001 - any setup failure means "can't run here"
                raise StageUnavailableError(
                    f"Synthesis needs Anthropic API access (ant auth login, or set ANTHROPIC_API_KEY): {exc}"
                ) from exc
        return self._client

    def run(self, conversation: Conversation) -> Conversation:
        import synthesis
        from ..report import THEMES_KEY

        if not synthesis.themes_from_clusters(conversation):
            conversation.metadata["synthesis"] = {"status": "skipped", "reason": "no themes to summarize"}
            return conversation
        try:
            import anthropic

            auth_error = anthropic.AuthenticationError
        except ImportError:  # pragma: no cover - anthropic is a dependency
            auth_error = ()
        try:
            themes, info = synthesis.synthesize(conversation, self.client, model=self.model,
                                                effort=self.effort, shortlist_size=self.shortlist_size)
        except auth_error as exc:
            raise StageUnavailableError(f"Anthropic API access was refused: {exc}") from exc
        conversation.metadata[THEMES_KEY] = themes
        conversation.metadata["synthesis"] = {"status": "ok", **info}
        return conversation

    def describe(self) -> dict:
        return {"model": self.model, "effort": self.effort, "shortlist_size": self.shortlist_size}
