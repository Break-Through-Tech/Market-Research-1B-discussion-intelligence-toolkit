"""The stage contract — the one rule every pipeline component follows.

THE CONTRACT
------------
A stage takes a `Conversation`, enriches it, and returns it.

    Conversation -> [stage] -> Conversation

That is the whole interface. It is not invented here: `artifacts/schema.py`
already says so. `Utterance` is documented as "Mutable by design. Pipeline
stages write enrichment fields (`discourse_act`, `quality_score`, `embedding`)
in place", and those three fields sit in the schema under the comment
"Enrichment slots (populated by pipeline stages)". This module turns that
written intent into something components can actually implement.

WHERE TO PUT RESULTS
--------------------
* A schema enrichment slot, when one fits: `discourse_act`, `quality_score`,
  `embedding`. Prefer these. `validate_assignment=True` on `Utterance` means a
  bad write fails immediately — a `quality_score` of 5.0 raises rather than
  quietly corrupting a report.
* `utterance.metadata` or `conversation.metadata` for anything with no slot,
  namespaced by stage (e.g. `metadata["cluster"]`). Do not add schema fields
  for a single stage's convenience; the schema is shared with the connector
  layer and with every other source a future contributor adds.

WRITING A STAGE
---------------
Subclass `Stage`, set `name`, implement `run`:

    class MyStage(Stage):
        name = "my_stage"

        def run(self, conversation: Conversation) -> Conversation:
            for utterance in conversation.utterances:
                utterance.metadata["my_stage"] = ...
            return conversation

Load expensive models in `__init__` (or lazily on first `run`), never per
utterance. Constructing a stage should stay cheap enough to build a pipeline
without paying for models that may never run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Iterator

from ..schema import Conversation


class StageError(RuntimeError):
    """A stage failed while processing a conversation."""


class StageNotImplementedError(NotImplementedError):
    """A stage exists as a slot in the pipeline but has not been built yet.

    Raised by the placeholder stages for Tasks #6 and #7 so that an incomplete
    pipeline fails with a message naming the owner and the task, rather than
    with an obscure attribute error.
    """


class StageUnavailableError(StageNotImplementedError):
    """A built stage can't run here, e.g. no API access. Skipped like a placeholder."""


def anthropic_client(purpose: str) -> Any:
    """A default `anthropic.Anthropic()` client, or StageUnavailableError if there is no API access."""
    try:
        import anthropic

        return anthropic.Anthropic()
    except Exception as exc:  # noqa: BLE001 - any setup failure means "can't run here"
        raise StageUnavailableError(
            f"{purpose} needs Anthropic API access (ant auth login, or set ANTHROPIC_API_KEY): {exc}"
        ) from exc


@contextmanager
def api_access_errors() -> Iterator[None]:
    """Turn refused API access (bad key, no permission, no credit) into StageUnavailableError.

    The stage is then skipped and reported, as when there is no key at all,
    instead of failing the whole analysis.
    """
    try:
        import anthropic
    except ImportError:  # pragma: no cover - anthropic is a dependency
        yield
        return
    try:
        yield
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        raise StageUnavailableError(f"Anthropic API access was refused: {exc}") from exc
    except anthropic.BadRequestError as exc:
        if "credit balance" not in str(exc).lower():
            raise
        raise StageUnavailableError(f"The Anthropic API account is out of credit: {exc}") from exc


class Stage(ABC):
    """One step in the analysis pipeline."""

    #: Short identifier, used in logs, `Report.stages_run`, and pipeline config.
    name: str = "stage"

    @abstractmethod
    def run(self, conversation: Conversation) -> Conversation:
        """Enrich `conversation` in place and return it.

        Implementations should return the same object they were handed. The
        return exists so stages read as a chain and so a future stage may
        return a replacement if it ever needs to.
        """

    def describe(self) -> dict:
        """What this stage used (model name, version, file hash), for `Report.components`."""
        return {}

    def __call__(self, conversation: Conversation) -> Conversation:
        return self.run(conversation)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"
