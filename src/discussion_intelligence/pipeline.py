"""The pipeline runner and the `analyze(thread)` entry point.

`Pipeline` runs an ordered list of stages over one conversation. `analyze` is
the toolkit's front door: hand it a thread, get a `Report` back.

Stage selection is a caller's choice, which is what makes Task #3 ("choose
which components go into the packaged pipeline") a configuration decision
rather than a code change.
"""

from __future__ import annotations

import logging
from typing import Iterable, Sequence

from .report import Report
from .schema import Conversation
from .stages.base import Stage, StageError, StageNotImplementedError

logger = logging.getLogger(__name__)


class Pipeline:
    """An ordered sequence of stages applied to one conversation.

    Args:
        stages: Stages to run, in order.
        skip_missing: When True, a stage that is only a placeholder
            (`StageNotImplementedError`) is recorded as skipped instead of
            raising. This is what lets the pipeline run end-to-end today, while
            retrieval (Task #6) and synthesis (Task #7) do not yet exist.
    """

    def __init__(self, stages: Sequence[Stage], *, skip_missing: bool = True) -> None:
        self.stages = list(stages)
        self.skip_missing = skip_missing
        names = [stage.name for stage in self.stages]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"Stage names must be unique; repeated: {sorted(duplicates)}")

    def run(self, conversation: Conversation) -> Report:
        """Run every stage over `conversation` and return a `Report`."""
        report = Report(conversation=conversation)

        for stage in self.stages:
            try:
                conversation = stage.run(conversation)
            except StageNotImplementedError as exc:
                if not self.skip_missing:
                    raise
                logger.info("Skipping stage %r: %s", stage.name, exc)
                report.stages_skipped[stage.name] = str(exc)
                continue
            except Exception as exc:  # noqa: BLE001 - re-raised with context below
                raise StageError(
                    f"Stage {stage.name!r} failed on conversation {conversation.id!r}: {exc}"
                ) from exc
            report.stages_run.append(stage.name)

        report.conversation = conversation
        return report

    def run_many(self, conversations: Iterable[Conversation]) -> list[Report]:
        """Run the pipeline over several conversations.

        Stages are constructed once, so any loaded model is reused across
        conversations rather than reloaded per thread.
        """
        return [self.run(conversation) for conversation in conversations]

    def __len__(self) -> int:
        return len(self.stages)

    def __repr__(self) -> str:
        return f"<Pipeline stages={[stage.name for stage in self.stages]}>"


def default_stages() -> list[Stage]:
    """The stages the packaged pipeline runs by default.

    Deliberately conservative: only the components that need no trained
    checkpoint or API key are included, so `analyze(thread)` works on a fresh
    checkout. Stages needing a checkpoint (discourse) or a fitted model
    (quality) are opt-in — construct them and pass them to `analyze`.

    Freezing the real default set is Task #3, a team decision.
    """
    from .stages.clustering import ClusteringStage
    from .stages.embedding import EmbeddingStage
    from .stages.retrieval import RetrievalStage
    from .stages.synthesis import SynthesisStage

    return [
        EmbeddingStage(),
        ClusteringStage(),
        RetrievalStage(),
        SynthesisStage(),
    ]


def analyze(
    thread: Conversation,
    *,
    stages: Sequence[Stage] | None = None,
    skip_missing: bool = True,
) -> Report:
    """Analyze one threaded discussion and return a structured report.

    This is the toolkit's entry point:

        from discussion_intelligence import analyze
        report = analyze(thread)

    Args:
        thread: The conversation to analyze, already in canonical schema form.
            Use a `Connector` to produce one from a raw source.
        stages: Stages to run. Defaults to `default_stages()`.
        skip_missing: Record not-yet-built stages as skipped rather than
            raising. Pass False to assert the full pipeline exists.

    Returns:
        A `Report`. `report.conversation` is the enriched thread; every stage's
        output is on it. `report.stages_run` and `report.stages_skipped` say
        what actually happened.
    """
    if not isinstance(thread, Conversation):
        raise TypeError(
            f"analyze() expects a Conversation, got {type(thread).__name__}. "
            "Use a Connector to convert a raw thread into canonical schema form."
        )

    pipeline = Pipeline(
        default_stages() if stages is None else stages,
        skip_missing=skip_missing,
    )
    return pipeline.run(thread)
