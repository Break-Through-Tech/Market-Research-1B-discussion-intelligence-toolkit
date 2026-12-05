"""The pipeline runner and the `analyze(thread)` entry point.

`Pipeline` runs an ordered list of stages over one conversation. `analyze` is
the toolkit's front door: hand it a thread, get a `Report` back.

Stage selection is a caller's choice. `default_stages()` runs the components
frozen in issue #36 (reports/pipeline-components.md) whose model files are
present.
"""

from __future__ import annotations

import logging
from typing import Iterable, Sequence

from .report import Report, build_report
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
        """Run every stage over `conversation` (enriching it in place) and return a `Report`."""
        stages_run: list[str] = []
        stages_skipped: dict[str, str] = {}
        components: dict[str, dict] = {}

        for stage in self.stages:
            try:
                conversation = stage.run(conversation)
            except StageNotImplementedError as exc:
                if not self.skip_missing:
                    raise
                logger.info("Skipping stage %r: %s", stage.name, exc)
                stages_skipped[stage.name] = str(exc)
                continue
            except Exception as exc:  # noqa: BLE001 - re-raised with context below
                raise StageError(
                    f"Stage {stage.name!r} failed on conversation {conversation.id!r}: {exc}"
                ) from exc
            stages_run.append(stage.name)
            components[stage.name] = stage.describe()

        return build_report(conversation, stages_run=stages_run,
                            stages_skipped=stages_skipped, components=components)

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
    """The stages the packaged pipeline runs by default, in order.

    The components frozen in issue #36. Stages whose model file is not at its
    default path (see `models.DEFAULT_PATHS`) are left out, so `analyze(thread)`
    still works on a fresh checkout; `missing_models()` lists what was left
    out. Files that are present are hash-checked when first loaded.
    """
    from .models import available
    from .stages.clustering import ClusteringStage
    from .stages.discourse import DiscourseStage
    from .stages.embedding import EmbeddingStage
    from .stages.health import HealthStage
    from .stages.quality import QualityStage
    from .stages.retrieval import RetrievalStage
    from .stages.synthesis import SynthesisStage

    stages: list[Stage] = [EmbeddingStage()]
    if available("discourse"):
        stages.append(DiscourseStage())
    if available("comment_quality"):
        stages.append(QualityStage())
    if available("conversation_health"):
        stages.append(HealthStage())
    # Retrieval runs after synthesis: it finds more comments behind each claim.
    stages += [ClusteringStage(), SynthesisStage(), RetrievalStage()]
    return stages


def missing_models() -> dict[str, str]:
    """Stage name -> expected model path, for stages left out of `default_stages()`."""
    from .models import DEFAULT_PATHS, available

    stage_of = {"discourse": "discourse", "comment_quality": "quality", "conversation_health": "health"}
    return {stage_of[name]: str(DEFAULT_PATHS[name]) for name in stage_of if not available(name)}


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
        A `Report` (see `discussion_intelligence.report`). The thread itself is
        enriched in place, so every stage's output is on `thread`.
        `report.run` says which stages ran and which were skipped.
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
