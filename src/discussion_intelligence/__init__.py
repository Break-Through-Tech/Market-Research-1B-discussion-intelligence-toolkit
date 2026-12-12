"""Discussion Intelligence Toolkit.

Turns a threaded discussion into a structured, evidence-linked report.

    from discussion_intelligence import analyze
    report = analyze(thread)

The pipeline is a sequence of stages, each following one contract:

    Conversation -> [stage] -> Conversation

Stages write into the schema's enrichment slots (`discourse_act`,
`quality_score`, `embedding`) or into `metadata`. See
`discussion_intelligence.stages.base` for the contract, and
`discussion_intelligence.pipeline` for the runner.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .pipeline import Pipeline, analyze, default_stages, missing_models
from .stages.retrieval import search
from .render import to_markdown
from .render_html import to_html
from .report import Citation, Claim, ConversationHealth, Report, Theme, check_grounding
from .schema import SCHEMA_VERSION, Conversation, Speaker, Utterance
from .stages import (
    ClusteringStage,
    DiscourseStage,
    EmbeddingStage,
    HealthStage,
    QualityStage,
    RetrievalStage,
    Stage,
    StageError,
    StageNotImplementedError,
    SynthesisStage,
)

__all__ = [
    "__version__",
    # Entry point
    "analyze",
    "Pipeline",
    "default_stages",
    "missing_models",
    "search",
    "to_markdown",
    "to_html",
    # Schema
    "Conversation",
    "Utterance",
    "Speaker",
    "SCHEMA_VERSION",
    # Report
    "Report",
    "Theme",
    "Claim",
    "Citation",
    "ConversationHealth",
    "check_grounding",
    # Stages
    "Stage",
    "StageError",
    "StageNotImplementedError",
    "EmbeddingStage",
    "ClusteringStage",
    "DiscourseStage",
    "HealthStage",
    "QualityStage",
    "RetrievalStage",
    "SynthesisStage",
]
