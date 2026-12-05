"""The object `analyze()` returns: the report schema from issue #37.

The schema lives in `artifacts/report_schema.py` and is re-exported here, like
`schema.py` re-exports the conversation types. `build_report` assembles a
`Report` from what the stages wrote on the conversation:

  * health from `conversation.metadata["derailment_risk"]` (`HealthStage`);
  * the number of clustered comments from `conversation.metadata["clustering"]`;
  * themes from `conversation.metadata[THEMES_KEY]`: a list of `Theme` objects
    (or dicts) that synthesis (#39) writes. Until synthesis exists the report
    has no themes, and `limitations` says so; the clusters themselves are on
    `utterance.metadata["cluster"]`.

`check_grounding(report, conversation)` verifies every citation against the
thread.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from ._compat import ensure_artifacts_importable
from .schema import Conversation

ensure_artifacts_importable()

from report_schema import (  # noqa: E402  (import must follow the sys.path setup)
    REPORT_SCHEMA_VERSION,
    Citation,
    Claim,
    ConversationHealth,
    ConversationRef,
    Report,
    RunInfo,
    Theme,
    assert_grounded,
    check_grounding,
)

#: Where synthesis puts the report's themes on the conversation.
THEMES_KEY = "report_themes"


def build_report(
    conversation: Conversation,
    *,
    stages_run: list[str] | None = None,
    stages_skipped: Mapping[str, str] | None = None,
    components: Mapping[str, Any] | None = None,
) -> Report:
    """Assemble a `Report` from an enriched conversation."""
    stages_skipped = dict(stages_skipped or {})
    clustering = conversation.metadata.get("clustering", {})
    risk = conversation.metadata.get("derailment_risk")
    themes = [t if isinstance(t, Theme) else Theme.model_validate(t)
              for t in conversation.metadata.get(THEMES_KEY, [])]

    limitations = [f"The {name} stage did not run: {reason}" for name, reason in stages_skipped.items()]
    skipped = conversation.metadata.get("synthesis", {}).get("skipped_themes", [])
    if skipped:
        limitations.append(f"{len(skipped)} theme(s) left out: no summary or claim could be grounded "
                           "in the comments.")
    if not themes:
        limitations.append("No themes yet: synthesis writes them. Comment clusters are on "
                           "utterance.metadata['cluster'].")

    return Report(
        title=conversation.title or f"Discussion {conversation.id}",
        generated_at=datetime.now(timezone.utc),
        components=dict(components or {}),
        conversation=ConversationRef(
            id=conversation.id,
            source=conversation.source,
            title=conversation.title,
            url=conversation.url,
            n_comments=len(conversation.utterances),
            n_speakers=len({u.speaker_id for u in conversation.utterances}),
        ),
        n_clustered_comments=clustering.get("n_clustered", 0),
        themes=themes,
        health=ConversationHealth(band=risk["band"], risk=risk["risk"], model=risk["model"]) if risk else None,
        limitations=limitations,
        run=RunInfo(stages_run=list(stages_run or []), stages_skipped=stages_skipped),
    )


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "THEMES_KEY",
    "Citation",
    "Claim",
    "ConversationHealth",
    "ConversationRef",
    "Report",
    "RunInfo",
    "Theme",
    "assert_grounded",
    "build_report",
    "check_grounding",
]
