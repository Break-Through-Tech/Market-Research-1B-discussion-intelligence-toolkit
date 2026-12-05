"""
Report schema: what `analyze(thread)` returns (issue #37).

A report covers one thread. It groups the thread's comments into themes;
each theme has a short summary and its strongest claims, and every summary
and claim cites the comments it rests on. A conversation-health section
gives the thread's derailment-risk band. Components are the ones frozen in
`reports/pipeline-components.md` (#36).

Grounding is checkable, which is the point of the design:

  * A `Citation` names a comment by ID and quotes it exactly. The schema's own
    validators check that the report is internally consistent (counts add
    up, a comment sits in one theme); `check_grounding` checks the report
    against the source conversation (every cited comment exists, is not
    deleted, and contains its quote). Synthesis (#39) can therefore be
    tested automatically: a made-up citation fails.
  * The citations of a claim are the answer key for retrieval (#38):
    Recall@k is the share of a claim's cited comments that retrieval returns
    in its top k.

Privacy: the report never contains usernames. Citations carry the comment
ID, a short quote (at most 300 characters) and optionally the author's role;
the linked comment shows the name to anyone who needs it. Speaker counts
(`n_speakers` on themes and claims) show whether a view comes from many
people or a few prolific ones.

`Report.model_json_schema()` gives a JSON Schema that synthesis can use for
structured LLM output.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schema import Conversation, Utterance

REPORT_SCHEMA_VERSION = "0.3"
MAX_QUOTE_CHARS = 300
MAX_CLAIMS_PER_THEME = 5
Band = Literal["low", "medium", "high"]
# Author roles the sources can provide. GitHub's author_association maps
# OWNER/MEMBER/COLLABORATOR to maintainer and CONTRIBUTOR to contributor.
SpeakerRole = Literal["original_poster", "maintainer", "contributor", "participant"]
HEALTH_NOTE = (
    "Derailment risk comes from a model trained on r/changemyview only "
    "(test ROC AUC 0.67). Treat the band as a coarse signal, not a verdict."
)


class Citation(BaseModel):
    """One comment that supports a statement, with an exact quote from it."""

    model_config = ConfigDict(frozen=True)

    utterance_id: str = Field(description="Canonical ID of the cited comment")
    quote: str = Field(
        min_length=1,
        max_length=MAX_QUOTE_CHARS,
        description="Exact excerpt of the comment's text (whitespace may differ)",
    )
    url: str | None = Field(default=None, description="Link to the comment, when the source has one")
    speaker_role: SpeakerRole | None = Field(
        default=None, description="The author's role in the thread, never their name"
    )


class Claim(BaseModel):
    """One statement made in the discussion, written by synthesis, with its evidence."""

    text: str = Field(min_length=1, description="One sentence stating the claim")
    citations: list[Citation] = Field(min_length=1, description="Comments that make or support it")
    n_speakers: int | None = Field(
        default=None, ge=1, description="Distinct authors among the cited comments"
    )

    @model_validator(mode="after")
    def _speakers_fit(self) -> "Claim":
        if self.n_speakers is not None and self.n_speakers > len(self.citations):
            raise ValueError("n_speakers exceeds the number of cited comments")
        return self


class Theme(BaseModel):
    """A group of related comments in the thread."""

    id: str = Field(description="Stable within the report, e.g. 'theme-03'")
    label: str = Field(min_length=1, max_length=80, description="Short name, e.g. 'Pricing complaints'")
    summary: str = Field(min_length=1, description="Two or three sentences on what the theme covers")
    summary_citations: list[Citation] = Field(min_length=1)
    comment_ids: list[str] = Field(min_length=1, description="Every comment assigned to the theme")
    n_speakers: int = Field(ge=1, description="Distinct authors of the theme's comments")
    share_of_comments: float = Field(ge=0.0, le=1.0, description="Theme comments / clustered comments")
    discourse_acts: dict[str, int] = Field(
        default_factory=dict, description="Count of the theme's comments per discourse act"
    )
    claims: list[Claim] = Field(
        min_length=1,
        max_length=MAX_CLAIMS_PER_THEME,
        description="Strongest claims, strongest first",
    )

    @property
    def n_comments(self) -> int:
        return len(self.comment_ids)

    @model_validator(mode="after")
    def _speakers_fit(self) -> "Theme":
        if self.n_speakers > len(self.comment_ids):
            raise ValueError(f"{self.id}: n_speakers exceeds its comment count")
        return self

    def citations(self) -> Iterator[Citation]:
        yield from self.summary_citations
        for claim in self.claims:
            yield from claim.citations


class ConversationHealth(BaseModel):
    """The thread's derailment-risk band (the MVP conversation-health signal)."""

    band: Band
    risk: float = Field(ge=0.0, le=1.0, description="Model probability; show the band, not this")
    model: str = Field(description="Component name and version, e.g. 'derailment-risk-mvp'")
    note: str = HEALTH_NOTE


class ConversationRef(BaseModel):
    """The thread the report covers."""

    id: str
    source: str
    title: str | None = None
    url: str | None = None
    n_comments: int = Field(ge=0)
    n_speakers: int = Field(ge=0)


class RunInfo(BaseModel):
    """Which pipeline stages produced the report."""

    stages_run: list[str] = Field(default_factory=list)
    stages_skipped: dict[str, str] = Field(
        default_factory=dict, description="Stage name -> why it did not run"
    )


class Report(BaseModel):
    """The output of the pipeline for one thread."""

    schema_version: str = REPORT_SCHEMA_VERSION
    title: str = Field(min_length=1)
    generated_at: datetime
    components: dict[str, Any] = Field(
        default_factory=dict,
        description="Component versions used, from reports/pipeline-components.json",
    )
    conversation: ConversationRef
    n_clustered_comments: int = Field(
        ge=0, description="Comments long enough to be clustered (15+ words)"
    )
    themes: list[Theme] = Field(default_factory=list, description="Largest first")
    health: ConversationHealth | None = None
    limitations: list[str] = Field(default_factory=list)
    run: RunInfo = Field(default_factory=RunInfo)

    def citations(self) -> Iterator[Citation]:
        for theme in self.themes:
            yield from theme.citations()

    @model_validator(mode="after")
    def _consistent(self) -> "Report":
        theme_ids = [t.id for t in self.themes]
        if len(set(theme_ids)) != len(theme_ids):
            raise ValueError("theme IDs must be unique")

        themed = [cid for t in self.themes for cid in t.comment_ids]
        if len(set(themed)) != len(themed):
            raise ValueError("a comment belongs to at most one theme")
        if self.n_clustered_comments > self.conversation.n_comments:
            raise ValueError("n_clustered_comments exceeds the thread's comment count")
        if len(themed) > self.n_clustered_comments:
            raise ValueError("themes hold more comments than n_clustered_comments")
        for theme in self.themes:
            if abs(theme.share_of_comments - theme.n_comments / self.n_clustered_comments) > 0.005:
                raise ValueError(f"{theme.id}: share_of_comments does not match its comment count")
            if theme.n_speakers > self.conversation.n_speakers:
                raise ValueError(f"{theme.id}: n_speakers exceeds the thread's speakers")
        return self


# ---------------------------------------------------------------------------
# Grounding against the source conversation
# ---------------------------------------------------------------------------

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def comment_url(conversation: Conversation, utterance: Utterance) -> str | None:
    """A link to the comment: the connector's `metadata["url"]`, else built from the source.

    Reddit: the thread's permalink plus the comment ID (`.../comments/<post>/<slug>/<comment>/`).
    """
    if utterance.metadata.get("url"):
        return str(utterance.metadata["url"])
    if conversation.source == "reddit" and conversation.url and "/comments/" in conversation.url:
        if utterance.parent_id is None:
            return conversation.url
        comment_id = utterance.source_id.removeprefix("t1_")
        return f"{conversation.url.rstrip('/')}/{comment_id}/"
    return None


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip()


def check_grounding(report: Report, conversation: Conversation) -> list[str]:
    """Problems with the report's evidence; an empty list means it is grounded.

    Checks that the report is about `conversation`; that every cited comment
    is in it, is not deleted, contains its quote (ignoring whitespace and
    curly quotes) and, if marked as by the original poster, is; that every
    themed comment exists; and that speaker counts match the comments'
    authors.
    """
    problems = []
    if report.conversation.id != conversation.id:
        problems.append(f"report is about {report.conversation.id}, not {conversation.id}")
    by_id = {u.id: u for u in conversation.utterances}
    poster = conversation.root().speaker_id if conversation.utterances else None

    for citation in report.citations():
        utterance = by_id.get(citation.utterance_id)
        if utterance is None:
            problems.append(f"{citation.utterance_id}: cited comment not found")
            continue
        if utterance.is_deleted:
            problems.append(f"{citation.utterance_id}: cited comment is deleted")
        texts = [_normalize(t) for t in (utterance.text, utterance.text_clean) if t]
        if not any(_normalize(citation.quote) in text for text in texts):
            problems.append(f"{citation.utterance_id}: quote not found in the comment")
        if citation.speaker_role == "original_poster" and utterance.speaker_id != poster:
            problems.append(f"{citation.utterance_id}: marked original_poster but is not")

    def authors(ids: Iterable[str]) -> int:
        return len({by_id[i].speaker_id for i in ids if i in by_id})

    for theme in report.themes:
        missing = [cid for cid in theme.comment_ids if cid not in by_id]
        if missing:
            problems.append(f"{theme.id}: {len(missing)} themed comments not found, e.g. {missing[0]}")
        elif theme.n_speakers != authors(theme.comment_ids):
            problems.append(f"{theme.id}: n_speakers {theme.n_speakers} but its comments have "
                            f"{authors(theme.comment_ids)} authors")
        for claim in theme.claims:
            cited = [c.utterance_id for c in claim.citations]
            if claim.n_speakers is not None and all(i in by_id for i in cited) \
                    and claim.n_speakers != authors(cited):
                problems.append(f"{theme.id}: claim '{claim.text[:40]}' has n_speakers "
                                f"{claim.n_speakers} but {authors(cited)} cited authors")
    return problems


def assert_grounded(report: Report, conversation: Conversation) -> Report:
    """Raise ValueError listing every grounding problem; return the report if there are none."""
    problems = check_grounding(report, conversation)
    if problems:
        raise ValueError("report is not grounded:\n" + "\n".join(problems))
    return report


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "Citation",
    "Claim",
    "ConversationHealth",
    "ConversationRef",
    "Report",
    "RunInfo",
    "SpeakerRole",
    "Theme",
    "assert_grounded",
    "check_grounding",
    "comment_url",
]
