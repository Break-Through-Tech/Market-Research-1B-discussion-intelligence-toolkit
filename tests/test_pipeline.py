"""Tests for the package skeleton: the stage contract, the runner, and analyze().

These deliberately use fake stages rather than real models. The point is to
prove the *contract* holds — a stage takes a Conversation and returns one, the
runner chains them, and missing stages degrade gracefully. Model behaviour is
covered by each component's own tests.
"""

from __future__ import annotations

import pytest

from discussion_intelligence import (
    Conversation,
    Pipeline,
    Report,
    Speaker,
    Stage,
    StageError,
    StageNotImplementedError,
    Utterance,
    analyze,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_conversation(n_replies: int = 3) -> Conversation:
    """A small valid thread: one root plus `n_replies` direct replies."""
    speaker = Speaker(id="reddit:u/test", handle="test", source="reddit")
    root = Utterance(
        id="reddit:t3_root",
        source_id="t3_root",
        conversation_id="reddit:conv",
        parent_id=None,
        speaker_id=speaker.id,
        text="Root post",
        created_at=None,
        depth=0,
    )
    replies = [
        Utterance(
            id=f"reddit:t1_{i}",
            source_id=f"t1_{i}",
            conversation_id="reddit:conv",
            parent_id=root.id,
            speaker_id=speaker.id,
            text=f"Reply {i}",
            created_at=None,
            depth=1,
        )
        for i in range(n_replies)
    ]
    return Conversation(
        id="reddit:conv",
        source_id="conv",
        source="reddit",
        title="Test thread",
        created_at=None,
        utterances=[root, *replies],
        speakers={speaker.id: speaker},
    )


class MarkerStage(Stage):
    """Writes a marker into each utterance's metadata."""

    def __init__(self, name: str) -> None:
        self.name = name

    def run(self, conversation: Conversation) -> Conversation:
        for utterance in conversation.utterances:
            utterance.metadata[self.name] = True
        return conversation


class PlaceholderStage(Stage):
    """Stands in for a stage that is not built yet."""

    name = "placeholder"

    def run(self, conversation: Conversation) -> Conversation:
        raise StageNotImplementedError("Not built yet (Task #99).")


class ExplodingStage(Stage):
    name = "exploding"

    def run(self, conversation: Conversation) -> Conversation:
        raise ValueError("boom")


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------


def test_stage_returns_a_conversation():
    conversation = make_conversation()
    result = MarkerStage("marked").run(conversation)
    assert isinstance(result, Conversation)
    assert result is conversation, "stages enrich in place and return the same object"


def test_stage_is_callable():
    conversation = make_conversation()
    assert MarkerStage("m").__call__(conversation) is conversation


def test_stage_cannot_be_instantiated_without_run():
    with pytest.raises(TypeError):
        Stage()  # abstract


def test_enrichment_slots_validate_on_assignment():
    """The schema guards bad writes, so a buggy stage fails loudly."""
    conversation = make_conversation()
    utterance = conversation.utterances[0]

    utterance.quality_score = 0.5
    assert utterance.quality_score == 0.5

    with pytest.raises(Exception):
        utterance.quality_score = 5.0  # outside [0, 1]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def test_pipeline_runs_stages_in_order():
    pipeline = Pipeline([MarkerStage("first"), MarkerStage("second")])
    conversation = make_conversation()
    report = pipeline.run(conversation)

    assert report.run.stages_run == ["first", "second"]
    for utterance in conversation.utterances:  # enriched in place
        assert utterance.metadata["first"] is True
        assert utterance.metadata["second"] is True


def test_pipeline_rejects_duplicate_stage_names():
    with pytest.raises(ValueError, match="unique"):
        Pipeline([MarkerStage("same"), MarkerStage("same")])


def test_pipeline_skips_unbuilt_stages_by_default():
    pipeline = Pipeline([MarkerStage("built"), PlaceholderStage()])
    report = pipeline.run(make_conversation())

    assert report.run.stages_run == ["built"]
    assert set(report.run.stages_skipped) == {"placeholder"}
    assert "Task #99" in report.run.stages_skipped["placeholder"]
    assert any("placeholder" in limitation for limitation in report.limitations)


def test_pipeline_can_require_every_stage():
    pipeline = Pipeline([PlaceholderStage()], skip_missing=False)
    with pytest.raises(StageNotImplementedError):
        pipeline.run(make_conversation())


def test_pipeline_wraps_stage_failures_with_context():
    pipeline = Pipeline([ExplodingStage()])
    with pytest.raises(StageError) as excinfo:
        pipeline.run(make_conversation())

    message = str(excinfo.value)
    assert "exploding" in message
    assert "reddit:conv" in message


def test_run_many_reuses_the_same_stages():
    pipeline = Pipeline([MarkerStage("m")])
    reports = pipeline.run_many([make_conversation(), make_conversation()])
    assert len(reports) == 2
    assert all(r.run.stages_run == ["m"] for r in reports)


# ---------------------------------------------------------------------------
# analyze()
# ---------------------------------------------------------------------------


def test_analyze_returns_a_report():
    report = analyze(make_conversation(), stages=[MarkerStage("m")])
    assert isinstance(report, Report)
    assert report.conversation.id == "reddit:conv"
    assert report.conversation.n_comments == 4  # root + 3 replies
    assert report.title == "Test thread"
    assert report.themes == [] and report.health is None


def test_analyze_rejects_non_conversation_input():
    with pytest.raises(TypeError, match="Connector"):
        analyze({"not": "a conversation"})


def test_analyze_with_only_unbuilt_stages_still_returns():
    """The pipeline is incomplete today; analyze() must not blow up because of it."""
    report = analyze(make_conversation(), stages=[PlaceholderStage()])
    assert report.run.stages_run == []
    assert len(report.run.stages_skipped) == 1


# ---------------------------------------------------------------------------
# CLI entry point (the README documents `python -m discussion_intelligence`)
# ---------------------------------------------------------------------------


def test_module_entry_point_runs(capsys):
    from discussion_intelligence.__main__ import main

    assert main([]) == 0
    out = capsys.readouterr().out
    assert "discussion-intelligence" in out
    assert "retrieval" in out and "synthesis" in out


def test_module_entry_point_help(capsys):
    from discussion_intelligence.__main__ import main

    assert main(["--help"]) == 0
    assert "analyze" in capsys.readouterr().out
