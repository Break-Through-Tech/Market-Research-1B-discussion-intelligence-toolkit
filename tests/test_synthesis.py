"""Tests for grounded synthesis, with a fake Claude client (no API calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from discussion_intelligence import Conversation, Pipeline, Speaker, Utterance, check_grounding
from discussion_intelligence.report import THEMES_KEY, build_report
from discussion_intelligence.stages import SynthesisStage, StageUnavailableError

import synthesis  # artifacts/, on the path via pytest config

COMMENTS = [
    ("user_op", "Should our city build protected bike lanes downtown?", None, None),
    ("user_bo", "Protected lanes cut cyclist injuries on our street by half within a year.", 0, 0.9),
    ("user_cy", "The lanes removed forty parking spaces that the corner shops depend on.", 0, 0.8),
    ("user_op", "Parking matters, but safer streets bring more customers on foot.", 0, 0.7),
    ("user_dee", "lol same thing happened here, total chaos for weeks", 0, 0.1),
]


def make_thread():
    utterances = [
        Utterance(id=f"t:{i}", source_id=str(i), conversation_id="t", parent_id=None if i == 0 else "t:0",
                  speaker_id=speaker, text=text, created_at=None, depth=min(i, 1),
                  quality_score=score, metadata={} if cluster is None else {"cluster": cluster})
        for i, (speaker, text, cluster, score) in enumerate(COMMENTS)
    ]
    conversation = Conversation(id="t", source_id="t", source="test", title="Bike lanes", created_at=None,
                                utterances=utterances,
                                speakers={s: Speaker(id=s, handle=s, source="test") for s, *_ in COMMENTS})
    conversation.metadata["clustering"] = {"n_clustered": 4}
    return conversation


def message(answer=None, stop_reason="end_turn"):
    text = json.dumps(answer) if answer is not None else ""
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=200))


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self

    def create(self, **params):
        self.requests.append(params)
        return self.replies.pop(0)


GOOD = {
    "label": "Bike lanes versus parking",
    "summary": "Commenters weigh safety gains against lost parking for shops.",
    "summary_citations": [{"comment_id": "C1", "quote": "cut cyclist injuries on our street by half"}],
    "claims": [
        {"text": "Protected lanes made the street safer.",
         "citations": [{"comment_id": "C1", "quote": "Protected lanes cut cyclist injuries"}]},
        {"text": "Losing parking hurts local shops.",
         "citations": [{"comment_id": "C2", "quote": "removed forty parking spaces"},
                       {"comment_id": "C3", "quote": "Parking matters"}]},
    ],
}


def test_good_answer_becomes_a_grounded_theme():
    thread = make_thread()
    client = FakeClient(message(GOOD))
    Pipeline([SynthesisStage(client, shortlist_size=3)]).run(thread)

    theme = thread.metadata[THEMES_KEY][0]
    assert theme.label == "Bike lanes versus parking"
    assert theme.comment_ids == ["t:1", "t:2", "t:3", "t:4"]  # every member, not just the shortlist
    assert theme.n_speakers == 4 and theme.share_of_comments == 1.0
    second = theme.claims[1]
    assert [c.utterance_id for c in second.citations] == ["t:2", "t:3"]
    assert second.n_speakers == 2
    assert second.citations[1].speaker_role == "original_poster"
    assert check_grounding(build_report(thread), thread) == []
    assert thread.metadata["synthesis"]["calls"] == 1


def test_shortlist_and_prompt_send_no_usernames():
    thread = make_thread()
    members = synthesis.themes_from_clusters(thread)[0]
    picked = synthesis.shortlist(members, 3)
    assert [u.id for u in picked] == ["t:1", "t:2", "t:3"]  # top 3 by quality, thread order
    prompt = synthesis.user_message(thread, picked)
    assert 'id="C3" author="original poster"' in prompt
    assert "user_" not in prompt  # no usernames
    assert "lol same thing" not in prompt  # low-quality comment left off the shortlist


def test_bad_quote_is_dropped_but_the_theme_survives():
    answer = json.loads(json.dumps(GOOD))
    answer["claims"][1]["citations"][0]["quote"] = "removed four hundred parking spaces"
    thread = make_thread()
    Pipeline([SynthesisStage(FakeClient(message(answer)), shortlist_size=3)]).run(thread)
    theme = thread.metadata[THEMES_KEY][0]
    assert [c.utterance_id for c in theme.claims[1].citations] == ["t:3"]
    assert any("quote not found" in p for p in thread.metadata["synthesis"]["problems"])


def test_ungrounded_theme_is_retried_once_with_the_problems():
    bad = {**GOOD, "claims": [{"text": "Made up.", "citations": [{"comment_id": "C9", "quote": "nothing"}]}]}
    thread = make_thread()
    client = FakeClient(message(bad), message(GOOD))
    Pipeline([SynthesisStage(client, shortlist_size=3)]).run(thread)
    assert len(thread.metadata[THEMES_KEY]) == 1
    assert thread.metadata["synthesis"]["calls"] == 2
    retry = client.requests[1]["messages"]
    assert retry[1]["role"] == "assistant" and "unknown comment" in retry[2]["content"]


def test_refused_theme_is_skipped_and_reported():
    thread = make_thread()
    Pipeline([SynthesisStage(FakeClient(message(stop_reason="refusal")))]).run(thread)
    assert thread.metadata[THEMES_KEY] == []
    report = build_report(thread)
    assert any("left out" in limitation for limitation in report.limitations)


def test_schema_limits_comment_ids_to_those_shown():
    thread = make_thread()
    params = synthesis.request_params(thread, synthesis.themes_from_clusters(thread)[0][:2])
    citation = params["output_config"]["format"]["schema"]["properties"]["summary_citations"]["items"]
    assert citation["properties"]["comment_id"]["enum"] == ["C1", "C2"]


def test_no_clusters_means_no_calls():
    thread = make_thread()
    for utterance in thread.utterances:
        utterance.metadata.pop("cluster", None)
    client = FakeClient()
    SynthesisStage(client).run(thread)
    assert client.requests == [] and thread.metadata["synthesis"]["status"] == "skipped"


def test_without_api_access_the_stage_is_skipped(monkeypatch):
    import anthropic

    def no_access(*args, **kwargs):
        raise anthropic.AnthropicError("no credentials")

    monkeypatch.setattr(anthropic, "Anthropic", no_access)
    report = Pipeline([SynthesisStage()]).run(make_thread())
    assert "synthesis" in report.run.stages_skipped
    assert "API access" in report.run.stages_skipped["synthesis"]
    with pytest.raises(StageUnavailableError):
        SynthesisStage().client


def test_out_of_credit_skips_the_stage_instead_of_failing():
    import anthropic
    import httpx

    class BrokeClient(FakeClient):
        def create(self, **params):
            response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
            raise anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.",
                                            response=response, body=None)

    report = Pipeline([SynthesisStage(BrokeClient())]).run(make_thread())
    assert "out of credit" in report.run.stages_skipped["synthesis"]
