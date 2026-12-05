"""Tests for the Hacker News connector, the Markdown report and the CLI (no network)."""

from __future__ import annotations

import json

import pytest

from discussion_intelligence import to_markdown
from discussion_intelligence.__main__ import main
from discussion_intelligence.report import Citation, Claim, ConversationHealth, Theme, build_report

from connector import MalformedConversationError  # artifacts/, via pytest config
from hackernews import HackerNewsConfig, HackerNewsConnector, from_item, html_to_text, parse_id

STORY = {
    "id": 100, "type": "story", "author": "founder", "title": "Show HN: A bike-lane planner",
    "url": "https://example.com", "points": 42, "created_at_i": 1700000000, "text": None,
    "children": [
        {"id": 101, "type": "comment", "author": "alice", "created_at_i": 1700000100,
         "text": "Looks great.<p>Does it handle <i>one-way</i> streets? See <a href=\"https://x.org/a?b=1&amp;c=2\" "
                 "rel=\"nofollow\">https://x.org/a?b=1&amp;c=...</a> &#x27;yes&#x27;",
         "children": [
             {"id": 103, "type": "comment", "author": "founder", "created_at_i": 1700000200,
              "text": "Yes, one-way streets work.", "children": []},
         ]},
        {"id": 102, "type": "comment", "author": None, "text": None, "created_at_i": 1700000150,
         "children": [
             {"id": 104, "type": "comment", "author": "bob", "text": "Replying to a deleted comment.",
              "created_at_i": 1700000300, "children": []},
         ]},
    ],
}


def test_parse_id_accepts_urls_prefixed_and_bare_ids():
    assert parse_id("https://news.ycombinator.com/item?id=8863") == 8863
    assert parse_id("hackernews:8863") == parse_id("8863") == parse_id(8863) == 8863
    with pytest.raises(ValueError):
        parse_id("https://example.com")


def test_html_to_text():
    text = html_to_text(STORY["children"][0]["text"])
    assert text == "Looks great.\n\nDoes it handle one-way streets? See https://x.org/a?b=1&c=2 'yes'"


def test_story_becomes_a_conversation_tree():
    thread = from_item(STORY)
    assert thread.id == "hackernews:100" and thread.title.startswith("Show HN")
    assert thread.metadata["link"] == "https://example.com"
    assert [u.id for u in thread.utterances] == ["hackernews:100", "hackernews:101", "hackernews:103",
                                                 "hackernews:102", "hackernews:104"]  # depth-first
    by_id = {u.id: u for u in thread.utterances}
    assert by_id["hackernews:103"].depth == 2 and by_id["hackernews:103"].parent_id == "hackernews:101"
    assert by_id["hackernews:100"].text_clean == "Show HN: A bike-lane planner"  # link post: title as text
    deleted = by_id["hackernews:102"]
    assert deleted.is_deleted and deleted.text == "[deleted]"
    assert by_id["hackernews:104"].parent_id == deleted.id  # reply keeps its parent
    assert by_id["hackernews:101"].metadata["url"] == "https://news.ycombinator.com/item?id=101"
    assert thread.root().speaker_id == by_id["hackernews:103"].speaker_id == "hackernews:founder"


def test_comment_item_is_not_a_story():
    with pytest.raises(MalformedConversationError):
        from_item({"id": 5, "type": "comment"})


def test_fetch_uses_the_cache_and_follows_comments_to_their_story(tmp_path):
    (tmp_path / "100.json").write_text(json.dumps(STORY))
    (tmp_path / "103.json").write_text(json.dumps({"id": 103, "type": "comment", "story_id": 100}))
    connector = HackerNewsConnector(HackerNewsConfig(cache_dir=tmp_path, story_ids=[100]))
    assert connector.fetch_conversation("hackernews:103").id == "hackernews:100"
    assert [t.id for t in connector.list_conversations()] == ["hackernews:100"]


def report_with_theme():
    thread = from_item(STORY)
    citation = Citation(utterance_id="hackernews:103", quote="one-way streets work",
                        url="https://news.ycombinator.com/item?id=103", speaker_role="original_poster")
    thread.metadata["report_themes"] = [Theme(
        id="theme-01", label="Street support", summary="People ask which streets it handles.",
        summary_citations=[citation], comment_ids=["hackernews:101", "hackernews:103"], n_speakers=2,
        share_of_comments=1.0, discourse_acts={"question": 1, "answer": 1},
        claims=[Claim(text="The planner supports one-way streets.", citations=[citation], n_speakers=1)])]
    thread.metadata["clustering"] = {"n_clustered": 2}
    return build_report(thread)


def test_markdown_has_themes_claims_and_linked_quotes_but_no_usernames():
    report = report_with_theme()
    report.health = ConversationHealth(band="low", risk=0.2, model="test", note="Coarse signal.")
    md = to_markdown(report)
    assert md.startswith("# Show HN: A bike-lane planner")
    assert "**Low risk**" in md and "### 1. Street support" in md
    assert "1. The planner supports one-way streets. _(1 person)_" in md
    assert '"one-way streets work" ([comment](https://news.ycombinator.com/item?id=103), original poster)' in md
    assert "Comment types: question 1, answer 1" in md
    for handle in ("founder", "alice", "bob"):
        assert handle not in md


def test_cli_writes_markdown_and_json(tmp_path, capsys):
    thread_file = tmp_path / "thread.json"
    thread_file.write_text(from_item(STORY).model_dump_json())
    out = tmp_path / "out"
    assert main([str(thread_file), "--out", str(out), "--no-llm"]) == 0
    md = (out / "report.md").read_text()
    assert "--no-llm" in md and json.loads((out / "report.json").read_text())["conversation"]["n_comments"] == 5
