"""Tests for the HTML report page."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from discussion_intelligence import Conversation, Speaker, Utterance, to_html
from discussion_intelligence.report import Citation, Claim, ConversationHealth, ConversationRef, Report, Theme


def thread(n: int = 12) -> Conversation:
    rng = np.random.default_rng(0)
    utterances = [
        Utterance(id=f"t:{i}", source_id=str(i), conversation_id="t", parent_id=None if i == 0 else "t:0",
                  speaker_id=f"s{i % 4}", text=f"Comment number {i} says something <b>bold</b>.",
                  created_at=None, depth=0 if i == 0 else 1, embedding=list(rng.normal(size=8)))
        for i in range(n)
    ]
    return Conversation(id="t", source_id="t", source="test", title="A thread", created_at=None,
                        utterances=utterances,
                        speakers={f"s{k}": Speaker(id=f"s{k}", handle=f"s{k}", source="test") for k in range(4)})


def report(n_themes: int, label: str = "Theme") -> Report:
    themes = []
    for k in range(n_themes):
        cid = f"t:{k + 1}"
        cite = Citation(utterance_id=cid, quote=f"Comment number {k + 1}")
        themes.append(Theme(id=f"theme-{k}", label=f"{label} {k}", summary="Summary.", summary_citations=[cite],
                            comment_ids=[cid], n_speakers=1, share_of_comments=1 / n_themes,
                            claims=[Claim(text="A claim.", citations=[cite], n_speakers=1)]))
    return Report(title="A thread", generated_at=datetime.now(timezone.utc),
                  conversation=ConversationRef(id="t", source="test", n_comments=12, n_speakers=4),
                  n_clustered_comments=n_themes, themes=themes)


def test_page_is_self_contained_and_escapes_text():
    page = to_html(report(2, label="<script>alert(1)</script>"), thread())
    assert page.startswith("<!DOCTYPE html>")
    external = [u for u in page.split('"') if u.startswith(("http://", "https://"))]
    assert all(u.startswith("https://fonts.googleapis.com/") for u in external)  # only the fonts load
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    assert "<b>bold</b>" not in page  # comment text on hover is escaped too
    assert "What people talked about" in page and "How the conversation branched" in page
    assert "all quotes verified" in page


def test_many_themes_get_one_map_panel_each():
    page = to_html(report(5), thread())
    assert page.count('class="facets"') == 1 and page.count('class="t"') == 5
    assert page.count('class="lbl"') == 5  # the combined map labels every theme
    assert "Other themes" in page  # thread shape folds themes 4+


def test_without_the_thread_only_report_content_is_shown():
    page = to_html(report(2))
    assert "What people talked about" not in page and "How the conversation branched" not in page
    assert "How big each theme is" in page
    assert "A claim." in page


def test_quality_and_health_figures_explain_where_results_came_from():
    t = thread()
    for k, u in enumerate(t.utterances):
        u.quality_score = k / len(t.utterances)
    t.metadata["derailment_risk"] = {"risk": 0.7, "band": "high", "band_edges": [0.4, 0.6], "drivers": [
        {"input": "n_speakers", "label": "Number of people", "effect": 1.5, "z": 40.0},
        {"input": "reply_mean_civil", "label": "Average reply civility", "effect": -0.5, "z": 0.3}],
        "other_effect": 0.1}
    r = report(2).model_copy(update={"health": ConversationHealth(band="high", risk=0.7, model="fake")})
    page = to_html(r, t)
    assert "Which comments the claims came from" in page and "Claude read 1 of 1" in page
    assert "Why the health band is high" in page and "Number of people" in page
    assert "40 SD above the training average" in page and "within the training range" in page
    assert "Why the health band" not in to_html(report(2), thread())  # no drivers, no figure
