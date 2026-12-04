import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artifacts"))

from report_schema import (
    Citation,
    Claim,
    ConversationHealth,
    ConversationRef,
    Report,
    Theme,
    ThreadHealth,
    assert_grounded,
    check_grounding,
)
from schema import Conversation, Speaker, Utterance

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)
# (speaker, text); the first comment's author is the thread's original poster.
TEXTS = {
    "a": [("alice", "Should the city add protected bike lanes?"),
          ("bo", "Yes. Protected lanes cut cyclist injuries on our street within a year."),
          ("alice", "The lanes took away parking that   local shops depend on.")],
    "b": [("cy", "Is the new bus schedule working?"),
          ("bo", "Buses now come every 10 minutes, so I stopped driving to work."),
          ("dee", "[deleted]")],
}


def conversation(key):
    cid = f"test:{key}"
    utterances = [
        Utterance(id=f"{cid}:{i}", source_id=str(i), conversation_id=cid,
                  parent_id=None if i == 0 else f"{cid}:0", speaker_id=speaker,
                  text=text, created_at=NOW, depth=min(i, 1), is_deleted=text == "[deleted]")
        for i, (speaker, text) in enumerate(TEXTS[key])
    ]
    speakers = {u.speaker_id: Speaker(id=u.speaker_id, handle=u.speaker_id, source="test") for u in utterances}
    return Conversation(id=cid, source_id=key, source="test", created_at=NOW, utterances=utterances,
                        speakers=speakers)


def cite(key, i, quote, role=None):
    return Citation(utterance_id=f"test:{key}:{i}", conversation_id=f"test:{key}", quote=quote,
                    speaker_role=role)


def report(**changes):
    theme = Theme(
        id="theme-01", label="Street design",
        summary="People weigh safer bike lanes against lost parking.",
        summary_citations=[cite("a", 1, "Protected lanes cut cyclist injuries")],
        comment_ids=["test:a:1", "test:a:2", "test:b:1"], n_speakers=2, n_conversations=2,
        share_of_comments=0.75,
        discourse_acts={"answer": 2, "disagreement": 1},
        claims=[
            Claim(text="Protected lanes reduced injuries.",
                  citations=[cite("a", 1, "Protected lanes cut cyclist injuries on our street")], n_speakers=1),
            Claim(text="Lanes removed parking shops rely on.",
                  citations=[cite("a", 2, "took away parking that local shops depend on", "original_poster")],
                  n_speakers=1),
        ],
    )
    fields = dict(
        title="Transit discussions", generated_at=NOW,
        conversations=[ConversationRef(id="test:a", source="test", n_comments=3),
                       ConversationRef(id="test:b", source="test", n_comments=3)],
        n_clustered_comments=4, themes=[theme],
        health=ConversationHealth(model="derailment-risk-mvp", threads=[
            ThreadHealth(conversation_id="test:a", band="medium", risk=0.5),
            ThreadHealth(conversation_id="test:b", band="low", risk=0.2)]),
    )
    fields.update(changes)
    return Report(**fields)


class SchemaTests(unittest.TestCase):
    def test_valid_report_and_helpers(self):
        r = report()
        self.assertEqual(r.n_comments, 6)
        self.assertEqual(r.themes[0].n_comments, 3)
        self.assertEqual(len(list(r.citations())), 3)
        self.assertEqual(r.health.band_counts, {"low": 1, "medium": 1, "high": 0})

    def test_json_round_trip_and_json_schema(self):
        r = report()
        self.assertEqual(Report.model_validate_json(r.model_dump_json()), r)
        self.assertIn("Citation", json.dumps(Report.model_json_schema()))

    def test_claim_needs_a_citation(self):
        with self.assertRaises(ValidationError):
            Claim(text="Unsupported.", citations=[])

    def test_quote_length_is_capped(self):
        with self.assertRaises(ValidationError):
            cite("a", 1, "x" * 301)

    def test_citation_must_name_a_listed_thread(self):
        theme = report().themes[0]
        theme.claims[0].citations[0] = Citation(utterance_id="test:c:1", conversation_id="test:c", quote="q")
        with self.assertRaises(ValidationError):
            report(themes=[theme])

    def test_share_must_match_comment_count(self):
        theme = report().themes[0].model_copy(update={"share_of_comments": 0.5})
        with self.assertRaises(ValidationError):
            report(themes=[theme])

    def test_comment_in_two_themes_is_rejected(self):
        first = report().themes[0]
        second = first.model_copy(update={"id": "theme-02", "comment_ids": ["test:a:1"], "n_speakers": 1,
                                          "share_of_comments": 0.25})
        with self.assertRaises(ValidationError):
            report(themes=[first, second])

    def test_speaker_counts_cannot_exceed_comments(self):
        fields = report().themes[0].model_dump()
        with self.assertRaises(ValidationError):
            Theme(**{**fields, "n_speakers": 4})
        with self.assertRaises(ValidationError):
            Claim(text="One citation, two people.", citations=[cite("a", 1, "Protected")], n_speakers=2)

    def test_unknown_role_is_rejected(self):
        with self.assertRaises(ValidationError):
            cite("a", 1, "Protected", role="admin")

    def test_health_threads_must_be_listed(self):
        health = ConversationHealth(model="m", threads=[ThreadHealth(conversation_id="test:z", band="high", risk=0.9)])
        with self.assertRaises(ValidationError):
            report(health=health)


class GroundingTests(unittest.TestCase):
    conversations = [conversation("a"), conversation("b")]

    def test_grounded_report_passes(self):
        # The second claim's quote has single spaces where the comment has three.
        self.assertEqual(check_grounding(report(), self.conversations), [])
        assert_grounded(report(), self.conversations)

    def test_made_up_quote_wrong_thread_and_deleted_comment_are_caught(self):
        theme = report().themes[0]
        theme.claims[0].citations[0] = cite("a", 1, "Lanes doubled injuries")
        theme.claims[1].citations[0] = Citation(utterance_id="test:a:2", conversation_id="test:b",
                                                quote="took away parking")
        theme.summary_citations[0] = cite("b", 2, "[deleted]")
        problems = check_grounding(report(themes=[theme]), self.conversations)
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("quote not found" in p for p in problems))
        self.assertTrue(any("not in thread" in p for p in problems))
        self.assertTrue(any("deleted" in p for p in problems))
        with self.assertRaises(ValueError):
            assert_grounded(report(themes=[theme]), self.conversations)

    def test_wrong_speaker_counts_and_role_are_caught(self):
        theme = report().themes[0].model_copy(update={"n_speakers": 3})
        theme.claims[0] = theme.claims[0].model_copy(update={"citations": [
            cite("a", 1, "Protected lanes", "original_poster")]})
        theme.claims[1] = Claim(text="Shops and riders both care.", n_speakers=1, citations=[
            cite("a", 1, "Protected lanes"), cite("a", 2, "took away parking")])
        problems = check_grounding(report(themes=[theme]), self.conversations)
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("authors" in p and "theme-01: n_speakers" in p for p in problems))
        self.assertTrue(any("cited authors" in p for p in problems))
        self.assertTrue(any("original_poster" in p for p in problems))

    def test_missing_comments_are_caught(self):
        theme = report().themes[0]
        theme.claims[0].citations[0] = cite("a", 9, "anything")
        theme = theme.model_copy(update={"comment_ids": ["test:a:1", "test:a:2", "test:b:9"]})
        problems = check_grounding(report(themes=[theme]), self.conversations)
        self.assertEqual(len(problems), 2, problems)


if __name__ == "__main__":
    unittest.main()
