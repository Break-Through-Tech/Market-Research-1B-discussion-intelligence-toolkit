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
    assert_grounded,
    check_grounding,
)
from schema import Conversation, Speaker, Utterance

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)
CID = "test:t1"
# (speaker, text); the first comment's author is the original poster.
COMMENTS = [
    ("alice", "Should the city add protected bike lanes and change the bus schedule?"),
    ("bo", "Yes. Protected lanes cut cyclist injuries on our street within a year."),
    ("alice", "The lanes took away parking that   local shops depend on."),
    ("bo", "Buses now come every 10 minutes, so I stopped driving to work."),
    ("dee", "[deleted]"),
]


def thread(cid=CID):
    utterances = [
        Utterance(id=f"{cid}:{i}", source_id=str(i), conversation_id=cid,
                  parent_id=None if i == 0 else f"{cid}:0", speaker_id=speaker,
                  text=text, created_at=NOW, depth=min(i, 1), is_deleted=text == "[deleted]")
        for i, (speaker, text) in enumerate(COMMENTS)
    ]
    speakers = {u.speaker_id: Speaker(id=u.speaker_id, handle=u.speaker_id, source="test") for u in utterances}
    return Conversation(id=cid, source_id="t1", source="test", created_at=NOW,
                        utterances=utterances, speakers=speakers)


def cite(i, quote, role=None):
    return Citation(utterance_id=f"{CID}:{i}", quote=quote, speaker_role=role)


def theme(**changes):
    fields = dict(
        id="theme-01", label="Street design",
        summary="People weigh safer bike lanes against lost parking.",
        summary_citations=[cite(1, "Protected lanes cut cyclist injuries")],
        comment_ids=[f"{CID}:1", f"{CID}:2", f"{CID}:3"], n_speakers=2, share_of_comments=0.75,
        discourse_acts={"answer": 2, "disagreement": 1},
        claims=[
            Claim(text="Protected lanes reduced injuries.",
                  citations=[cite(1, "Protected lanes cut cyclist injuries on our street")], n_speakers=1),
            Claim(text="Lanes removed parking shops rely on.",
                  citations=[cite(2, "took away parking that local shops depend on", "original_poster")],
                  n_speakers=1),
        ],
    )
    fields.update(changes)
    return Theme(**fields)


def report(**changes):
    fields = dict(
        title="Bike lanes and buses", generated_at=NOW,
        conversation=ConversationRef(id=CID, source="test", n_comments=5, n_speakers=3),
        n_clustered_comments=4, themes=[theme()],
        health=ConversationHealth(band="medium", risk=0.5, model="derailment-risk-mvp"),
    )
    fields.update(changes)
    return Report(**fields)


class SchemaTests(unittest.TestCase):
    def test_valid_report_and_helpers(self):
        r = report()
        self.assertEqual(r.themes[0].n_comments, 3)
        self.assertEqual(len(list(r.citations())), 3)

    def test_json_round_trip_and_json_schema(self):
        r = report()
        self.assertEqual(Report.model_validate_json(r.model_dump_json()), r)
        self.assertIn("Citation", json.dumps(Report.model_json_schema()))

    def test_claim_needs_a_citation(self):
        with self.assertRaises(ValidationError):
            Claim(text="Unsupported.", citations=[])

    def test_quote_length_is_capped_and_roles_are_fixed(self):
        with self.assertRaises(ValidationError):
            cite(1, "x" * 301)
        with self.assertRaises(ValidationError):
            cite(1, "Protected", role="admin")

    def test_share_must_match_comment_count(self):
        with self.assertRaises(ValidationError):
            report(themes=[theme(share_of_comments=0.5)])

    def test_comment_in_two_themes_is_rejected(self):
        second = theme(id="theme-02", comment_ids=[f"{CID}:1"], n_speakers=1, share_of_comments=0.25)
        with self.assertRaises(ValidationError):
            report(themes=[theme(), second])

    def test_counts_cannot_exceed_the_thread(self):
        with self.assertRaises(ValidationError):
            theme(n_speakers=4)  # more speakers than comments
        with self.assertRaises(ValidationError):
            Claim(text="One citation, two people.", citations=[cite(1, "Protected")], n_speakers=2)
        small = ConversationRef(id=CID, source="test", n_comments=5, n_speakers=1)
        with self.assertRaises(ValidationError):
            report(conversation=small)  # theme has 2 speakers, thread 1
        with self.assertRaises(ValidationError):
            report(n_clustered_comments=6)  # more than the thread's comments


class GroundingTests(unittest.TestCase):
    conversation = thread()

    def test_grounded_report_passes(self):
        # The second claim's quote has single spaces where the comment has three.
        self.assertEqual(check_grounding(report(), self.conversation), [])
        assert_grounded(report(), self.conversation)

    def test_made_up_quote_and_deleted_comment_are_caught(self):
        bad = theme(summary_citations=[cite(4, "[deleted]")], claims=[
            Claim(text="Lanes doubled injuries.", citations=[cite(1, "Lanes doubled injuries")])])
        problems = check_grounding(report(themes=[bad]), self.conversation)
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(any("quote not found" in p for p in problems))
        self.assertTrue(any("deleted" in p for p in problems))
        with self.assertRaises(ValueError):
            assert_grounded(report(themes=[bad]), self.conversation)

    def test_report_for_another_thread_is_caught(self):
        problems = check_grounding(report(), thread("test:other"))
        self.assertTrue(any("report is about" in p for p in problems))

    def test_wrong_speaker_counts_and_role_are_caught(self):
        bad = theme(n_speakers=3, claims=[
            Claim(text="The poster supports lanes.", citations=[cite(1, "Protected lanes", "original_poster")]),
            Claim(text="Shops and riders both care.", n_speakers=1,
                  citations=[cite(1, "Protected lanes"), cite(2, "took away parking")]),
        ])
        problems = check_grounding(report(themes=[bad]), self.conversation)
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("theme-01: n_speakers" in p for p in problems))
        self.assertTrue(any("cited authors" in p for p in problems))
        self.assertTrue(any("original_poster" in p for p in problems))

    def test_missing_comments_are_caught(self):
        bad = theme(comment_ids=[f"{CID}:1", f"{CID}:2", f"{CID}:9"],
                    claims=[Claim(text="Something.", citations=[cite(9, "anything")])])
        problems = check_grounding(report(themes=[bad]), self.conversation)
        self.assertEqual(len(problems), 2, problems)


if __name__ == "__main__":
    unittest.main()


def test_comment_url_uses_connector_links_then_reddit_permalinks():
    from report_schema import comment_url

    conversation = thread()
    reply = conversation.utterances[1]
    assert comment_url(conversation, reply) is None  # no link and not Reddit
    conversation.source, conversation.url = "reddit", "https://www.reddit.com/r/WTF/comments/26vxej/smoke/"
    reply.source_id = "t1_chv2fao"
    assert comment_url(conversation, reply) == "https://www.reddit.com/r/WTF/comments/26vxej/smoke/chv2fao/"
    assert comment_url(conversation, conversation.root()) == conversation.url
    reply.metadata["url"] = "https://example.com/c/1"
    assert comment_url(conversation, reply) == "https://example.com/c/1"
