import copy
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artifacts"))

from conversation_quality import (
    RICH_REPLY_COLUMNS,
    add_log_structural_features,
    add_reply_summary_features,
    add_reply_scores,
    load_examples,
    load_replies,
)
from derailment_risk import BANDS, METADATA_KEY, DerailmentRiskModel
from schema import Conversation, Speaker, Utterance

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
CIVIL_TEXTS = ["thanks, fair point", "good argument, I agree partly", "interesting, thanks"]
HOSTILE_TEXTS = ["you idiot liar", "you are stupid", "shut up, idiot"]


def thread(cid, texts, derailed, pair_id, split, gap_minutes=10):
    """A linear CGA-style chain; the last text plays the outcome comment."""
    utterances = [
        Utterance(
            id=f"{cid}:u{i}", source_id=f"u{i}", conversation_id=cid,
            parent_id=None if i == 0 else f"{cid}:u{i - 1}", speaker_id=f"s{i % 2}",
            text=text, text_clean=text, created_at=BASE + timedelta(minutes=gap_minutes * i),
            depth=i, score=1,
        )
        for i, text in enumerate(texts)
    ]
    return Conversation(
        id=cid, source_id=cid.rsplit(":", 1)[-1], source="reddit", created_at=BASE,
        utterances=utterances,
        speakers={s: Speaker(id=s, handle=s, source="reddit") for s in ("s0", "s1")},
        metadata={"source_metadata": {"has_removed_comment": derailed, "pair_id": pair_id, "split": split}},
    )


def toy_corpus():
    """Matched pairs: derailed threads have hostile, fast replies; civil ones polite, slow replies."""
    conversations = []
    for i in range(14):  # 10 train pairs (enough for 5 folds), 4 val pairs
        split = "train" if i < 10 else "val"
        civil, hostile = CIVIL_TEXTS[i % 3], HOSTILE_TEXTS[i % 3]
        conversations.append(thread(f"x:p{i}a", ["opening view", hostile, hostile, "you are wrong, idiot"],
                                    True, f"p{i}b", split, gap_minutes=2))
        conversations.append(thread(f"x:p{i}b", ["opening view", civil, civil, "fair point"],
                                    False, f"p{i}a", split, gap_minutes=30))
    return conversations


class FeatureTests(unittest.TestCase):
    def test_reply_summary_features(self):
        frame = pd.DataFrame({"reply_min_civil": [0.2, 0.5], "reply_mean_civil": [0.5, 0.5],
                              "reply_last_civil": [0.2, 0.8]})
        out = add_reply_summary_features(frame)
        self.assertEqual(list(out.columns[-4:]), list(RICH_REPLY_COLUMNS[-4:]))
        np.testing.assert_allclose(out["reply_last_minus_min"], [0.0, 0.3])
        np.testing.assert_allclose(out["reply_last_minus_mean"], [-0.3, 0.3])
        np.testing.assert_allclose(out["reply_last_is_min"], [1.0, 0.0])
        self.assertNotIn("reply_last_minus_min", frame)  # input left unchanged

    def test_log_features_clip_negatives_and_keep_originals(self):
        frame = pd.DataFrame({"duration_seconds": [0.0, np.e - 1, -5.0], "unrelated": [1, 2, 3]})
        out = add_log_structural_features(frame)
        np.testing.assert_allclose(out["log1p_duration_seconds"], [0.0, 1.0, 0.0])
        self.assertIn("duration_seconds", out)
        self.assertNotIn("log1p_unrelated", out)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conversations = toy_corpus()
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        with handle:
            for conversation in cls.conversations:
                handle.write(conversation.model_dump_json() + "\n")
        finals, openings = load_replies(handle.name)
        cls.examples = add_reply_scores(load_examples(handle.name), finals, openings)
        train = cls.examples[cls.examples["split"] == "train"]
        cls.model = DerailmentRiskModel.fit(train, finals[finals["split"] == "train"])
        cls.val = cls.examples[cls.examples["split"] == "val"]

    def test_risk_is_a_probability_and_ranks_hostile_context_higher(self):
        risks = self.model.risks(self.val)
        self.assertTrue(((risks >= 0) & (risks <= 1)).all())
        derailed = self.val["label"].eq("derailed").to_numpy()
        self.assertGreater(risks[derailed].mean(), risks[~derailed].mean())

    def test_single_conversation_matches_batch_scores(self):
        batch = dict(zip(self.val["conversation_id"], self.model.risks(self.val)))
        for conversation in self.conversations:
            if conversation.id in batch:
                self.assertAlmostEqual(self.model.risk(conversation, exclude_final=True), batch[conversation.id])

    def test_default_reads_every_comment(self):
        conversation = self.conversations[0]
        full = self.model.conversation_row(conversation)
        context = self.model.conversation_row(conversation, exclude_final=True)
        self.assertEqual(full["n_utterances"].iloc[0], context["n_utterances"].iloc[0] + 1)

    def test_conversation_without_reply_text_still_scores(self):
        conversation = thread("x:empty", ["[deleted]", "[deleted]"], False, "none", "test")
        for utterance in conversation.utterances:
            utterance.is_deleted = True
        self.assertTrue(0.0 <= self.model.risk(conversation) <= 1.0)

    def test_bands_follow_tertile_edges(self):
        model = copy.deepcopy(self.model).set_bands([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        low, high = model.band_edges
        self.assertLess(low, high)
        self.assertEqual([model.band(r) for r in (0.0, (low + high) / 2, 1.0)], list(BANDS))

    def test_annotate_writes_metadata(self):
        conversation = self.conversations[-1].model_copy(deep=True)
        self.model.annotate(conversation)
        result = conversation.metadata[METADATA_KEY]
        self.assertIn(result["band"], BANDS)
        self.assertAlmostEqual(result["risk"], round(self.model.risk(conversation), 4))

    def test_drivers_add_up_to_the_log_odds(self):
        conversation = self.conversations[-1].model_copy(deep=True)
        drivers = self.model.drivers(conversation)
        risk = self.model.risk(conversation)
        intercept = self.model.conversation_model.pipeline.named_steps["classifier"].intercept_[0]
        civil_is_positive = list(self.model.conversation_model.pipeline.named_steps["classifier"].classes_)[1] == "civil"
        log_odds = sum(d["effect"] for d in drivers) + (-intercept if civil_is_positive else intercept)
        self.assertAlmostEqual(1 / (1 + np.exp(-log_odds)), risk, places=6)
        self.assertFalse(any(d["input"].startswith("log1p_") for d in drivers))  # log twins merged
        self.model.annotate(conversation, top=3)
        self.assertEqual(len(conversation.metadata[METADATA_KEY]["drivers"]), 3)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.model.save(Path(tmp) / "model.joblib")
            loaded = DerailmentRiskModel.load(path)
        np.testing.assert_allclose(loaded.risks(self.val), self.model.risks(self.val))
        self.assertEqual(loaded.band_edges, self.model.band_edges)


if __name__ == "__main__":
    unittest.main()


class TextCleanOptionalTest(unittest.TestCase):
    def test_reply_summary_falls_back_to_raw_text(self):
        model = DerailmentRiskModel.__new__(DerailmentRiskModel)

        class Reply:
            def quality_scores(self, texts):
                self.seen = list(texts)
                return np.ones(len(texts))

        model.reply_model = Reply()
        utterances = [SimpleNamespace(is_deleted=False, text_clean=None, text="raw reply"),
                      SimpleNamespace(is_deleted=False, text_clean="clean reply", text="x"),
                      SimpleNamespace(is_deleted=False, text_clean=None, text="  ")]
        summary = model._reply_summary(utterances)
        self.assertEqual(model.reply_model.seen, ["raw reply", "clean reply"])
        self.assertEqual(summary["reply_mean_civil"], 1.0)
