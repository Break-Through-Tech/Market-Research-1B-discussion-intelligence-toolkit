"""Tests for the frozen-component stages and the report the pipeline builds.

Models are replaced by small fakes, so these run without the model files.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from discussion_intelligence import (
    ClusteringStage,
    Conversation,
    HealthStage,
    Pipeline,
    QualityStage,
    Speaker,
    Utterance,
    analyze,
    check_grounding,
    default_stages,
    missing_models,
)
from discussion_intelligence import models
from discussion_intelligence.report import THEMES_KEY, build_report
from discussion_intelligence.stages.quality import ranking_score

LONG = "word " * 20  # 20 words: long enough to cluster


def make_thread(texts, speakers=None, deleted=()):
    speakers = speakers or [f"s{i % 3}" for i in range(len(texts))]
    utterances = [
        Utterance(id=f"t:{i}", source_id=str(i), conversation_id="t", parent_id=None if i == 0 else "t:0",
                  speaker_id=speakers[i], text=text, created_at=None, depth=min(i, 1), is_deleted=i in deleted)
        for i, text in enumerate(texts)
    ]
    return Conversation(id="t", source_id="t", source="test", title="A thread", created_at=None,
                        utterances=utterances,
                        speakers={s: Speaker(id=s, handle=s, source="test") for s in set(speakers)})


# ---------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------


def test_missing_model_file_fails_clearly(tmp_path):
    with pytest.raises(models.ModelFileError, match="Drive"):
        models.verified_path("conversation_health", tmp_path / "nope.joblib")


def test_hash_mismatch_fails_unless_verification_is_off(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not the frozen model")
    with pytest.raises(models.ModelFileError, match="does not match"):
        models.verified_path("conversation_health", path)
    assert models.verified_path("conversation_health", path, verify=False) == path


def test_folder_hash_matches_the_checkpoint_notebook(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "w.bin").write_bytes(b"weights")
    per_file = {"config.json": hashlib.sha256(b"{}").hexdigest(),
                "sub/w.bin": hashlib.sha256(b"weights").hexdigest()}
    expected = hashlib.sha256(json.dumps(per_file, sort_keys=True).encode()).hexdigest()
    assert models.sha256_folder(tmp_path) == expected


def test_manifest_has_every_frozen_hash():
    for name in ("discourse", "comment_quality", "conversation_health"):
        assert models.expected_sha256(name), name
    assert models.embedding_revision()


@pytest.mark.parametrize("name", ["comment_quality", "conversation_health"])
def test_local_model_files_match_the_manifest(name):
    if not models.available(name):
        pytest.skip(f"{name} model file not present")
    models.verified_path(name)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


class FakeScorer:
    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        n = len(frame)
        return pd.DataFrame({
            "civility_score": [2.0] * n, "relevance_score": [2.0] * n,
            "reasoning_score": [2.0, 0.0][:n] + [1.0] * max(0, n - 2),
            "constructiveness_score": [1.0] * n,
            "reasoning_na_prob": [0.1, 0.9][:n] + [0.1] * max(0, n - 2),
        }, index=frame.index)


def test_ranking_score():
    scores = {"reasoning": 2.0, "constructiveness": 1.0, "reasoning_na_prob": 0.1}
    assert ranking_score(scores) == pytest.approx(0.75)
    assert ranking_score({**scores, "reasoning_na_prob": 0.9}) == pytest.approx(0.5)


def test_quality_stage_scores_live_comments():
    thread = make_thread(["Root question?", "A claim with a reason.", "[deleted]"], deleted={2})
    QualityStage(FakeScorer()).run(thread)
    root, reply, gone = thread.utterances
    assert root.quality_score == pytest.approx(0.75)
    assert reply.quality_score == pytest.approx(0.5)  # likely no claim: constructiveness only
    assert set(reply.metadata["quality"]) == {"civility", "relevance", "reasoning", "constructiveness",
                                              "reasoning_na_prob"}
    assert gone.quality_score is None


def test_quality_stage_rejects_wrong_model():
    with pytest.raises(TypeError):
        QualityStage(object())


class FakeRiskModel:
    def annotate(self, conversation):
        conversation.metadata["derailment_risk"] = {"risk": 0.7, "band": "high", "model": "fake",
                                                    "trained_on": "x"}
        return conversation


def test_health_band_reaches_the_report():
    report = analyze(make_thread(["Root", "Reply"]), stages=[HealthStage(FakeRiskModel())])
    assert report.health.band == "high" and report.health.risk == 0.7
    assert report.run.stages_run == ["health"]


def test_clustering_uses_long_comments_and_hides_small_themes():
    rng = np.random.default_rng(0)
    texts = ["Root?"] + [LONG] * 12 + [LONG, "short reply"]
    thread = make_thread(texts)
    centres = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    for i, utterance in enumerate(thread.utterances[1:13]):
        vector = centres[i // 6] + rng.normal(scale=0.05, size=3)
        utterance.embedding = list(vector / np.linalg.norm(vector))
    thread.utterances[13].embedding = list(centres[2])  # a lone third topic
    thread.utterances[14].embedding = list(centres[2])  # too short to cluster
    ClusteringStage(min_per_theme=3).run(thread)  # 13 comments: allow up to 4 themes

    info = thread.metadata["clustering"]
    assert info["n_clustered"] == 13
    assert info["n_themes"] == 2 and info["n_hidden"] == 1
    clusters = [u.metadata.get("cluster") for u in thread.utterances]
    assert clusters[0] is None and clusters[14] is None  # no embedding / too short
    assert len(set(clusters[1:7])) == 1 and len(set(clusters[7:13])) == 1
    assert clusters[1] != clusters[7]
    assert clusters[13] is None  # in a hidden one-comment theme


def test_clustering_without_long_comments_is_skipped():
    thread = make_thread(["Root?", "ok", "yes"])
    for u in thread.utterances:
        u.embedding = [1.0, 0.0, 0.0]
    ClusteringStage().run(thread)
    assert thread.metadata["clustering"]["status"] == "skipped"


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def test_themes_from_synthesis_reach_the_report_and_are_grounded():
    thread = make_thread(["Should we add bike lanes?", "Bike lanes cut injuries on our street.",
                          "Lanes removed parking for shops."], speakers=["a", "b", "c"])
    thread.metadata["clustering"] = {"n_clustered": 2}
    cite = lambda i, q: {"utterance_id": f"t:{i}", "quote": q}
    thread.metadata[THEMES_KEY] = [{
        "id": "theme-01", "label": "Bike lanes", "summary": "Safety versus parking.",
        "summary_citations": [cite(1, "cut injuries")], "comment_ids": ["t:1", "t:2"], "n_speakers": 2,
        "share_of_comments": 1.0,
        "claims": [{"text": "Lanes reduce injuries.", "citations": [cite(1, "Bike lanes cut injuries")]}],
    }]
    report = build_report(thread)
    assert report.themes[0].label == "Bike lanes"
    assert not any("No themes" in limitation for limitation in report.limitations)
    assert check_grounding(report, thread) == []


def test_default_stages_leave_out_missing_models(monkeypatch):
    monkeypatch.setattr(models, "available", lambda name: False)
    names = [stage.name for stage in default_stages()]
    assert names == ["embedding", "clustering", "synthesis", "retrieval"]
    assert set(missing_models()) == {"discourse", "quality", "health"}


def test_default_stages_include_present_models(monkeypatch):
    monkeypatch.setattr(models, "available", lambda name: True)
    names = [stage.name for stage in default_stages()]
    assert names == ["embedding", "discourse", "quality", "health", "clustering", "synthesis", "retrieval"]
    assert missing_models() == {}


def test_components_record_what_each_stage_used():
    report = Pipeline([HealthStage(FakeRiskModel()), QualityStage(FakeScorer())]).run(make_thread(["Root"]))
    assert report.components["health"]["model"] == "derailment-risk-mvp"
    assert "quality_score" in report.components["quality"]


def test_long_threads_get_at_least_one_theme_per_50_comments():
    from clustering import cluster_thread_kmeans

    rng = np.random.default_rng(0)
    # Two well-separated blobs of 150 points: silhouette alone would pick k = 2.
    vectors = np.vstack([rng.normal(0, 0.05, (150, 8)) + 1, rng.normal(0, 0.05, (150, 8)) - 1])
    assert len(set(cluster_thread_kmeans(vectors, comments_per_theme=None))) == 2
    assert len(set(cluster_thread_kmeans(vectors))) >= 6  # ceil(300 / 50)
    short = vectors[::10]  # 30 points: the floor doesn't apply
    assert len(set(cluster_thread_kmeans(short))) == 2


def test_pickled_models_need_the_manifest_scikit_learn_version(monkeypatch):
    import sklearn

    from discussion_intelligence import models

    models.check_sklearn_version("discourse")  # not a pickle: never checked
    monkeypatch.setattr(sklearn, "__version__", "0.0.1")
    with pytest.raises(models.ModelFileError, match=r"pip install scikit-learn=="):
        models.check_sklearn_version("conversation_health")


def test_models_folder_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(models.MODELS_ENV, str(tmp_path))
    assert models.default_path("conversation_health") == tmp_path / "derailment_risk.joblib"
    assert not models.available("conversation_health")
    with pytest.raises(models.ModelFileError, match=models.MODELS_ENV):
        models.verified_path("conversation_health")


def test_missing_manifest_warns(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "MANIFEST_CANDIDATES", (tmp_path / "nope.json",))
    models.manifest.cache_clear()
    try:
        with pytest.warns(UserWarning, match="NOT be checked"):
            assert models.manifest() == {}
    finally:
        models.manifest.cache_clear()
