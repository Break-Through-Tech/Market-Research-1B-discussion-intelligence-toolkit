"""Tests for thread retrieval and the retrieval stage (no models or API: fake embeddings and client)."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from discussion_intelligence import Conversation, Pipeline, Speaker, Utterance, check_grounding, search
from discussion_intelligence.report import THEMES_KEY, Citation, Claim, Theme, build_report
from discussion_intelligence.stages import RetrievalStage

import claim_support  # artifacts/, via pytest config
from retrieval import ThreadIndex, mean_reciprocal_rank, tokenize

TEXTS = [
    "Should the city build protected bike lanes downtown?",                 # 0 root
    "Protected bike lanes cut injuries on our street by half.",             # 1 safety
    "Our street got safer for cyclists after the lanes went in.",           # 2 safety, few shared words
    "The lanes removed parking that corner shops depend on.",               # 3 parking
    "Shops lost customers when the parking spaces disappeared.",            # 4 parking
    "[deleted]",                                                            # 5 deleted
]
# Two topics in 2-D: safety along x, parking along y.
VECTORS = [[0.7, 0.7], [1.0, 0.05], [0.95, 0.1], [0.05, 1.0], [0.1, 0.95], [0.5, 0.5]]


def make_thread(with_vectors=True):
    utterances = [
        Utterance(id=f"t:{i}", source_id=str(i), conversation_id="t", parent_id=None if i == 0 else "t:0",
                  speaker_id=f"s{i}", text=text, created_at=None, depth=min(i, 1), is_deleted=i == 5,
                  embedding=VECTORS[i] if with_vectors else None)
        for i, text in enumerate(TEXTS)
    ]
    conversation = Conversation(id="t", source_id="t", source="test", title="Bike lanes", created_at=None,
                                utterances=utterances,
                                speakers={f"s{i}": Speaker(id=f"s{i}", handle=f"s{i}", source="test")
                                          for i in range(len(TEXTS))})
    if with_vectors:
        conversation.metadata["embedding_model"] = "fake"
    return conversation


def fake_embed(texts):
    """Safety words point along x, parking words along y."""
    out = []
    for text in texts:
        t = text.lower()
        out.append([1.0 if ("safe" in t or "injur" in t) else 0.1, 1.0 if ("parking" in t or "shop" in t) else 0.1])
    return np.asarray(out)


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("The lanes, and THE shops!") == ["lanes", "shops"]


def test_bm25_prefers_keyword_matches():
    index = ThreadIndex.from_conversation(make_thread(with_vectors=False))
    hits = index.search("parking for shops", method="bm25", k=2)
    assert {h.utterance_id for h in hits} == {"t:3", "t:4"}
    assert index.bm25_scores("zebra").sum() == 0


def test_dense_finds_paraphrases_keywords_miss():
    index = ThreadIndex.from_conversation(make_thread())
    query = "Is cycling safer now?"
    dense = [h.utterance_id for h in index.search(query, fake_embed([query])[0], method="dense", k=2)]
    assert "t:2" in dense  # shares no keyword with "safer now" except via the embedding


def test_hybrid_falls_back_to_bm25_without_vectors():
    index = ThreadIndex.from_conversation(make_thread(with_vectors=False))
    assert index.vectors is None
    np.testing.assert_allclose(index.scores("parking"), index.bm25_scores("parking"))
    with pytest.raises(ValueError):
        index.scores("parking", method="dense")


def test_index_skips_deleted_and_needs_every_vector():
    thread = make_thread()
    assert "t:5" not in ThreadIndex.from_conversation(thread).ids
    thread.utterances[2].embedding = None
    assert ThreadIndex.from_conversation(thread).vectors is None
    assert "t:0" not in ThreadIndex.from_conversation(thread, exclude_root=True).ids


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([{"b"}, {"z"}], [["a", "b"], ["a", "b"]]) == pytest.approx(0.25)


def test_search_function_uses_embeddings_when_present():
    hits = search(make_thread(), "parking problems for shops", k=2, embed=fake_embed)
    assert {h["utterance_id"] for h in hits} == {"t:3", "t:4"}
    assert hits[0]["rank"] == 1
    keyword_only = search(make_thread(with_vectors=False), "parking", k=1)
    assert keyword_only[0]["utterance_id"] in {"t:3", "t:4"}


class FakeClient:
    def __init__(self, answer=None, stop_reason="end_turn"):
        self.answer, self.stop_reason, self.requests = answer, stop_reason, []
        self.messages = self

    def create(self, **params):
        self.requests.append(params)
        text = json.dumps(self.answer) if self.answer is not None else ""
        return SimpleNamespace(stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=500, output_tokens=50))


def claim_thread():
    thread = make_thread()
    claim = Claim(text="Protected lanes made the street safer.",
                  citations=[Citation(utterance_id="t:1", quote="cut injuries on our street")], n_speakers=1)
    thread.metadata[THEMES_KEY] = [Theme(
        id="theme-01", label="Safety", summary="Lanes and safety.",
        summary_citations=[Citation(utterance_id="t:1", quote="cut injuries")],
        comment_ids=["t:1", "t:2"], n_speakers=2, share_of_comments=0.5, claims=[claim])]
    thread.metadata["clustering"] = {"n_clustered": 4}
    return thread


def refs(client):
    """C-ref -> utterance text, as the request showed them."""
    content = client.requests[0]["messages"][0]["content"]
    return {ref: text for ref, text in re.findall(r'<comment id="(C\d+)">\n(.*?)\n</comment>', content, re.S)}


def test_candidates_exclude_cited_comments_and_the_opening_post():
    thread = claim_thread()
    claims = thread.metadata[THEMES_KEY][0].claims
    index = ThreadIndex.from_conversation(thread, exclude_root=True)
    (cands,) = claim_support.find_candidates(index, claims, k=10, embed=fake_embed)
    assert "t:1" not in cands and "t:0" not in cands and "t:5" not in cands
    assert cands[0] == "t:2"  # the safety paraphrase ranks first


def test_confirmed_candidate_becomes_a_checked_citation():
    thread = claim_thread()
    # Ask the fake to confirm whichever ref the request gave the safety paraphrase.
    probe = FakeClient({"claims": []})
    RetrievalStage(probe, embed=fake_embed).run(claim_thread())
    ref = next(r for r, text in refs(probe).items() if text.startswith("Our street got safer"))
    other = next(r for r, text in refs(probe).items() if text.startswith("The lanes removed parking"))
    answer = {"claims": [{"claim_id": "K1", "supporting": [
        {"comment_id": ref, "quote": "got safer for cyclists"},
        {"comment_id": other, "quote": "parking that corner shops"},       # a candidate, but fine: model's call
        {"comment_id": ref, "quote": "made up words not in the comment"},  # bad quote: dropped
    ]}]}
    RetrievalStage(FakeClient(answer), embed=fake_embed).run(thread)

    claim = thread.metadata[THEMES_KEY][0].claims[0]
    assert [c.utterance_id for c in claim.citations] == ["t:1", "t:2", "t:3"]
    assert claim.n_speakers == 3
    info = thread.metadata["retrieval"]
    assert info["added"] == 2 and info["calls"] == 1
    assert any("quote not found" in p for p in info["problems"])
    assert check_grounding(build_report(thread), thread) == []


def test_comment_that_was_not_a_candidate_is_rejected():
    thread = claim_thread()
    claims = thread.metadata[THEMES_KEY][0].claims
    added, problems = claim_support.apply_answer(
        {"claims": [{"claim_id": "K1", "supporting": [{"comment_id": "C1", "quote": "Our street got safer"}]}]},
        thread, claims, candidates=[["t:3"]], id_of={"C1": "t:2"})
    assert added == [[]] and "not one of its candidates" in problems[0]
    assert len(claims[0].citations) == 1


def test_refusal_adds_nothing():
    thread = claim_thread()
    RetrievalStage(FakeClient(stop_reason="refusal"), embed=fake_embed).run(thread)
    assert len(thread.metadata[THEMES_KEY][0].claims[0].citations) == 1
    assert thread.metadata["retrieval"]["problems"] == ["refusal"]


def test_stage_without_claims_needs_no_api():
    thread = make_thread()
    client = FakeClient()
    RetrievalStage(client, embed=fake_embed).run(thread)
    assert thread.metadata["retrieval"]["status"] == "skipped" and client.requests == []


def test_stage_without_api_access_is_skipped(monkeypatch):
    import anthropic

    def no_access(*args, **kwargs):
        raise anthropic.AnthropicError("no credentials")

    monkeypatch.setattr(anthropic, "Anthropic", no_access)
    thread = claim_thread()
    report = Pipeline([RetrievalStage(embed=fake_embed)]).run(thread)
    assert "API access" in report.run.stages_skipped["retrieval"]
