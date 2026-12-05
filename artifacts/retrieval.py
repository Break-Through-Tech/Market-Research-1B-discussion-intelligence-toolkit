"""Comment retrieval within one thread (issue #38).

Ranks a thread's comments against a query (a claim, a question) three ways:

  * `bm25`: keyword overlap (Okapi BM25 over lowercased word tokens);
  * `dense`: cosine similarity of sentence embeddings (the pipeline's
    bge-small vectors, already on `utterance.embedding`);
  * `hybrid`: reciprocal rank fusion of the two, which needs no score scaling.

    index = ThreadIndex.from_conversation(conversation)
    hits = index.search("what do people say about parking?", query_vector=embed([q])[0], k=10)

Used by `claim_support.py` to propose comments that may back each claim, and
by `search()` to answer questions about a thread.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from schema import Conversation

METHODS = ("bm25", "dense", "hybrid")
RRF_K = 60  # standard reciprocal-rank-fusion constant
_TOKEN = re.compile(r"[a-z0-9']+")
_STOP = frozenset(
    "a an and are as at be but by for from has have i if in is it its of on or so that the their them "
    "they this to was we were what when which who will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    utterance_id: str
    score: float
    rank: int


class ThreadIndex:
    """Searchable comments of one thread."""

    def __init__(self, ids: Sequence[str], texts: Sequence[str], vectors: np.ndarray | None = None,
                 k1: float = 1.5, b: float = 0.75) -> None:
        if vectors is not None and len(vectors) != len(ids):
            raise ValueError("one vector per comment")
        self.ids, self.texts = list(ids), list(texts)
        self.vectors = None if vectors is None else _unit(np.asarray(vectors, dtype=np.float32))
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(t)) for t in self.texts]
        self._lengths = np.array([sum(d.values()) for d in self._docs], dtype=float)
        self._avg = float(self._lengths.mean()) if len(self._docs) else 0.0
        df = Counter(term for d in self._docs for term in d)
        n = len(self._docs)
        self._idf = {term: float(np.log(1 + (n - f + 0.5) / (f + 0.5))) for term, f in df.items()}

    @classmethod
    def from_conversation(cls, conversation: Conversation, exclude_root: bool = False) -> "ThreadIndex":
        """Index the thread's live comments; uses embeddings when every indexed comment has one."""
        root_id = conversation.root().id if exclude_root else None
        rows = [u for u in conversation.utterances
                if not u.is_deleted and (u.text_clean or u.text).strip() and u.id != root_id]
        vectors = None
        if rows and all(u.embedding is not None for u in rows):
            vectors = np.asarray([u.embedding for u in rows], dtype=np.float32)
        return cls([u.id for u in rows], [(u.text_clean or u.text) for u in rows], vectors)

    def __len__(self) -> int:
        return len(self.ids)

    def bm25_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.ids))
        if not self._avg:
            return scores
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self._docs], dtype=float)
            scores += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self._lengths / self._avg))
        return scores

    def dense_scores(self, query_vector: Sequence[float]) -> np.ndarray:
        if self.vectors is None:
            raise ValueError("this index has no embeddings")
        return self.vectors @ _unit(np.asarray(query_vector, dtype=np.float32)[None, :])[0]

    def scores(self, query: str, query_vector: Sequence[float] | None = None,
               method: str = "hybrid") -> np.ndarray:
        """One score per comment; higher is more relevant. Hybrid falls back to BM25 without vectors."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method == "bm25" or (method == "hybrid" and (query_vector is None or self.vectors is None)):
            return self.bm25_scores(query)
        if query_vector is None:
            raise ValueError("dense search needs query_vector")
        dense = self.dense_scores(query_vector)
        if method == "dense":
            return dense
        return _rrf([self.bm25_scores(query), dense])

    def search(self, query: str, query_vector: Sequence[float] | None = None, k: int = 10,
               method: str = "hybrid") -> list[Hit]:
        """The `k` best comments, best first."""
        scores = self.scores(query, query_vector, method)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.ids[i], float(scores[i]), rank) for rank, i in enumerate(order, start=1)]


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def _rrf(score_lists: Sequence[np.ndarray]) -> np.ndarray:
    """Reciprocal rank fusion: sum of 1 / (RRF_K + rank) across rankings."""
    fused = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        ranks = np.empty(len(scores))
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        fused += 1.0 / (RRF_K + ranks)
    return fused


def mean_reciprocal_rank(relevant_ids: Sequence[set[str]], retrieved_ids: Sequence[list[str]]) -> float:
    """Mean over queries of 1 / rank of the first relevant comment (0 if none retrieved)."""
    values = []
    for relevant, retrieved in zip(relevant_ids, retrieved_ids):
        if not relevant:
            continue
        rank = next((i for i, cid in enumerate(retrieved, start=1) if cid in relevant), None)
        values.append(1.0 / rank if rank else 0.0)
    return float(np.mean(values)) if values else 0.0


__all__ = ["METHODS", "Hit", "ThreadIndex", "mean_reciprocal_rank", "tokenize"]
