"""Clustering stage — wraps `artifacts/clustering.py` (Tiffany, PR #26).

Groups a thread's comments by theme and records the group on each utterance.

There is no `cluster` enrichment slot in the schema, so the label goes in
`utterance.metadata["cluster"]` — the documented home for anything the
canonical schema does not model.

Honest note: corpus-level KMeans scored silhouette ~0.02 in PR #26, i.e. the
groups overlapped badly. This stage therefore uses `cluster_thread`, the
agglomerative per-thread path, which does not require guessing a cluster count
up front. Clustering quality remains an open problem (see README).
"""

from __future__ import annotations

from ..schema import Conversation
from .base import Stage


class ClusteringStage(Stage):
    """Cluster one thread's utterances by embedding similarity.

    Requires `EmbeddingStage` to have run first; utterances without an
    `embedding` are left unclustered rather than treated as a zero vector.

    Args:
        distance_threshold: Cosine-distance cutoff for merging comments.
            Model-specific — bge-small's similarities run higher than the other
            candidates', per the embedding comparison.
        min_utterances: Threads smaller than this are left unclustered; there
            is nothing meaningful to group.
    """

    name = "clustering"

    def __init__(self, *, distance_threshold: float = 0.6, min_utterances: int = 5) -> None:
        self.distance_threshold = distance_threshold
        self.min_utterances = min_utterances

    def run(self, conversation: Conversation) -> Conversation:
        embedded = [u for u in conversation.utterances if u.embedding is not None]
        if len(embedded) < self.min_utterances:
            conversation.metadata["clustering"] = {
                "status": "skipped",
                "reason": f"{len(embedded)} embedded utterances < min_utterances={self.min_utterances}",
            }
            return conversation

        from .._compat import ensure_artifacts_importable

        ensure_artifacts_importable()
        import numpy as np
        from clustering import cluster_summary, cluster_thread

        vectors = np.asarray([u.embedding for u in embedded], dtype=np.float32)
        labels = cluster_thread(vectors, distance_threshold=self.distance_threshold)

        for utterance, label in zip(embedded, labels):
            utterance.metadata["cluster"] = int(label)

        conversation.metadata["clustering"] = {
            "status": "ok",
            "distance_threshold": self.distance_threshold,
            **cluster_summary(labels),
        }
        return conversation
