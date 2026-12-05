"""Clustering stage — groups a thread's comments into themes.

Wraps `cluster_thread_kmeans` in `artifacts/clustering.py`, the choice frozen
in issue #36 (`reports/pipeline-components.md`, "Clustering"): KMeans within
the thread, with the number of themes chosen by cosine silhouette. A fixed
distance cutoff put 97-100% of comments in one theme on long threads.

Only comments of at least `min_words` words are clustered: short ones ("thanks",
"this") carry no topic. Themes with fewer than `min_theme_size` comments are
hidden. A comment in a shown theme gets `utterance.metadata["cluster"]` (an
int); summary counts go to `conversation.metadata["clustering"]`.
"""

from __future__ import annotations

from ..schema import Conversation
from .base import Stage


class ClusteringStage(Stage):
    """Cluster one thread's comments by embedding similarity.

    Requires `EmbeddingStage` to have run first; comments without an
    `embedding` are not clustered.

    Args:
        min_words: Comments shorter than this don't define themes.
        min_theme_size: Smaller themes are hidden.
        max_k: Most themes a thread can have.
        min_per_theme: At most one theme per this many clustered comments.
        comments_per_theme: At least one theme per this many clustered comments (long threads).
    """

    name = "clustering"

    def __init__(
        self,
        *,
        min_words: int = 15,
        min_theme_size: int = 3,
        max_k: int = 8,
        min_per_theme: int = 5,
        comments_per_theme: int | None = 50,
    ) -> None:
        self.min_words = min_words
        self.min_theme_size = min_theme_size
        self.max_k = max_k
        self.min_per_theme = min_per_theme
        self.comments_per_theme = comments_per_theme

    def run(self, conversation: Conversation) -> Conversation:
        from .._compat import ensure_artifacts_importable

        ensure_artifacts_importable()
        import numpy as np
        from clustering import cluster_thread_kmeans
        from text_features import word_count

        eligible = [
            u for u in conversation.utterances
            if u.embedding is not None and not u.is_deleted
            and word_count(u.text_clean or u.text) >= self.min_words
        ]
        summary = {"n_clustered": len(eligible), "min_words": self.min_words}
        if not eligible:
            conversation.metadata["clustering"] = {**summary, "status": "skipped",
                                                   "reason": f"no comments of {self.min_words}+ words"}
            return conversation

        vectors = np.asarray([u.embedding for u in eligible], dtype=np.float32)
        labels = cluster_thread_kmeans(vectors, max_k=self.max_k, min_per_theme=self.min_per_theme,
                                       comments_per_theme=self.comments_per_theme)
        sizes = np.bincount(labels)
        shown = {int(label) for label, size in enumerate(sizes) if size >= self.min_theme_size}
        for utterance, label in zip(eligible, labels):
            if int(label) in shown:
                utterance.metadata["cluster"] = int(label)
        conversation.metadata["clustering"] = {
            **summary,
            "status": "ok",
            "n_themes": len(shown),
            "theme_sizes": {int(label): int(sizes[label]) for label in sorted(shown)},
            "n_hidden": int(sum(size for label, size in enumerate(sizes) if label not in shown)),
        }
        return conversation

    def describe(self) -> dict:
        return {"method": "KMeans within the thread, k by cosine silhouette",
                "min_words": self.min_words, "min_theme_size": self.min_theme_size,
                "comments_per_theme": self.comments_per_theme}
