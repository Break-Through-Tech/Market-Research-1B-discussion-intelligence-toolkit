"""Cross-validation helpers for model comparison (October Task #2).

Extracted from `notebooks/06_embedding_comparison.ipynb`, which used these to
compare TF-IDF against three sentence-embedding models and select bge-small.

In the notebook these closed over cell-level globals (`y`, `folds`, `labeled`,
`cached`). Here every input is an argument, which is what makes them reusable
and testable. The logic is unchanged.

Imports follow the repository's artifacts-on-PYTHONPATH convention.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from evaluation import classification_metrics

Fold = tuple[np.ndarray, np.ndarray]
Featurize = Callable[[np.ndarray, np.ndarray], tuple[Any, Any]]


class Majority:
    """Predicts the most common training label for everything.

    The floor every other model has to clear. Kept as a class so it satisfies
    the same `fit`/`predict` interface as the scikit-learn estimators it is
    compared against.
    """

    def __init__(self) -> None:
        self.label: Any = None

    def fit(self, X: Any, y: Sequence[Any]) -> "Majority":
        self.label = Counter(y).most_common(1)[0][0]
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        return np.array([self.label] * n)


def balanced_lr(max_iter: int = 2000):
    """Logistic regression that weights classes by inverse frequency.

    Discourse labels are heavily imbalanced, so an unbalanced model scores well
    by ignoring the rare classes — which macro F1 then punishes.
    """
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=max_iter, class_weight="balanced")


def tfidf_features(texts: Sequence[str], **kwargs) -> Featurize:
    """Featurizer that fits TF-IDF on the training fold only.

    Fitting inside the fold matters: fitting the vectorizer on all the text
    first would leak test-fold vocabulary into training.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    options = {
        "lowercase": True,
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": 100_000,
        **kwargs,
    }
    texts = list(texts)

    def featurize(train: np.ndarray, test: np.ndarray):
        vectorizer = TfidfVectorizer(**options)
        train_texts = [texts[i] for i in train]
        test_texts = [texts[i] for i in test]
        return vectorizer.fit_transform(train_texts), vectorizer.transform(test_texts)

    return featurize


def embedding_features(vectors: np.ndarray) -> Featurize:
    """Featurizer that slices pre-computed embeddings by fold.

    Embeddings come from a frozen encoder, so there is nothing to fit and no
    leakage in slicing them directly.
    """
    vectors = np.asarray(vectors)

    def featurize(train: np.ndarray, test: np.ndarray):
        return vectors[train], vectors[test]

    return featurize


def cross_validate(
    featurize: Featurize,
    make_model: Callable[[], Any],
    folds: Sequence[Fold],
    y: np.ndarray,
) -> tuple[list[float], np.ndarray]:
    """Run grouped cross-validation and collect out-of-fold predictions.

    Args:
        featurize: Builds `(X_train, X_test)` from fold indices.
        make_model: Returns a fresh unfitted estimator per fold.
        folds: `(train_idx, test_idx)` pairs, grouped so one conversation never
            spans folds.
        y: Labels aligned with the indices the folds refer to.

    Returns:
        `(per_fold_macro_f1, out_of_fold_predictions)`. The per-fold list gives
        the spread; the pooled predictions give per-class numbers.
    """
    y = np.asarray(y)
    fold_f1: list[float] = []
    oof = np.empty(len(y), dtype=object)

    for train, test in folds:
        X_train, X_test = featurize(train, test)
        model = make_model().fit(X_train, y[train])
        oof[test] = model.predict(X_test)
        fold_f1.append(classification_metrics(y[test], oof[test]).macro_f1)

    return fold_f1, oof


def summarize_runs(
    runs: dict[str, tuple[Featurize, Callable[[], Any]]],
    folds: Sequence[Fold],
    y: np.ndarray,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Cross-validate several named configurations and build a comparison table.

    The folds must cover every index, because the accuracy and weighted-F1
    columns are computed over the pooled out-of-fold predictions. A standard
    k-fold split satisfies this; a single train/test split does not.

    Returns `(results, out_of_fold_predictions)` keyed by run name.
    """
    y = np.asarray(y)

    covered = set()
    for _, test in folds:
        covered.update(int(i) for i in test)
    missing = len(y) - len(covered)
    if missing:
        raise ValueError(
            f"folds must cover every index for pooled metrics; {missing} of "
            f"{len(y)} rows are in no test fold. Use cross_validate() directly "
            "for an incomplete split."
        )
    results: dict[str, dict[str, float]] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, (featurize, make_model) in runs.items():
        fold_f1, predictions[name] = cross_validate(featurize, make_model, folds, y)
        pooled = classification_metrics(y, predictions[name])
        results[name] = {
            "macro F1": float(np.mean(fold_f1)),
            "± std": float(np.std(fold_f1)),
            "accuracy": pooled.accuracy,
            "weighted F1": pooled.weighted_f1,
        }

    return results, predictions


def binary_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[Fold],
    *,
    max_iter: int = 2000,
) -> dict[str, float]:
    """Cross-validated accuracy and ROC AUC for a binary target.

    Used for conversation-level derailment, where AUC matters more than
    accuracy because the operating threshold is not fixed.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score

    y = np.asarray(y)
    accuracies: list[float] = []
    aucs: list[float] = []

    for train, test in folds:
        model = LogisticRegression(max_iter=max_iter).fit(X[train], y[train])
        accuracies.append(accuracy_score(y[test], model.predict(X[test])))
        aucs.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))

    return {
        "accuracy": float(np.mean(accuracies)),
        "ROC AUC": float(np.mean(aucs)),
        "AUC ± std": float(np.std(aucs)),
    }


def nearest_neighbours(
    vectors: np.ndarray, query_index: int, k: int = 3
) -> list[tuple[int, float]]:
    """Indices and scores of the `k` most similar rows to `query_index`.

    Vectors are L2-normalized in the embedding cache, so a dot product is
    cosine similarity. The query is excluded from its own results.
    """
    vectors = np.asarray(vectors)
    scores = vectors @ vectors[query_index]
    scores[query_index] = -np.inf
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


def short(text: str, n: int = 110) -> str:
    """Collapse whitespace and truncate, for printing examples in a notebook."""
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."
