"""Tests for the comparison helpers extracted from notebook 06."""

from __future__ import annotations

import numpy as np
import pytest

from comparison import (
    Majority,
    balanced_lr,
    binary_cv,
    cross_validate,
    embedding_features,
    nearest_neighbours,
    short,
    summarize_runs,
    tfidf_features,
)


@pytest.fixture
def separable():
    """Two well-separated clusters, so any working model scores near 1.0."""
    rng = np.random.default_rng(0)
    a = rng.normal(-5, 0.3, size=(30, 4))
    b = rng.normal(5, 0.3, size=(30, 4))
    X = np.vstack([a, b])
    y = np.array(["a"] * 30 + ["b"] * 30)
    folds = [(np.arange(0, 60, 2), np.arange(1, 60, 2))]
    return X, y, folds


# --- Majority -------------------------------------------------------------


def test_majority_predicts_the_most_common_label():
    model = Majority().fit(None, ["x", "x", "y"])
    assert model.label == "x"
    assert list(model.predict(np.zeros((3, 2)))) == ["x", "x", "x"]


def test_majority_handles_plain_sequences_without_shape():
    model = Majority().fit(None, ["q", "q", "r"])
    assert list(model.predict(["a", "b"])) == ["q", "q"]


# --- cross_validate -------------------------------------------------------


def test_cross_validate_returns_f1_per_fold_and_oof_predictions(separable):
    X, y, folds = separable
    fold_f1, oof = cross_validate(embedding_features(X), balanced_lr, folds, y)

    assert len(fold_f1) == len(folds)
    assert all(0.0 <= score <= 1.0 for score in fold_f1)
    # Only the test indices are filled; the rest stay None.
    assert all(oof[i] is not None for i in folds[0][1])


def test_cross_validate_scores_separable_data_near_one(separable):
    X, y, folds = separable
    fold_f1, _ = cross_validate(embedding_features(X), balanced_lr, folds, y)
    assert fold_f1[0] > 0.95


def test_cross_validate_refits_a_fresh_model_per_fold(separable):
    """A leaked model would be fitted more than once; each fold must be clean."""
    X, y, folds = separable
    built = []

    def make_model():
        model = balanced_lr()
        built.append(model)
        return model

    cross_validate(embedding_features(X), make_model, folds * 3, y)
    assert len(built) == 3
    assert len({id(m) for m in built}) == 3


# --- featurizers ----------------------------------------------------------


def test_tfidf_fits_on_the_training_fold_only():
    """Test-fold vocabulary must not reach the vectorizer during fit."""
    texts = ["alpha beta"] * 4 + ["zeta omega"] * 4
    train, test = np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])
    X_train, X_test = tfidf_features(texts, min_df=1, ngram_range=(1, 1))(train, test)

    assert X_train.shape[0] == 4
    assert X_test.shape[0] == 4
    # 'zeta'/'omega' were unseen in training, so the test rows encode as empty.
    assert X_test.nnz == 0


def test_embedding_features_slices_without_refitting():
    vectors = np.arange(20, dtype=float).reshape(10, 2)
    X_train, X_test = embedding_features(vectors)(np.array([0, 1]), np.array([9]))
    assert X_train.shape == (2, 2)
    np.testing.assert_array_equal(X_test, vectors[[9]])


# --- summarize_runs -------------------------------------------------------


def test_summarize_runs_reports_every_configuration(separable):
    X, y, _ = separable
    # Pooled metrics need every row predicted, so use complementary folds.
    evens, odds = np.arange(0, 60, 2), np.arange(1, 60, 2)
    folds = [(evens, odds), (odds, evens)]
    runs = {
        "majority": (embedding_features(X), Majority),
        "logreg": (embedding_features(X), balanced_lr),
    }
    results, predictions = summarize_runs(runs, folds, y)

    assert set(results) == {"majority", "logreg"}
    assert set(predictions) == {"majority", "logreg"}
    assert set(results["logreg"]) == {"macro F1", "± std", "accuracy", "weighted F1"}
    assert results["logreg"]["macro F1"] > results["majority"]["macro F1"]


# --- binary_cv ------------------------------------------------------------


def test_binary_cv_reports_accuracy_and_auc(separable):
    X, y, folds = separable
    scores = binary_cv(X, (y == "b").astype(int), folds)

    assert set(scores) == {"accuracy", "ROC AUC", "AUC ± std"}
    assert scores["ROC AUC"] > 0.95


# --- nearest_neighbours ---------------------------------------------------


def test_nearest_neighbours_excludes_the_query():
    vectors = np.eye(4)
    assert all(i != 2 for i, _ in nearest_neighbours(vectors, 2, k=3))


def test_nearest_neighbours_ranks_by_similarity():
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    (first, _), (second, _) = nearest_neighbours(vectors, 0, k=2)
    assert (first, second) == (1, 2)


# --- short ----------------------------------------------------------------


def test_short_collapses_whitespace_and_truncates():
    assert short("a\n\n  b") == "a b"
    assert short("x" * 200, n=10) == "x" * 10 + "..."
    assert short("exact", n=5) == "exact"


def test_summarize_runs_rejects_folds_that_miss_rows(separable):
    """An incomplete split would otherwise fail obscurely inside the metrics."""
    X, y, folds = separable
    runs = {"logreg": (embedding_features(X), balanced_lr)}
    with pytest.raises(ValueError, match="cover every index"):
        summarize_runs(runs, folds, y)
