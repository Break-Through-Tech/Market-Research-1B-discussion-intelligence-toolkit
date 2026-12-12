"""Derailment risk for one conversation: the MVP conversation-health signal.

The model is the one selected in `notebooks/10_conversation_quality_experiments`
(issue #30): logistic regression on structural features, their `log1p` copies
and summaries of a reply civility model's scores. It was trained on CGA-CMV
(r/changemyview) only.

    model = DerailmentRiskModel.load()
    model.annotate(conversation)
    conversation.metadata["derailment_risk"]  # {"risk": 0.62, "band": "high", ...}

`risk` is the probability that the conversation derails (1 - P(civil)). On
CGA-CMV it is only moderately accurate (test ROC AUC about 0.67), and its
timing and reply-tree features may not carry over to other platforms, so the
report should show the `band` (or counts across threads), not the raw number.

By default the model reads every comment in the thread. Trained on CGA-CMV,
it saw everything but the final comment, so `exclude_final=True` reproduces
the training setup for evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from conversation_quality import (
    RICH_REPLY_COLUMNS,
    SKEWED_STRUCTURAL,
    QualityModel,
    _real_ordered,
    add_log_structural_features,
    add_reply_summary_features,
    feature_model,
    structural_columns,
    text_model,
)
from schema import Conversation, Utterance
from structural_features import conversation_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "local" / "derailment_risk.joblib"
METADATA_KEY = "derailment_risk"
BANDS = ("low", "medium", "high")
_NON_FEATURES = ("conversation_id", "source_id")

# Plain names for the conversation model's inputs (log-scaled twins share a name).
INPUT_LABELS = {
    "n_utterances": "Number of comments", "n_speakers": "Number of people",
    "max_depth": "Longest reply chain", "mean_depth": "Average reply depth",
    "max_branching": "Most replies to one comment", "max_width": "Most comments at one reply level",
    "depth_ratio": "Depth relative to size", "duration_seconds": "How long the thread ran",
    "median_reply_gap": "Typical time between replies", "mean_reply_gap": "Average time between replies",
    "min_reply_gap": "Shortest time between replies", "max_reply_gap": "Longest time between replies",
    "time_to_first_reply": "Time to the first reply", "gap_acceleration": "Replies speeding up",
    "growth_rate_per_hour": "Comments per hour", "top_speaker_share": "Share from the most active person",
    "top_two_speaker_share": "Share from the two most active people", "self_reply_count": "Replies to oneself",
    "utterances_per_speaker": "Comments per person", "reply_min_civil": "Least civil reply",
    "reply_mean_civil": "Average reply civility", "reply_last_civil": "Civility of the latest reply",
    "reply_last_minus_min": "Latest reply vs. least civil", "reply_last_minus_mean": "Latest reply vs. average",
    "reply_mean_minus_min": "Average vs. least civil reply", "reply_last_is_min": "Latest reply is the least civil",
}


class DerailmentRiskModel:
    """Reply civility model + conversation model + risk bands, saved as one file."""

    def __init__(
        self,
        reply_model: QualityModel,
        conversation_model: QualityModel,
        feature_columns: list[str],
        band_edges: tuple[float, float] = (1 / 3, 2 / 3),
        info: dict[str, Any] | None = None,
    ) -> None:
        self.reply_model = reply_model
        self.conversation_model = conversation_model
        self.feature_columns = feature_columns
        self.band_edges = band_edges
        self.info = info or {}

    # -- training ---------------------------------------------------------

    @classmethod
    def fit(cls, train_examples: pd.DataFrame, train_finals: pd.DataFrame) -> "DerailmentRiskModel":
        """Train on CGA-CMV training conversations.

        `train_examples` come from `load_examples` + `add_reply_scores`, whose
        reply scores are out-of-fold. The reply model kept for scoring new
        conversations is fit on all training final replies, which is the same
        model `add_reply_scores` uses for val/test.
        """
        reply_model = text_model().fit(train_finals["text"], train_finals["label"])
        structural = structural_columns(train_examples, include_votes=False)
        features = _derived(train_examples)
        log_columns = [f"log1p_{c}" for c in SKEWED_STRUCTURAL if f"log1p_{c}" in features]
        columns = [*structural, *log_columns, *RICH_REPLY_COLUMNS]
        conversation_model = feature_model(columns).fit(features, features["label"])
        return cls(reply_model, conversation_model, columns)

    def set_bands(self, risks: Any) -> "DerailmentRiskModel":
        """Band edges at the tertiles of `risks` (use validation risks)."""
        low, high = np.quantile(np.asarray(risks, dtype=float), [1 / 3, 2 / 3])
        self.band_edges = (float(low), float(high))
        return self

    # -- scoring ----------------------------------------------------------

    def risks(self, examples: pd.DataFrame) -> np.ndarray:
        """Risk for rows built like `load_examples` + `add_reply_scores`."""
        civil = self.conversation_model.quality_scores(_derived(examples))
        return 1.0 - np.asarray(civil, dtype=float)

    def conversation_row(self, conversation: Conversation, exclude_final: bool = False) -> pd.DataFrame:
        """One feature row for `conversation`, built the same way as the training rows."""
        utterances = _real_ordered(conversation)
        if exclude_final:
            utterances = utterances[:-1]
        row: dict[str, Any] = {
            k: v
            for k, v in conversation_features(conversation, first_n=len(utterances)).items()
            if k not in _NON_FEATURES
        }
        row.update(self._reply_summary(utterances))
        frame = pd.DataFrame([row])
        for column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame

    def risk(self, conversation: Conversation, exclude_final: bool = False) -> float:
        return float(self.risks(self.conversation_row(conversation, exclude_final))[0])

    def band(self, risk: float) -> str:
        low, high = self.band_edges
        return BANDS[0] if risk < low else BANDS[1] if risk < high else BANDS[2]

    def drivers(self, conversation: Conversation, exclude_final: bool = False) -> list[dict[str, Any]]:
        """What pushed the risk up or down, largest effect first.

        One entry per input: `effect` is its contribution to the log-odds of
        derailing (positive raises the risk), `z` how many standard deviations
        the thread's value sits from the training average. An input and its
        log-scaled twin (`max_depth`, `log1p_max_depth`) count as one, with
        their effects added and the larger |z| kept.
        """
        pipeline = self.conversation_model.pipeline
        classifier = pipeline.named_steps["classifier"]
        sign = 1 if list(classifier.classes_).index("civil") == 1 else -1  # coef_ is for classes_[1]
        row = _derived(self.conversation_row(conversation, exclude_final))
        z = pipeline.named_steps["features"].transform(row[self.feature_columns])[0]
        effect = -sign * classifier.coef_[0] * z
        merged: dict[str, dict[str, Any]] = {}
        for name, zi, ei in zip(self.feature_columns, z, effect):
            base = name.removeprefix("log1p_")
            entry = merged.setdefault(base, {"input": base, "label": INPUT_LABELS.get(base, base.replace("_", " ")),
                                             "effect": 0.0, "z": 0.0})
            entry["effect"] += float(ei)
            if abs(zi) > abs(entry["z"]):
                entry["z"] = float(zi)
        return sorted(merged.values(), key=lambda e: -abs(e["effect"]))

    def annotate(self, conversation: Conversation, exclude_final: bool = False, top: int = 6) -> Conversation:
        """Write risk, band, model info and the top drivers to `conversation.metadata[METADATA_KEY]`."""
        risk = self.risk(conversation, exclude_final)
        drivers = self.drivers(conversation, exclude_final)
        conversation.metadata[METADATA_KEY] = {
            "risk": round(risk, 4),
            "band": self.band(risk),
            "band_edges": [round(e, 4) for e in self.band_edges],
            "model": self.info.get("name", "derailment-risk"),
            "trained_on": self.info.get("trained_on", "CGA-CMV"),
            "drivers": [{**d, "effect": round(d["effect"], 3), "z": round(d["z"], 2)} for d in drivers[:top]],
            "other_effect": round(sum(d["effect"] for d in drivers[top:]), 3),
        }
        return conversation

    def _reply_summary(self, utterances: list[Utterance]) -> dict[str, float]:
        # Same replies as load_replies' openings: deleted or empty ones carry no text.
        # text_clean is optional in the schema; fall back to the raw text.
        texts = [t for u in utterances if not u.is_deleted and (t := (u.text_clean or u.text or "")).strip()]
        if not texts:
            return {"reply_min_civil": np.nan, "reply_mean_civil": np.nan, "reply_last_civil": np.nan}
        scores = self.reply_model.quality_scores(texts)
        return {
            "reply_min_civil": float(np.min(scores)),
            "reply_mean_civil": float(np.mean(scores)),
            "reply_last_civil": float(scores[-1]),
        }

    # -- persistence ------------------------------------------------------

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "DerailmentRiskModel":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not hold a {cls.__name__}")
        return model


def _derived(examples: pd.DataFrame) -> pd.DataFrame:
    return add_log_structural_features(add_reply_summary_features(examples))


__all__ = ["BANDS", "DEFAULT_MODEL_PATH", "METADATA_KEY", "DerailmentRiskModel"]
