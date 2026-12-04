"""Train the MVP derailment-risk model and check it against the notebook.

    python scripts/train_derailment_model.py

1. Builds CGA-CMV conversation rows (final comment hidden) with out-of-fold
   reply scores, as in notebooks/10_conversation_quality_experiments.
2. Trains `DerailmentRiskModel` on the train split.
3. Sets the low/medium/high band edges at the validation tertiles.
4. Reports validation and test metrics, and the share of test conversations
   that derailed in each band.
5. Checks that scoring single conversations reproduces the batch scores.

Saves the model to data/local/derailment_risk.joblib (gitignored) and the
metrics to reports/derailment-model/summary.json (numbers only).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "artifacts"))
from conversation_quality import (  # noqa: E402
    CIVIL, DERAILED, add_reply_scores, load_examples, load_replies, paired_accuracy,
)
from derailment_risk import DEFAULT_MODEL_PATH, DerailmentRiskModel  # noqa: E402
from standardize_convokit import iter_standardized  # noqa: E402

DEFAULT_DATA = ROOT / "data/local/standardized-v1/conversations-gone-awry-cmv-corpus.jsonl"
DEFAULT_OUT = ROOT / "reports/derailment-model"
# Results of the selected model in notebooks/10, which training must reproduce.
NOTEBOOK_AUC = {"val": 0.6872, "test": 0.6690}


def metrics(frame: pd.DataFrame, risk: np.ndarray) -> dict[str, float]:
    civil = 1.0 - risk
    predicted = np.where(civil >= 0.5, CIVIL, DERAILED)
    return {
        "accuracy": accuracy_score(frame["label"], predicted),
        "macro_f1": f1_score(frame["label"], predicted, average="macro"),
        "roc_auc": roc_auc_score(frame["label"] == CIVIL, civil),
        "paired_accuracy": paired_accuracy(civil.tolist(), frame["label"].tolist(),
                                           frame["pair_id"].tolist(), frame["conversation_id"].tolist()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check-n", type=int, default=200,
                        help="validation conversations re-scored one at a time as a consistency check")
    args = parser.parse_args()

    finals, openings = load_replies(args.data)
    examples = add_reply_scores(load_examples(args.data), finals, openings)
    split = {name: examples[examples["split"] == name] for name in ("train", "val", "test")}
    print({name: len(frame) for name, frame in split.items()})

    model = DerailmentRiskModel.fit(split["train"], finals[finals["split"] == "train"])
    risk = {name: model.risks(split[name]) for name in ("val", "test")}
    model.set_bands(risk["val"])
    model.info = {"name": "derailment-risk-mvp", "trained_on": "CGA-CMV train split",
                  "trained": date.today().isoformat()}

    results = {name: metrics(split[name], risk[name]) for name in ("val", "test")}
    for name, result in results.items():
        drift = abs(result["roc_auc"] - NOTEBOOK_AUC[name])
        print(f"{name}: " + ", ".join(f"{k} {v:.4f}" for k, v in result.items())
              + f" (notebook AUC {NOTEBOOK_AUC[name]:.4f})")
        if drift > 0.005:
            sys.exit(f"{name} AUC differs from the notebook by {drift:.4f}; check the feature pipeline")

    test = split["test"].assign(band=[model.band(r) for r in risk["test"]])
    bands = (test.groupby("band")["label"].agg(n="size", derailed=lambda s: float((s == DERAILED).mean()))
             .reindex(["low", "medium", "high"]))
    print("\ntest conversations by band:\n" + bands.to_string(float_format=lambda x: f"{x:.2f}"))

    # Single-conversation scoring must match the batch path on the same rows.
    wanted = set(split["val"]["conversation_id"].head(args.check_n))
    batch = dict(zip(split["val"]["conversation_id"], risk["val"]))
    gaps = [abs(model.risk(c, exclude_final=True) - batch[c.id])
            for c in iter_standardized(args.data) if c.id in wanted]
    print(f"\nsingle vs batch scoring on {len(gaps)} val conversations: max difference {max(gaps):.2e}")
    if max(gaps) > 1e-6:
        sys.exit("single-conversation scoring does not match the batch scores")

    model.save(args.model_out)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "date": date.today().isoformat(),
        "model": "logistic regression; structural + log1p structural + reply-score summaries",
        "n": {name: len(frame) for name, frame in split.items()},
        "n_features": len(model.feature_columns),
        "metrics": results,
        "band_edges_risk": model.band_edges,
        "test_bands": {band: {"n": int(row.n), "derailed_share": round(row.derailed, 4)}
                       for band, row in bands.iterrows()},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("model saved to", args.model_out, "| summary in", args.out_dir / "summary.json")


if __name__ == "__main__":
    main()
