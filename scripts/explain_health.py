"""Explain a thread's conversation-health band: what drove the derailment risk.

    python scripts/explain_health.py https://news.ycombinator.com/item?id=46541892
    python scripts/explain_health.py thread.json --top 10

THREAD is a Hacker News story (URL, `hackernews:<id>` or ID) or a JSON file
holding one standardized Conversation. Prints two tables:

1. **Drivers:** each input's value, how many standard deviations it sits from
   the training average (CGA-CMV), and how much it adds to or removes from the
   log-odds of derailing. Inputs tens or hundreds of standard deviations out
   mean the model is extrapolating, not judging tone.
2. **First N comments:** the risk when only the thread's earliest N comments
   are scored. A score that climbs with N while the comments don't change in
   character points to thread size, not hostility.

Runs offline (no API calls); needs the frozen model file at
data/local/derailment_risk.joblib (see reports/pipeline-components.md).
Prints no comment text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "artifacts")]
from conversation_quality import _real_ordered  # noqa: E402
from derailment_risk import DerailmentRiskModel, _derived  # noqa: E402
from discussion_intelligence.__main__ import load_thread  # noqa: E402
from discussion_intelligence.models import verified_path  # noqa: E402

CUTOFFS = (6, 10, 20, 50, 100, 200, 500)


def drivers(model: DerailmentRiskModel, conversation) -> list[tuple[str, float, float, float]]:
    """(input, value, z-score, contribution to the log-odds of derailing), largest effect first."""
    pipeline = model.conversation_model.pipeline
    classifier = pipeline.named_steps["classifier"]
    sign = 1 if list(classifier.classes_).index("civil") == 1 else -1  # coef_ is for classes_[1]
    row = _derived(model.conversation_row(conversation))
    z = pipeline.named_steps["features"].transform(row[model.feature_columns])[0]
    effect = -sign * classifier.coef_[0] * z
    order = np.argsort(-np.abs(effect))
    names = model.feature_columns
    return [(names[i], float(row[names[i]].iloc[0]), float(z[i]), float(effect[i])) for i in order]


def first_n(model: DerailmentRiskModel, conversation) -> list[tuple[int, float, str]]:
    """Risk and band when only the earliest N comments are kept."""
    ordered = _real_ordered(conversation)
    sizes = [n for n in CUTOFFS if n < len(ordered)] + [len(ordered)]
    out = []
    for n in sizes:
        keep = {u.id for u in ordered[:n]}
        part = conversation.model_copy(update={"utterances": [u for u in conversation.utterances if u.id in keep]})
        risk = model.risk(part)
        out.append((n, risk, model.band(risk)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("thread")
    parser.add_argument("--top", type=int, default=8, help="inputs to show")
    args = parser.parse_args()

    model = DerailmentRiskModel.load(verified_path("conversation_health"))
    thread = load_thread(args.thread)
    risk = model.risk(thread)
    rows = drivers(model, thread)
    print(f"{thread.title or thread.id}")
    print(f"{len(_real_ordered(thread))} comments, {len(thread.speakers)} people | "
          f"risk {risk:.2f} ({model.band(risk)}) | inputs add {sum(r[3] for r in rows):+.2f} to the log-odds")
    print("\nWhat drove it (+ raises risk, - lowers it):")
    print(f"  {'input':<34} {'value':>9} {'SDs from training avg':>22} {'effect':>8}")
    for name, value, z, effect in rows[: args.top]:
        print(f"  {name:<34} {value:>9.3g} {z:>+22.1f} {effect:>+8.2f}")
    far = [name for name, _, z, _ in rows if abs(z) > 10]
    if far:
        print(f"\n  {len(far)} input(s) more than 10 SDs from the training data: the model is extrapolating.")
    print("\nRisk when only the first N comments are scored:")
    for n, part_risk, band in first_n(model, thread):
        print(f"  N={n:<5} risk {part_risk:.2f} ({band})")


if __name__ == "__main__":
    main()
