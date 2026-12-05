"""End-to-end validation of analyze() on real threads (issue #40).

    ANTHROPIC_API_KEY=... python scripts/validate_pipeline.py            # run or resume
    python scripts/validate_pipeline.py --summarize                     # rebuild the summary only

Threads are frozen in reports/validation/threads.json: 10 Hacker News stories
(medium and long; the target-like source) and 10 Coarse Discourse Reddit threads
(sampled with seed 0, excluding the 3 used while building synthesis).

For each thread the full pipeline runs once and the script records, with no
comment text: stages run and skipped, run time, API tokens and cost, themes,
claims, citations (and how many retrieval added), grounding problems, and the
health band with a flag when the thread is far longer than the health model's
training data. Reports and per-thread records go to data/local/validation/
(gitignored: reports quote comments); a resumed run skips finished threads.

Outputs:
  reports/validation/summary.json      aggregate numbers (committed; no text)
  data/local/validation/review_reports.csv, review_claims.csv
                                       sheets for two people to review 10 reports
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "artifacts")]
from discussion_intelligence import analyze, check_grounding, to_markdown  # noqa: E402
from discussion_intelligence.schema import Conversation  # noqa: E402

THREADS = ROOT / "reports/validation/threads.json"
OUT = ROOT / "reports/validation/summary.json"
LOCAL = ROOT / "data/local/validation"
CORPUS = ROOT / "data/local/standardized-v1/reddit-coarse-discourse-corpus.jsonl"
PRICE = {"input": 4e-6, "output": 20e-6}  # Opus 5.5 list price per token
HEALTH_TRAINING_MAX = 40  # comments; CGA-CMV conversations have a median of 6
SYNTHESIS_DEV_THREADS = {"t3_26vxej", "t3_29477p", "t3_29qks3"}


def choose_reddit(n: int = 10, min_comments: int = 25, seed: int = 0) -> list[str]:
    """Coarse Discourse threads with enough comments, sampled reproducibly."""
    from standardize_convokit import iter_standardized

    ids = sorted(c.id for c in iter_standardized(CORPUS)
                 if sum(not u.is_deleted for u in c.utterances) >= min_comments
                 and c.source_id not in SYNTHESIS_DEV_THREADS)
    return sorted(random.Random(seed).sample(ids, n))


def load(ref: str) -> Conversation:
    if ref.startswith("hackernews:"):
        from hackernews import HackerNewsConfig, HackerNewsConnector

        return HackerNewsConnector(HackerNewsConfig(cache_dir=ROOT / "data/local/hackernews")).fetch_conversation(ref)
    from standardize_convokit import iter_standardized

    for conversation in iter_standardized(CORPUS):
        if conversation.id == ref:
            return conversation
    raise KeyError(ref)


def slug(ref: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", ref)


def run_one(ref: str) -> dict:
    thread = load(ref)
    start = time.time()
    report = analyze(thread)
    seconds = time.time() - start
    folder = LOCAL / slug(ref)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(to_markdown(report), encoding="utf-8")
    (folder / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    tokens = {"input": 0, "output": 0}
    for key in ("synthesis", "retrieval"):
        info = thread.metadata.get(key, {})
        tokens["input"] += info.get("input_tokens", 0)
        tokens["output"] += info.get("output_tokens", 0)
    n_comments = sum(not u.is_deleted for u in thread.utterances)
    citations = [c for t in report.themes for c in t.citations()]
    record = {
        "thread": ref,
        "source": thread.source,
        "n_comments": n_comments,
        "n_people": report.conversation.n_speakers,
        "seconds": round(seconds, 1),
        "input_tokens": tokens["input"],
        "output_tokens": tokens["output"],
        "cost_usd": round(tokens["input"] * PRICE["input"] + tokens["output"] * PRICE["output"], 4),
        "stages_run": report.run.stages_run,
        "stages_skipped": list(report.run.stages_skipped),
        "n_clustered": report.n_clustered_comments,
        "n_themes": len(report.themes),
        "themes_skipped": len(thread.metadata.get("synthesis", {}).get("skipped_themes", [])),
        "n_claims": sum(len(t.claims) for t in report.themes),
        "n_citations": len(citations),
        "citations_added_by_retrieval": thread.metadata.get("retrieval", {}).get("added", 0),
        "comments_shown_to_synthesis": sum(min(len(t.comment_ids), 10) for t in report.themes),
        "grounding_problems": len(check_grounding(report, thread)),
        "health_band": report.health.band if report.health else None,
        "health_risk": round(report.health.risk, 3) if report.health else None,
        "health_out_of_range": n_comments > HEALTH_TRAINING_MAX,
    }
    (folder / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def summarize(records: list[dict], review: list[str]) -> dict:
    def stats(rows):
        if not rows:
            return {}
        def mean(key):
            return round(sum(r[key] for r in rows) / len(rows), 2)
        return {
            "threads": len(rows),
            "mean_comments": mean("n_comments"),
            "mean_seconds": mean("seconds"),
            "mean_cost_usd": round(sum(r["cost_usd"] for r in rows) / len(rows), 3),
            "mean_themes": mean("n_themes"),
            "mean_claims": mean("n_claims"),
            "mean_citations": mean("n_citations"),
            "citations_added_by_retrieval": sum(r["citations_added_by_retrieval"] for r in rows),
            "share_of_clustered_comments_shown_to_synthesis":
                round(sum(r["comments_shown_to_synthesis"] for r in rows) / max(sum(r["n_clustered"] for r in rows), 1), 3),
            "themes_skipped": sum(r["themes_skipped"] for r in rows),
            "threads_with_grounding_problems": sum(r["grounding_problems"] > 0 for r in rows),
            "threads_with_stages_skipped": sum(bool(r["stages_skipped"]) for r in rows),
            "health_bands": {b: sum(r["health_band"] == b for r in rows) for b in ("low", "medium", "high")},
            "health_out_of_range": sum(r["health_out_of_range"] for r in rows),
        }

    return {
        "date": date.today().isoformat(),
        "all": stats(records),
        "hackernews": stats([r for r in records if r["source"] == "hackernews"]),
        "reddit": stats([r for r in records if r["source"] == "reddit"]),
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 2),
        "discourse_added_after_run": sum(bool(r.get("discourse_added_after_run")) for r in records),
        "review_threads": review,
        "per_thread": [{k: r[k] for k in ("thread", "n_comments", "n_themes", "n_claims", "n_citations",
                                          "grounding_problems", "health_band", "health_out_of_range",
                                          "seconds", "cost_usd")} for r in records],
    }


def review_sheets(review: list[str]) -> None:
    """One row per report and one per claim, for two reviewers to fill in."""
    from discussion_intelligence.report import Report

    reports, claims = [], []
    for ref in review:
        folder = LOCAL / slug(ref)
        report = Report.model_validate_json((folder / "report.json").read_text())
        reports.append({"thread": ref, "report": str((folder / "report.md").relative_to(ROOT)),
                        "n_themes": len(report.themes), "health_band": report.health.band if report.health else "",
                        "themes_coherent (1-5)": "", "major_point_missing (describe or 'none')": "",
                        "health_band_plausible (y/n)": "", "notes": ""})
        for theme in report.themes:
            for n, claim in enumerate(theme.claims, start=1):
                claims.append({"thread": ref, "theme": theme.label, "claim_no": n, "claim": claim.text,
                               "n_citations": len(claim.citations),
                               "supported_by_its_quotes (y/partly/n)": "", "among_strongest (y/n)": "",
                               "notes": ""})
    for name, rows in (("review_reports.csv", reports), ("review_claims.csv", claims)):
        with (LOCAL / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summarize", action="store_true", help="only rebuild the summary from saved records")
    args = parser.parse_args()

    if not THREADS.exists():
        raise SystemExit(f"{THREADS} is missing")
    spec = json.loads(THREADS.read_text())
    if not spec.get("reddit"):
        spec["reddit"] = choose_reddit()
        THREADS.write_text(json.dumps(spec, indent=2) + "\n")
    refs = spec["hackernews"] + spec["reddit"]
    review = spec["hackernews"][:5] + spec["reddit"][:5]

    records = []
    for n, ref in enumerate(refs, start=1):
        saved = LOCAL / slug(ref) / "record.json"
        if saved.exists():
            records.append(json.loads(saved.read_text()))
            continue
        if args.summarize:
            continue
        record = run_one(ref)
        records.append(record)
        if record["stages_skipped"]:
            print(f"stopping: stages skipped on {ref}: {record['stages_skipped']}")
            break
        print(f"[{n}/{len(refs)}] {ref}: {record['n_comments']} comments, {record['n_themes']} themes, "
              f"{record['n_claims']} claims, health {record['health_band']}, {record['seconds']}s, "
              f"${record['cost_usd']}", flush=True)

    summary = summarize(records, review)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    if all((LOCAL / slug(ref) / "report.json").exists() for ref in review):
        review_sheets(review)
    print(json.dumps({k: summary[k] for k in ("hackernews", "reddit", "total_cost_usd")}, indent=2))


if __name__ == "__main__":
    main()
