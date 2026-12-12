"""Command-line entry point: `discussion-intelligence` (or `python -m discussion_intelligence`).

    discussion-intelligence https://news.ycombinator.com/item?id=8863
    discussion-intelligence thread.json --out my-report/
    discussion-intelligence                  # what the installed pipeline can run
    discussion-intelligence thread.json --models ~/di-models

Without installing (uv):

    uvx --from git+https://github.com/Break-Through-Tech/Market-Research-1B-discussion-intelligence-toolkit discussion-intelligence <thread>

THREAD is a Hacker News story (URL, `hackernews:<id>` or ID) or a JSON file
holding one standardized Conversation. The command writes `report.md` (to read),
`report.html` (the same with charts; open it in a browser) and `report.json`
(the full Report) to `--out`, by default
`data/local/reports/<thread>/`, which Git ignores: reports quote comments.

Model files are read from `--models DIR`, else the DISCUSSION_INTELLIGENCE_MODELS
environment variable, else `data/local/` (see reports/pipeline-components.md).

Synthesis and retrieval call Claude (`ant auth login`, or set
ANTHROPIC_API_KEY); `--no-llm` leaves them out. Without API access they are
skipped and the report says so.

From Python:

    from discussion_intelligence import analyze, to_markdown
    report = analyze(thread)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from . import __version__
from .pipeline import default_stages, missing_models
from .stages.base import StageNotImplementedError

LLM_STAGES = {"synthesis", "retrieval"}
DEFAULT_OUT = Path("data/local/reports")


def status() -> int:
    """Print what the installed pipeline can run."""
    from .models import manifest, models_dir

    print(f"discussion-intelligence {__version__}")
    print(f"models folder: {models_dir()}")
    if not manifest():
        print("WARNING: component manifest not found; model files will not be hash-checked.")
    print()
    print("Pipeline stages in the default configuration:")
    for stage in default_stages():
        try:
            stage.run(None)  # type: ignore[arg-type]
            state = "ready"
        except StageNotImplementedError as exc:
            state = f"NOT BUILT - {exc}"
        except Exception:
            state = "ready"  # implemented; it just rejected the empty input
        note = " (calls Claude)" if stage.name in LLM_STAGES else ""
        print(f"  {stage.name:<12} {state}{note}")
    missing = missing_models()
    if missing:
        print()
        print("Left out because their model file is missing (see reports/pipeline-components.md;"
              " point --models or DISCUSSION_INTELLIGENCE_MODELS at the folder holding them):")
        for name, path in missing.items():
            print(f"  {name:<12} {path}")
    print()
    print("Analyze a thread: discussion-intelligence <Hacker News URL | thread.json> [--models DIR]")
    return 0


def load_thread(source: str):
    """A Conversation from a JSON file or a Hacker News story reference."""
    from .schema import Conversation

    path = Path(source)
    if path.suffix == ".json" and path.exists():
        return Conversation.model_validate_json(path.read_text(encoding="utf-8"))
    from ._compat import ensure_artifacts_importable

    ensure_artifacts_importable()
    from hackernews import HackerNewsConfig, HackerNewsConnector

    return HackerNewsConnector(HackerNewsConfig(cache_dir=Path("data/local/hackernews"))).fetch_conversation(source)


def run(source: str, out: Path | None, no_llm: bool) -> int:
    from .pipeline import analyze
    from .render import to_markdown
    from .render_html import to_html

    thread = load_thread(source)
    stages = [s for s in default_stages() if not (no_llm and s.name in LLM_STAGES)]
    print(f"Analyzing {thread.title or thread.id!r}: {len(thread)} comments, stages {[s.name for s in stages]}")
    report = analyze(thread, stages=stages)
    if no_llm:
        report.limitations.insert(0, "Synthesis and retrieval were left out (--no-llm), so there are no themes.")
    out = out or DEFAULT_OUT / re.sub(r"[^A-Za-z0-9_.-]+", "-", thread.id)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(to_markdown(report), encoding="utf-8")
    (out / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (out / "report.html").write_text(to_html(report, thread), encoding="utf-8")
    print(f"{len(report.themes)} themes, {sum(len(t.claims) for t in report.themes)} claims"
          + (f", health {report.health.band}" if report.health else ""))
    for name, reason in report.run.stages_skipped.items():
        print(f"  skipped {name}: {reason}")
    print(f"Wrote {out / 'report.md'}, report.json and report.html")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Analyze a thread, or print the pipeline's status. Returns a process exit code."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    parser = argparse.ArgumentParser(prog="discussion-intelligence", add_help=False)
    parser.add_argument("thread", nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--models", type=Path, help="folder holding the model files")
    args = parser.parse_args(argv)
    if args.models is not None:
        from .models import MODELS_ENV

        os.environ[MODELS_ENV] = str(args.models.expanduser().resolve())
    if args.thread is None:
        return status()
    return run(args.thread, args.out, args.no_llm)


def cli() -> None:
    """Console-script entry point (`discussion-intelligence`)."""
    raise SystemExit(main())


if __name__ == "__main__":
    cli()
