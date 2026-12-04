"""Command-line entry point: `python -m discussion_intelligence`.

Named in the README's setup section, so the command must work once the package
exists. Today it reports what the installed pipeline can and cannot do, which
is the honest answer while retrieval (Task #6) and synthesis (Task #7) are
still unbuilt.

Analyzing a thread from the command line needs a connector to turn a raw source
into a Conversation; wiring that up belongs with Task #8's end-to-end
validation. Until then, use the library entry point:

    from discussion_intelligence import analyze
    report = analyze(thread)
"""

from __future__ import annotations

import sys

from . import __version__
from .pipeline import default_stages, missing_models
from .stages.base import StageNotImplementedError


def main(argv: list[str] | None = None) -> int:
    """Print the package's status. Returns a process exit code."""
    argv = sys.argv[1:] if argv is None else argv

    if argv and argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0

    print(f"discussion-intelligence {__version__}")
    print()
    print("Pipeline stages in the default configuration:")

    for stage in default_stages():
        try:
            # Placeholder stages announce themselves by raising on an empty run.
            stage.run(None)  # type: ignore[arg-type]
            status = "ready"
        except StageNotImplementedError as exc:
            status = f"NOT BUILT - {exc}"
        except Exception:
            # Any other failure means the stage is implemented; it simply
            # rejected the empty input, which is the correct behaviour.
            status = "ready"
        print(f"  {stage.name:<12} {status}")

    missing = missing_models()
    if missing:
        print()
        print("Left out because their model file is missing (see reports/pipeline-components.md):")
        for name, path in missing.items():
            print(f"  {name:<12} {path}")
    print()
    print("Analyze a thread from Python:")
    print("    from discussion_intelligence import analyze")
    print("    report = analyze(thread)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
