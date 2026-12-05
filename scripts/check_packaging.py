"""Check that the package works when installed, not just from a checkout.

    python scripts/check_packaging.py                 # build, install, run (offline)
    python scripts/check_packaging.py --models data/local

Builds the wheel with `uv build`, installs it into a fresh virtual environment
in a temporary folder, and from a folder outside the repository:

1. imports the package and checks the component manifest shipped with it;
2. runs the `discussion-intelligence` command (status);
3. analyzes a small made-up thread with `--no-llm` and checks that report.md
   and report.json are written.

With `--models DIR` the installed copy is pointed at a folder of model files,
so the discourse, quality and health stages run too and their hashes and the
scikit-learn version are checked. Needs `uv`; makes no API calls.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "artifacts")]

THREAD = [  # (speaker, text, reply_to index); made up, no real comments
    ("op", "We are choosing a note-taking app for a team of twelve. What do you use and why?", None),
    ("a", "We moved to a plain markdown folder in git. Search is fast and nothing is locked in.", 0),
    ("b", "Markdown in git works until non-developers join, then the merge conflicts start.", 1),
    ("c", "Price matters for us: per-seat pricing doubled our bill when the team grew last year.", 0),
    ("d", "Offline support was the deciding factor, since half the team travels without good wifi.", 0),
    ("a", "Fair point on conflicts. We added a simple web editor so nobody touches git directly.", 2),
    ("e", "Whatever you choose, check the export format first so you can leave later without pain.", 0),
]


def thread_json() -> str:
    from discussion_intelligence.schema import Conversation, Speaker, Utterance

    ids = [f"check:c{n}" for n in range(len(THREAD))]
    depth: list[int] = []
    utterances = []
    for n, (who, text, parent) in enumerate(THREAD):
        depth.append(0 if parent is None else depth[parent] + 1)
        utterances.append(Utterance(
            id=ids[n], source_id=str(n), conversation_id="check:thread",
            parent_id=ids[parent] if parent is not None else None,
            speaker_id=f"check:{who}", text=text, created_at=None, depth=depth[n]))
    speakers = {f"check:{w}": Speaker(id=f"check:{w}", handle=w, source="check") for w, _, _ in THREAD}
    conversation = Conversation(id="check:thread", source_id="thread", source="check", created_at=None,
                                title="Packaging check thread", utterances=utterances, speakers=speakers)
    return conversation.model_dump_json()


def run(cmd: list[str], cwd: Path, env: dict | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(cmd)}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, help="folder of model files to point the installed copy at")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="di-packaging-") as tmp:
        tmp = Path(tmp)
        run(["uv", "build", "--wheel", "--out-dir", str(tmp / "dist")], cwd=ROOT)
        wheel = next((tmp / "dist").glob("*.whl"))
        run(["uv", "venv", "-q", "-p", f"{sys.version_info.major}.{sys.version_info.minor}", str(tmp / "venv")], cwd=tmp)
        python = tmp / "venv" / "bin" / "python"
        run(["uv", "pip", "install", "-q", "-p", str(python), str(wheel)], cwd=tmp)
        print(f"installed {wheel.name}")

        work = tmp / "elsewhere"
        work.mkdir()
        check = run([str(python), "-c", (
            "import json, discussion_intelligence as d, discussion_intelligence.models as m;"
            "print(json.dumps({'file': d.__file__, 'manifest': bool(m.manifest()),"
            " 'revision': m.embedding_revision()}))")], cwd=work)
        info = json.loads(check.strip().splitlines()[-1])
        assert "site-packages" in info["file"], f"imported from the checkout, not the wheel: {info['file']}"
        assert info["manifest"], "the component manifest is not in the installed package"
        assert info["revision"], "the embedding revision is not pinned in the installed package"
        print("import ok; manifest shipped; embedding revision pinned")

        models = ["--models", str(args.models.resolve())] if args.models else []
        command = str(tmp / "venv" / "bin" / "discussion-intelligence")
        print(run([command, *models], cwd=work).rstrip())

        (work / "thread.json").write_text(thread_json(), encoding="utf-8")
        out = run([command, "thread.json", "--no-llm",
                   "--out", "report", *models], cwd=work)
        print(out.rstrip().splitlines()[0])
        report = json.loads((work / "report" / "report.json").read_text())
        assert (work / "report" / "report.md").is_file(), "report.md not written"
        print(f"report written; stages run: {report['run']['stages_run']}")
        if args.models:
            missing = {"discourse", "quality", "health"} - set(report["run"]["stages_run"])
            assert not missing, f"stages left out with --models: {missing}"
    print("packaging check passed")


if __name__ == "__main__":
    main()
