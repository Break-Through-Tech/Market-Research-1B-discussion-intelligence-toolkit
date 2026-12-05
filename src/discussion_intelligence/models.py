"""Locate and verify the frozen model files chosen in issue #36.

`reports/pipeline-components.json` records, for each component, the file the
pipeline uses and its SHA-256. Stages load model files through this module, so
a file that is missing, stale, or swapped fails loudly instead of quietly
producing different results.

Model files are not in Git (they live in the team's private Drive folder; see
`reports/pipeline-components.md`). Put them at the default paths below, under
`data/local/`, or pass a path to the stage.

The `.joblib` files are pickles, which can run code when loaded: the hash
check is also what makes loading them safe.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from ._compat import ARTIFACTS_DIR

REPO_ROOT = ARTIFACTS_DIR.parent
MANIFEST_PATH = REPO_ROOT / "reports" / "pipeline-components.json"
DATA_DIR = REPO_ROOT / "data" / "local"

#: Default location of each component's model file or folder.
DEFAULT_PATHS = {
    "discourse": DATA_DIR / "discourse_transformer" / "parent_context" / "best",
    "comment_quality": DATA_DIR / "quality_scorer.joblib",
    "conversation_health": DATA_DIR / "derailment_risk.joblib",
}


class ModelFileError(RuntimeError):
    """A model file is missing or does not match the frozen manifest."""


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    """The component manifest, or an empty dict if it is not available."""
    if not MANIFEST_PATH.is_file():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def component(name: str) -> dict[str, Any]:
    return manifest().get("components", {}).get(name, {})


def expected_sha256(name: str) -> str | None:
    """The frozen hash for a component's file (a folder hash for the discourse checkpoint)."""
    entry = component(name)
    if name == "discourse":
        return entry.get("folder_sha256")
    if name == "comment_quality":
        return entry.get("scorer", {}).get("sha256")
    return entry.get("sha256")


def embedding_revision() -> str | None:
    return component("embedding").get("revision")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_folder(path: Path) -> str:
    """Hash of the sorted per-file hashes; matches notebooks/11's folder hash."""
    path = Path(path)
    hashes = {str(p.relative_to(path)): sha256_file(p) for p in sorted(path.rglob("*")) if p.is_file()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def verified_path(name: str, path: str | Path | None = None, *, verify: bool = True) -> Path:
    """Return the component's model path after checking it exists and matches its frozen hash.

    Args:
        name: Component name in the manifest: 'discourse', 'comment_quality'
            or 'conversation_health'.
        path: Override the default location.
        verify: Skip the hash check, e.g. for a model you trained yourself.
            The check is also skipped when the manifest has no hash for it.

    Raises:
        ModelFileError: the file is missing or its hash differs.
    """
    path = Path(path) if path is not None else DEFAULT_PATHS[name]
    if not path.exists():
        raise ModelFileError(
            f"No {name} model at {path}. Download it from the team Drive folder "
            "(reports/pipeline-components.md, 'Sharing the frozen files') or pass a path."
        )
    expected = expected_sha256(name) if verify else None
    if expected:
        actual = sha256_folder(path) if path.is_dir() else sha256_file(path)
        if actual != expected:
            raise ModelFileError(
                f"{path} does not match the frozen {name} model "
                f"(sha256 {actual[:12]}…, expected {expected[:12]}…). "
                "Use the shared file, or pass verify=False for a model you trained yourself."
            )
    return path


def available(name: str) -> bool:
    """Whether the component's model file is at its default path (not hash-checked)."""
    return DEFAULT_PATHS[name].exists()
