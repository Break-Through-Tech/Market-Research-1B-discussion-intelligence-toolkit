"""Locate and verify the frozen model files chosen in issue #36.

`reports/pipeline-components.json` records, for each component, the file the
pipeline uses and its SHA-256. Stages load model files through this module, so
a file that is missing, stale, or swapped fails loudly instead of quietly
producing different results.

Model files are not in Git (they live in the team's private Drive folder; see
`reports/pipeline-components.md`). Put them under the models folder, or pass a
path to the stage. The models folder is, in order: the
DISCUSSION_INTELLIGENCE_MODELS environment variable (or `--models` on the
command line); `data/local/` in a repository checkout; `./data/local` otherwise.

The manifest ships inside the installed package, so an installed copy checks
hashes too; in a checkout, `reports/pipeline-components.json` is used.

The `.joblib` files are pickles, which can run code when loaded: the hash
check is also what makes loading them safe.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

from ._compat import ARTIFACTS_DIR

REPO_ROOT = ARTIFACTS_DIR.parent
IN_CHECKOUT = (REPO_ROOT / "pyproject.toml").is_file()
#: The manifest: the checkout's copy when developing, else the one shipped in the wheel.
MANIFEST_CANDIDATES = (
    REPO_ROOT / "reports" / "pipeline-components.json",
    Path(__file__).resolve().parent / "pipeline-components.json",
)
MODELS_ENV = "DISCUSSION_INTELLIGENCE_MODELS"

#: Location of each component's model file or folder, relative to the models folder.
MODEL_FILES = {
    "discourse": Path("discourse_transformer") / "parent_context" / "best",
    "comment_quality": Path("quality_scorer.joblib"),
    "conversation_health": Path("derailment_risk.joblib"),
}


def models_dir() -> Path:
    """Folder holding the model files (see the module docstring for the order)."""
    if os.environ.get(MODELS_ENV):
        return Path(os.environ[MODELS_ENV]).expanduser()
    return REPO_ROOT / "data" / "local" if IN_CHECKOUT else Path.cwd() / "data" / "local"


def default_path(name: str) -> Path:
    """Where a component's model file is looked for when no path is passed."""
    return models_dir() / MODEL_FILES[name]


class ModelFileError(RuntimeError):
    """A model file is missing or does not match the frozen manifest."""


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    """The component manifest, or an empty dict if it is not available."""
    for path in MANIFEST_CANDIDATES:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    warnings.warn(
        "reports/pipeline-components.json not found: model hashes, the scikit-learn version "
        "and the embedding revision will NOT be checked. Reinstall the package or run from a checkout.",
        stacklevel=2,
    )
    return {}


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


#: Components stored as scikit-learn pickles, which load reliably only under the version that saved them.
PICKLED = {"comment_quality", "conversation_health"}


def required_sklearn() -> str | None:
    """The scikit-learn version the frozen `.joblib` files were saved with."""
    return manifest().get("environment", {}).get("scikit-learn")


def check_sklearn_version(name: str) -> None:
    """Raise ModelFileError if a pickled component would load under a different scikit-learn."""
    required = required_sklearn()
    if name not in PICKLED or not required:
        return
    import sklearn

    if sklearn.__version__ != required:
        raise ModelFileError(
            f"The {name} model was saved with scikit-learn {required}, but {sklearn.__version__} is "
            f"installed; pickled models can fail or behave differently across versions. "
            f"Install that version: pip install scikit-learn=={required} (then restart the Python session), "
            f"or with uvx add --with scikit-learn=={required}."
        )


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
    path = Path(path) if path is not None else default_path(name)
    if not path.exists():
        raise ModelFileError(
            f"No {name} model at {path}. Download it from the team Drive folder "
            f"(reports/pipeline-components.md, 'Sharing the frozen files') into {models_dir()}, "
            f"set {MODELS_ENV} to the folder holding them, or pass a path."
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
    if verify:
        check_sklearn_version(name)
    return path


def available(name: str) -> bool:
    """Whether the component's model file is at its default path (not hash-checked)."""
    return default_path(name).exists()
