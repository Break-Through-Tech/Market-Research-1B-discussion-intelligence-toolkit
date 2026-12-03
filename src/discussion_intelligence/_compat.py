"""Temporary bridge to the flat `artifacts/` modules.

WHY THIS EXISTS
---------------
`artifacts/` is not a package: it has no `__init__.py`, and its modules import
each other by bare name (`from schema import Conversation`). That is the
repository's documented "artifacts-on-PYTHONPATH" convention, and every
notebook, test, and open pull request relies on it.

Physically moving those files into this package would mean rewriting ~20
intra-module imports and would conflict with every open PR that touches
`artifacts/` — at the time of writing, PR #31 (quality rubric) and PR #32
(baseline experiments). So this package wraps `artifacts/` instead of
relocating it, and `ensure_artifacts_importable()` puts that directory on
`sys.path` so the bare imports keep resolving.

MIGRATION PATH
--------------
Once PRs #31 and #32 are merged, the modules can move into this package for
real and this file can be deleted:

  1. `git mv artifacts/*.py src/discussion_intelligence/components/`
  2. Rewrite bare imports to relative ones (`from .schema import Conversation`)
  3. Update `tests/` imports
  4. Delete this module and the `ensure_artifacts_importable()` calls

Deliberately doing the non-breaking half first: the package, the stage
contract, and `analyze()` are what Tasks #6, #7, and #8 need in order to start.
Relocating files is cleanup that can happen safely afterwards.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Two layouts to support:
#   repo checkout   src/discussion_intelligence/_compat.py -> <repo>/artifacts
#   installed wheel site-packages/discussion_intelligence/ -> site-packages/artifacts
_HERE = Path(__file__).resolve()
_CANDIDATES = (
    _HERE.parents[2] / "artifacts",   # repo checkout
    _HERE.parents[1] / "artifacts",   # installed alongside the package
)
ARTIFACTS_DIR = next((p for p in _CANDIDATES if p.is_dir()), _CANDIDATES[0])

_added = False


def ensure_artifacts_importable() -> Path:
    """Put `artifacts/` on `sys.path` once, so its bare imports resolve.

    Idempotent and safe to call from any stage's constructor.

    Returns:
        The artifacts directory that was added.

    Raises:
        RuntimeError: if the directory is missing, which means this package was
            installed away from the repository it wraps.
    """
    global _added
    if not _added:
        if not ARTIFACTS_DIR.is_dir():
            looked = ", ".join(str(p) for p in _CANDIDATES)
            raise RuntimeError(
                "Could not find the artifacts/ modules this package wraps. "
                f"Looked in: {looked}."
            )
        path = str(ARTIFACTS_DIR)
        if path not in sys.path:
            sys.path.insert(0, path)
        _added = True
    return ARTIFACTS_DIR
