"""The canonical conversation types, re-exported as the package's public schema.

The definitions live in `artifacts/schema.py` (written by the challenge advisor).
This module re-exports them so that package users have one obvious import:

    from discussion_intelligence.schema import Conversation, Utterance, Speaker

Nothing is redefined here. Re-exporting rather than copying keeps a single
source of truth while `artifacts/` is still the home of the implementation.
"""

from __future__ import annotations

from ._compat import ensure_artifacts_importable

ensure_artifacts_importable()

from schema import (  # noqa: E402  (import must follow the sys.path setup)
    SCHEMA_VERSION,
    Conversation,
    Speaker,
    Utterance,
)

__all__ = ["SCHEMA_VERSION", "Conversation", "Speaker", "Utterance"]
