"""Hacker News connector: a story and its full comment tree as a Conversation.

Uses the public Algolia HN API (no key), which returns a whole thread in one
request: https://hn.algolia.com/api/v1/items/<id>

    connector = HackerNewsConnector(HackerNewsConfig(cache_dir="data/local/hackernews"))
    thread = connector.fetch_conversation("https://news.ycombinator.com/item?id=8863")

`fetch_conversation` accepts a story URL, `hackernews:<id>` or a bare ID; a
comment's ID fetches the story it belongs to. With `cache_dir` set, the raw
JSON is saved there and reused, so a validation run can be repeated offline.

Normalization:
  * HN comment text is HTML. `text` keeps it; `text_clean` is plain text
    (paragraphs as blank lines, links as their URL, entities decoded), which is
    what the pipeline reads and what quotes are checked against.
  * The root utterance is the story: its text for Ask/Show HN posts, otherwise
    its title. The linked URL goes in `Conversation.metadata["link"]`.
  * Deleted or dead comments keep their place in the tree as `[deleted]` with
    `is_deleted=True`, so replies to them still have a parent.
  * Every utterance gets `metadata["url"]`, its page on news.ycombinator.com,
    which reports use to link citations.
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from connector import (
    Connector,
    ConnectorConfig,
    ConversationNotFoundError,
    MalformedConversationError,
)
from schema import Conversation, Speaker, Utterance

SOURCE = "hackernews"
ITEM_URL = "https://news.ycombinator.com/item?id={}"
DELETED = "[deleted]"
_ID = re.compile(r"(?:item\?id=|hackernews:)?(\d+)\s*$")


class HackerNewsConfig(ConnectorConfig):
    api_url: str = "https://hn.algolia.com/api/v1"
    timeout: float = 30.0
    cache_dir: Path | None = None
    """Save raw API responses here and reuse them (keep it under data/local/)."""
    story_ids: list[int] = []
    """Stories `list_conversations` yields, in this order."""


def parse_id(value: str | int) -> int:
    """The numeric item ID in a story URL, `hackernews:<id>` or a bare ID."""
    match = _ID.search(str(value).strip())
    if not match:
        raise ValueError(f"not a Hacker News item: {value!r}")
    return int(match.group(1))


def html_to_text(markup: str | None) -> str:
    """HN comment HTML to plain text."""
    if not markup:
        return ""
    text = re.sub(r"<p>", "\n\n", markup)
    text = re.sub(r'<a [^>]*href="([^"]*)"[^>]*>.*?</a>', lambda m: html.unescape(m.group(1)), text, flags=re.S)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


class HackerNewsConnector(Connector):
    source = SOURCE

    def __init__(self, config: HackerNewsConfig | None = None) -> None:
        super().__init__(config or HackerNewsConfig())
        self.config: HackerNewsConfig

    def fetch_item(self, item_id: int) -> dict[str, Any]:
        """Raw API JSON for one item and its replies (from the cache when present)."""
        cache = self.config.cache_dir and Path(self.config.cache_dir) / f"{item_id}.json"
        if cache and cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        import httpx

        response = httpx.get(f"{self.config.api_url}/items/{item_id}", timeout=self.config.timeout,
                             headers={"User-Agent": "discussion-intelligence-toolkit"})
        if response.status_code == 404:
            raise ConversationNotFoundError(f"no Hacker News item {item_id}")
        response.raise_for_status()
        item = response.json()
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(item), encoding="utf-8")
        return item

    def fetch_conversation(self, conversation_id: str | int) -> Conversation:
        item = self.fetch_item(parse_id(conversation_id))
        if item.get("type") == "comment" and item.get("story_id"):
            item = self.fetch_item(int(item["story_id"]))
        return from_item(item)

    def list_conversations(self, limit: int | None = None) -> Iterator[Conversation]:
        for n, story_id in enumerate(self.config.story_ids):
            if limit is not None and n >= limit:
                return
            try:
                yield self.fetch_conversation(story_id)
            except (ConversationNotFoundError, MalformedConversationError):
                if self.config.strict:
                    raise
                import warnings

                warnings.warn(f"skipping Hacker News story {story_id}", stacklevel=2)


def _time(item: dict[str, Any]) -> datetime | None:
    if item.get("created_at_i") is not None:
        return datetime.fromtimestamp(int(item["created_at_i"]), tz=timezone.utc)
    return None


def from_item(item: dict[str, Any]) -> Conversation:
    """Normalize an Algolia story item (with nested `children`) into a Conversation."""
    if item.get("type") != "story":
        raise MalformedConversationError(f"item {item.get('id')} is a {item.get('type')}, not a story")
    story_id = str(item["id"])
    conversation_id = f"{SOURCE}:{story_id}"
    utterances: list[Utterance] = []
    speakers: dict[str, Speaker] = {}

    def add(node: dict[str, Any], parent: str | None, depth: int) -> None:
        is_root = parent is None
        author = node.get("author")
        raw = node.get("text")
        deleted = not author or (not raw and not is_root)
        speaker_id = f"{SOURCE}:{author}" if author else f"{SOURCE}:{DELETED}"
        speakers.setdefault(speaker_id, Speaker(id=speaker_id, handle=author or DELETED, source=SOURCE,
                                                is_deleted=not author))
        if is_root:
            text = raw or node.get("title") or ""
            clean = html_to_text(raw) if raw else (node.get("title") or "")
        else:
            text = raw or DELETED
            clean = html_to_text(raw) if raw else DELETED
        uid = f"{SOURCE}:{node['id']}"
        utterances.append(Utterance(
            id=uid, source_id=str(node["id"]), conversation_id=conversation_id, parent_id=parent,
            speaker_id=speaker_id, text=text, text_clean=clean, created_at=_time(node), depth=depth,
            score=node.get("points") if is_root else None, is_deleted=deleted and not is_root,
            metadata={"url": ITEM_URL.format(node["id"])},
        ))
        for child in node.get("children") or []:
            if child.get("type") == "comment":
                add(child, uid, depth + 1)

    add(item, None, 0)
    metadata = {"points": item.get("points")}
    if item.get("url"):
        metadata["link"] = item["url"]
    return Conversation(
        id=conversation_id, source_id=story_id, source=SOURCE, title=item.get("title"),
        url=ITEM_URL.format(story_id), created_at=_time(item), utterances=utterances,
        speakers=speakers, metadata=metadata,
    )


__all__ = ["HackerNewsConfig", "HackerNewsConnector", "from_item", "html_to_text", "parse_id"]
