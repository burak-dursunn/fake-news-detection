"""Loading and enforcing the allow-list of evidence sources."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class TrustedSource:
    name: str
    domain: str
    kind: str
    topic: str | None = None


class SourceRegistry:
    def __init__(self, sources: list[TrustedSource], topics=None) -> None:
        if not sources:
            raise ValueError("At least one trusted source is required.")
        self._sources = sources
        self._topics = {key: set(words.split()) for key, words in (topics or {}).items()}

    @classmethod
    def from_file(cls, path: Path) -> "SourceRegistry":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls([TrustedSource(**item) for item in raw["sources"]], raw.get("topics"))

    def domains_for(self, claim: str, *, specialist=False) -> list[str]:
        terms = set(re.findall(r"[a-z0-9]+", claim.casefold()))
        hits = {topic: len(words & terms) for topic, words in self._topics.items()}
        chosen = [t for t in sorted(hits, key=hits.get, reverse=True) if hits[t]][:2]
        focused = [s.domain for s in self._sources if s.topic in chosen]
        general = [s.domain for s in self._sources if not s.topic]
        return focused if specialist and focused else focused + general

    @property
    def domains(self) -> tuple[str, ...]:
        return tuple(source.domain for source in self._sources)

    def match_url(self, url: str) -> TrustedSource | None:
        try:
            parsed = urlparse(url)
            if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port not in (None, 443):
                return None
            hostname = (parsed.hostname or '').lower().rstrip('.')
        except ValueError:
            return None
        for source in self._sources:
            domain = source.domain.lower()
            if hostname == domain or hostname.endswith(f".{domain}"):
                return source
        return None
