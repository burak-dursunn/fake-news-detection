"""Loading and enforcing the allow-list of evidence sources."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class TrustedSource:
    name: str
    domain: str
    kind: str


class SourceRegistry:
    def __init__(self, sources: list[TrustedSource]) -> None:
        if not sources:
            raise ValueError("At least one trusted source is required.")
        self._sources = sources

    @classmethod
    def from_file(cls, path: Path) -> "SourceRegistry":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls([TrustedSource(**item) for item in raw["sources"]])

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
