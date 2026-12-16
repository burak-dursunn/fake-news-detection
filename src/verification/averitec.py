"""Pinned FEVER-7 files. The blind test is downloaded only, never used in retrieval."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, parse_qsl, urlencode
from urllib.request import urlopen

REVISION = "2ca9dee23a2a6fa64c5bd918e0cd28ed0aa09031"
BASE = f"https://huggingface.co/chenxwh/AVeriTeC/resolve/{REVISION}"
FILES = {
    "dev.json": ("data", "499793726b4a5406780928a3d9dedc48d6dd53de778f22437d129cacdb08e300"),
    "dev_top_k_sentences.json": ("data_store", "a1e949f8f8c928811e180f4ba239bb7be3749c462e493f7d39d01f9f5a9bf785"),
    "train.json": ("data", "ae5eda7c42ddf1695ef185a7ba1bc716928f5adf57103e4f78aae5f9afe00f9c"),
    "test.json": ("data", "c62af19526ebc00fdca21ea857282f061326a247ac265c93d55ab6765defbe49"),
}


def prepare(folder: Path, *, all_splits=False):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (directory, digest) in FILES.items():
        if not all_splits and not name.startswith("dev"):
            continue
        path = folder / name
        if not path.exists():
            with urlopen(f"{BASE}/{directory}/{name}", timeout=120) as stream:
                data = stream.read(15_000_000)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Download checksum mismatch: {name}")
            path.write_bytes(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected local file, preserved: {path}")
    dev = json.loads((folder / "dev.json").read_bytes())
    # The upstream .json suffix hides a JSON Lines file.
    pool = [json.loads(line) for line in (folder / "dev_top_k_sentences.json").read_bytes().splitlines()]
    if len(dev) != 500 or len(pool) != len(dev) or any(
        row["claim_id"] != i or row["claim"] != dev[i]["claim"] or len(row["top_100"]) != 100
        for i, row in enumerate(pool)
    ):
        raise ValueError("AVeriTeC dev and candidate pool do not align")
    return dev, pool


def url_key(url: str | None) -> str:
    """Conservative page identity for scoring only. Never fetch reference URLs."""
    if not url:
        return ""
    url = re.sub(r"^https?://web\.archive\.org/web/\d+[a-z_]*?/(https?://)", r"\1", url.strip(), flags=re.I)
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""
    if not host or parts.scheme not in ("http", "https") or host in ("archive.ph", "archive.is", "web.archive.org"):
        return ""
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                             if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}))
    return host + parts.path.rstrip("/") + ("?" + query if query else "")


def reference_pages(row):
    return {key for q in row["questions"] for a in q["answers"]
            if (key := url_key(a.get("source_url")) or url_key(a.get("cached_source_url")))}


if __name__ == "__main__":
    prepare(Path("data/averitec"), all_splits=True)
    print("AVeriTeC SHA-256 verified:", REVISION)
