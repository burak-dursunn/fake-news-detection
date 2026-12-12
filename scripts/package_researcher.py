"""Rebuild the Researcher JSONLs and optional Colab backup from the pinned selection.

Run python scripts/package_researcher.py with ftfy and tokenizers installed.
Only --freeze needs the original cleaned extraction_en_v1 and flan_v2 files.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile, ZIP_DEFLATED

from tokenizers import Tokenizer
import researcher_data as rd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/averitec"
CACHE = ROOT / "artifacts/researcher"
PLAN = ROOT / "configs/researcher_v1.json"


def read(path):
    return [json.loads(line) for line in (DATA / path).read_bytes().splitlines()]


def groups_for(extraction, queries):
    """Connect same article, source group, claim, or repeated question across tasks."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def connect(group, strings):
        for value in strings:
            key = "text:" + " ".join(re.findall(r"\w+", value.casefold()))
            parent[root(key)] = root(group)

    for row in extraction:
        connect(row["group_id"], [row["input"], *row["output"]])
    for row in queries:
        connect("averitec:" + str(row["group_id"]), [row["input"]["claim"], *row["target"]])
    mapping = {g: i for i, g in enumerate(sorted({root(k) for k in parent}))}
    return {k: mapping[root(k)] for k in parent if not k.startswith("text:")}


def holdout(plan):
    """Approximate 10% per source using whole groups. No scoring on model outputs."""
    sizes = defaultdict(Counter)
    sources = ("xclaim", "dce", "averitec")
    for source in sources:
        for _, group, *_ in plan[source]:
            sizes[group][source] += 1
    goals = {source: round(len(plan[source]) / 10) for source in sources}
    rng = random.Random(42)
    pool = sorted(sizes)
    for _ in range(100):
        selected = []
        counts = Counter()
        rng.shuffle(pool)
        for group in pool:
            if all(counts[k] + n <= goals[k] for k, n in sizes[group].items()):
                selected.append(group)
                counts.update(sizes[group])
        if counts == goals:
            return sorted(selected)
    raise ValueError("Cannot reach grouped validation sizes")


def freeze(tokenizer, cache):
    extraction = read("extraction_en_v1/train.jsonl")
    base = Path("flan_v2/researcher")
    windows = read(base / "claim_extraction.jsonl")
    queries = read(base / "query_generation.jsonl")
    groups = groups_for(extraction, queries)
    dc = json.loads(rd.fetch(cache / "dce.json", *rd.SOURCES["dce.json"]).read_bytes())
    plan = dict(version=1, xclaim=[], dce=[], averitec=[])
    expected = {}
    for row in extraction:
        idx = int(row["id"].split(":")[-1])
        group = groups[row["group_id"]]
        if row["source"] == "xclaim_en":
            plan["xclaim"].append([idx, group])
        else:
            docs = row["dce_ids"]
            window = windows[idx]["input"]["text"]
            full = rd.article(dc[docs[0]]["fulltext"])
            start = full.index(window)
            # Two bilingual passages have a non-English suffix removed in extraction_en_v1.
            for marker in ("每個電話", "जिन्ना"):
                if marker in window and rd.tidy(window.split(marker)[0]) == row["input"]:
                    window = window.split(marker)[0]
            plan["dce"].append([idx, group, docs, start, start + len(window)])
        expected[row["id"]] = (row["input"], row["output"])

    for row in queries:
        idx = row["train_id"]
        group = groups["averitec:" + str(row["group_id"])]
        context = row["input"]["context"]
        speaker, date = context.get("speaker", ""), context.get("date", "")
        if tokenizer.token_to_id("<unk>") in tokenizer.encode(speaker).ids:
            speaker = ""
        indices = [p["question_index"] for p in row["provenance"]]
        plan["averitec"].append([idx, group, indices, bool(speaker), date])
        text = rd.query_input(row["input"]["claim"], speaker, date)
        expected[f"av:{idx}"] = (text, [rd.normal(s).strip() for s in row["target"]])

    plan["validation_groups"] = holdout(plan)
    splits = rd.build(plan, cache)
    plan["sha256"] = {s: sha256(rd.serialize(rows)).hexdigest() for s, rows in splits.items()}
    for rows in splits.values():
        for row in rows:
            original = expected.pop(row["id"])
            rd.require((row["input"], row["output"]) == original, "Reconstruction mismatch " + row["id"])
    rd.require(not expected, "Missing selected samples")
    return splits, plan


def prepare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true",
                        help="Regenerate the selection from local cleaned data, then update notebook pins if changed")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(rd.fetch(DATA / "flan_cache/flan-t5-base-7bcac57.json", *rd.TOKENIZER)))
    cache = CACHE / "raw"
    if args.freeze:
        splits, plan = freeze(tokenizer, cache)
    else:
        plan = json.loads(PLAN.read_bytes())
        splits = rd.build(plan, cache)
    rd.validate(splits, plan)
    for rows in splits.values():
        for row in rows:
            for text, limit in [(rd.prompt(row["task"], row["input"]), 512), (rd.target(row["output"]), 256)]:
                ids = tokenizer.encode(text).ids
                rd.require(len(ids) <= limit and tokenizer.token_to_id("<unk>") not in ids, "Token error " + row["id"])
    dest = DATA / "researcher_v1"
    dest.mkdir(exist_ok=True)
    with ZipFile(CACHE / "researcher_v1.zip", "w", ZIP_DEFLATED) as archive:
        for split, rows in splits.items():
            data = rd.serialize(rows)
            (dest / f"{split}.jsonl").write_bytes(data)
            archive.writestr(f"{split}.jsonl", data)
    if args.freeze:
        PLAN.write_bytes((json.dumps(plan, separators=(",", ":")).replace("],[", "],\n[") + "\n").encode())
    print(PLAN, dest)


if __name__ == "__main__":
    prepare()
