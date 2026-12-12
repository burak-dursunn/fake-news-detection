"""Reconstruct the two Researcher tasks from checksummed training sources only.

The public selection file stores indices/offsets, never source articles or answers.
It is generated locally by package_researcher.py. Colab needs only this module,
the selection file and ftfy; the BGE/NLI filtering does not run again.
"""
import ast
from collections import Counter
import csv
from hashlib import sha256
import html
import io
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.request import urlopen

from ftfy import fix_text

SOURCES = {
    "av.json": (
        "https://huggingface.co/chenxwh/AVeriTeC/resolve/2ca9dee23a2a6fa64c5bd918e0cd28ed0aa09031/data/train.json",
        "ae5eda7c42ddf1695ef185a7ba1bc716928f5adf57103e4f78aae5f9afe00f9c"),
    "dce.json": (
        "https://raw.githubusercontent.com/Tswings/AVeriTeC-DCE/c125f1eb628c8458013cc3338d42cedd3a49c353/all_data/averitec_data/1_avail_url_in_train_with_fulltext.json",
        "20c7356d01f7d202a0c89a979da50063c373a7d4bf4c6d42eb045020059546e0"),
    "x.csv": (
        "https://raw.githubusercontent.com/mbzuai-nlp/x-claim/e53eb69c2ed55f39c96d55320d11ace5fcaaeb72/data/train-en.csv",
        "17c4e05d85cb0bc9d22181fbca02a21ad1278a6d369b128412d163f36e0d2fef"),
}
MODEL = "google/flan-t5-base"
REVISION = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
TOKENIZER = (f"https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer.json",
             "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a")
SEP = " || "
TASKS = {"extract_claims", "generate_queries"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fetch(path, url, expected):
    path = Path(path)
    if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response:
                data = response.read(16_000_000)
            require(sha256(data).hexdigest() == expected, f"Checksum mismatch: {path.name}")
            path.write_bytes(data)
            return path
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


URL = re.compile(r"(?i)(?:https?://|www\.)\S+")
ICONS = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d\u2022\u25aa\u25ab"
                   r"\u2066-\u2069\u202a-\u202e⠀↓⬇⭐·]+")

TRANS = str.maketrans({"≤":" less than or equal to ", "≥":" greater than or equal to ",
                       "₹":" INR ", "₦":" NGN ", "±":" plus or minus ", "≈":" approximately ",
                       "−":"-", "\u200b":" ", "\ufeff":"", "\u00ad":"", "≠":" not equal to ",
                       "¢":" cents ", "【":"[", "】":"]", "\x60":"'"})


def tidy(text):
    text = fix_text(text, fix_latin_ligatures=False)
    text = text.replace("┬Ā", " ").replace("-\\-\\", "-").replace("μL", "microliters").translate(TRANS)
    text = re.sub(r"~(?=\s*\d)", " approximately ", text)
    text = re.sub(r"<(?=\s*\d)", " less than ", text)
    text = re.sub(r"(?<!\w)~(?!\w)", " ", text)
    return " ".join(ICONS.sub(" ", URL.sub(" ", text)).split())


def clean(text):
    text = unicodedata.normalize("NFC", text or "")
    for _ in range(3):
        text = re.sub(r"&(?:amp|quot|lt|gt|apos|nbsp|#\d+|#x[\da-f]+);",
                      lambda match: html.unescape(match[0]), text, flags=re.I)
    return " ".join(re.sub(r"[\u200b\ufeff\u00ad]", "", text).split())


def article(raw):
    text = re.sub(r"^.{0,4500}?The Wayback Machine - https?://web\.archive\.org/\S+\s*", "", clean(raw), flags=re.I)
    text = re.sub(r"\s*\| Facebook$", "", text)
    text = re.sub(r"\s*More Quotes: https?://\S+$", "", text)
    return re.sub(r"\s+https?://t\.co/\w+\b", "", text).strip()


def normal(text):
    return text.replace("₹", " INR ").replace("2½", "2.5").replace("×", "x")


def question(text):
    text = re.sub(r"\s+\?", "?", clean(text))
    text = re.sub(r"\b(the|a|an|is|was|to|in|of)\s+\1\b", r"\1", text, flags=re.I)
    return normal(text.rstrip("?. ") + "?").strip()


def query_input(claim, speaker="", date=""):
    parts = [normal(clean(claim)).strip()]
    if speaker:
        parts.append("speaker: " + clean(speaker))
    if date:
        parts.append("date: " + date)
    return " | ".join(parts)


def prompt(task, text):
    require(task in TASKS, "Unsupported task")
    return f"{task}: {text}"


def target(values):
    return SEP.join(values)


def serialize(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


def validate(splits, plan):
    groups, ids = set(), set()
    for split in ("train", "validation"):
        rows = splits[split]
        require(sha256(serialize(rows)).hexdigest() == plan["sha256"][split], f"Unexpected data: {split}")
        current = {r["group_id"] for r in rows}
        require(groups.isdisjoint(current), "Group leakage")
        groups.update(current)
        require({r["task"] for r in rows} == TASKS, "Missing task")
        for r in rows:
            require(r["id"] not in ids and r["input"].strip() and r["output"] and
                    all(y.strip() and SEP not in y for y in r["output"]), "Bad example " + r["id"])
            ids.add(r["id"])
        print(split, len(rows), dict(Counter(r["source"] for r in rows)))
    return splits


def build(plan, cache):
    files = {name: fetch(Path(cache) / name, *source) for name, source in SOURCES.items()}
    x = list(csv.DictReader(io.StringIO(files["x.csv"].read_text(encoding="utf8"))))
    dc = json.loads(files["dce.json"].read_bytes())
    av = json.loads(files["av.json"].read_bytes())
    rows = []

    def add(identifier, source, group, text, values):
        task = "generate_queries" if source == "averitec" else "extract_claims"
        rows.append(dict(id=identifier, group_id=group, source=source, task=task, input=text, output=values))

    for idx, group in plan["xclaim"]:
        r = x[idx]
        tokens = ast.literal_eval(r["tokens"])
        start, = json.loads(r["span_start_index"])
        end, = json.loads(r["span_end_index"])
        parts = [tidy(" ".join(t)) for t in (tokens[:start], tokens[start:end+1], tokens[end+1:])]
        add(f"xclaim:train:{idx}", "xclaim_en", group, " ".join(t for t in parts if t), [parts[1]])

    for idx, group, doc_ids, start, end in plan["dce"]:
        passage = tidy(article(dc[doc_ids[0]]["fulltext"])[start:end])
        claims = [tidy(clean(dc[j]["claim"])) for j in doc_ids]
        add(f"dce:v2:{idx}", "averitec_dce", group, passage, claims)

    for idx, group, indices, use_speaker, date in plan["averitec"]:
        item = av[idx]
        text = query_input(item["claim"], item["speaker"] if use_speaker else "", date)
        values = [question(item["questions"][j]["question"]) for j in indices]
        add(f"av:{idx}", "averitec", group, text, values)

    held = set(plan["validation_groups"])
    rows.sort(key=lambda r: sha256(r["id"].encode()).hexdigest())
    return {s: [r for r in rows if (r["group_id"] in held) == (s == "validation")]
            for s in ("train", "validation")}
