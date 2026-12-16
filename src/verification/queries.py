"""Small auditable search rewrites. Never read evaluation annotations."""
import re

MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
DATE = re.compile(rf"\b(?:(?:on|in|during)\s+)?(?:\d{{1,2}}\s+)?(?:{MONTH}\s+(?:\d{{1,2}},?\s+)?)?(?:1[5-9]|20)\d{{2}}\b(?=[.?!]?$)", re.I)
COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen)"
FILLER = frozenset("a an the this that and it its is are was were has have had in on of for to at as with be been by which he she they you i my our their said says would will from about".split())


def compact(text):
    text = " ".join(text.split()).rstrip(".?!")
    return text if len(text) <= 350 else text[:351].rsplit(" ", 1)[0][:350]


def query_plan(claim, budget=2):
    if budget not in (1, 2):
        raise ValueError("Search budget must be one or two queries per claim")
    raw = compact(claim)
    match = re.fullmatch(rf"(.+?) (?:has|have|contains?) {COUNT} ([\w -]+)", raw, re.I)
    if match:
        subject, unit = match.groups()
        alt = (f"How many {unit} does {subject} contain" if "contain" in raw.lower()
               else f"How many {unit} does {subject} have")
    elif DATE.search(raw) and re.search(
            r"\b(launched|adopted|founded|opened|introduced|discovered|declared|signed|published|invented|released|independent|confirmed)\b",
            raw, re.I):
        event = DATE.sub("", raw).strip()
        if re.search(r"\bconfirmed\b", event, re.I):
            event = re.sub(r"\b(?:was |were )?confirmed(?: as)?\b", "", event, flags=re.I)
            alt = " ".join(event.split()) + " confirmation date"
        else:
            alt = event + " date"
    else:
        # A second keyword view, not the claim passed to the models.
        terms = re.findall(r"[\w]+(?:[-.’'][\w]+)*%?", raw)
        alt = " ".join(dict.fromkeys(t for t in terms if t.lower() not in FILLER))
    alt = compact(alt)
    if len(alt.split()) < 3 or raw.casefold() == alt.casefold():
        return [raw]
    return [raw, alt][:budget]
