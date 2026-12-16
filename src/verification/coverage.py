"""English surface-form diagnostics. Never infer truth from token overlap."""
import calendar
from datetime import date
import re

from .schemas import Coverage, EvidenceChunk, PassageCheck

MONTHS = {name.lower(): i for names in (calendar.month_name, calendar.month_abbr)
          for i, name in enumerate(names) if i}
MONTHS['sept'] = 9
MONTH = '(?:' + '|'.join(MONTHS) + r')\.?'
DAY = r'\d{1,2}(?:st|nd|rd|th)?'
DATES = re.compile(
    rf'\b(?:(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})|'
    rf'(?P<day>{DAY})\s+(?P<month>{MONTH})|'
    rf'(?P<month_first>{MONTH})\s+(?P<day_last>{DAY}))'
    r'(?(iso)|(,?\s+(?P<year>\d{4}))?)\b', re.I)
NUM = re.compile(r'(?<!\w)\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)')
NAME = re.compile(r'\b(?:[A-Z][a-z]+(?:[-’][A-Za-z]+)?|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}|\d+))*\b')
STOP = set('A An The In On By At During From For It This That After Before As Of To With Every All Each'.split())
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}


def extract_dates(text):
    found = set()
    def replace(match):
        try:
            if match['iso']:
                value = date.fromisoformat(match['iso']).isoformat()
            else:
                month = MONTHS[(match['month'] or match['month_first']).lower().rstrip('.')]
                day = int(re.match(r'\d+', match['day'] or match['day_last'])[0])
                value = date(int(match['year'] or 2000), month, day).isoformat()
                if not match['year']:
                    value = '--' + value[5:]
        except ValueError:
            return match[0]
        found.add(value)
        return ' '
    rest = DATES.sub(replace, text)
    return found, rest


def numbers(text):
    words = set(re.findall(r'\b[a-z]+\b', text.lower()))
    return {n.replace(',', '') for n in NUM.findall(text)} | {NUMBER_WORDS[w] for w in words & NUMBER_WORDS.keys()}


def analyze_coverage(claim: str, candidates: list[EvidenceChunk]) -> Coverage:
    dates, rest = extract_dates(claim)
    names = set(re.findall(r'\b[A-Za-z]+[0-9]+[A-Za-z]*\b|\b[a-z]+://', rest))
    for phrase in NAME.findall(rest):
        parts = phrase.split()
        while parts and parts[0] in STOP:
            parts.pop(0)
        if parts and parts[0].lower() not in MONTHS:
            names.add(' '.join(parts))
    nums = numbers(rest)
    seen_names, seen_nums, seen_dates = set(), set(), set()
    checks = []
    for rank, item in enumerate(candidates[:10], 1):
        found, body = extract_dates(item.text)
        normalized = ' '.join(item.text.split())
        hits = {n for n in names if re.search(r'(?<!\w)' + re.escape(n) + r'(?!\w)',
                normalized, flags=0 if n.isupper() else re.I)}
        numeric = nums & (numbers(body) | {d[:4] for d in found if not d.startswith('--')})
        seen_names.update(hits)
        seen_nums.update(numeric)
        seen_dates.update(found)
        checks.append(PassageCheck(rank=rank, passage_id=item.passage_id,
            matched_names=sorted(hits), matched_numbers=sorted(numeric), dates=sorted(found)))
    missing = {d for d in dates if d not in seen_dates and not (
        d.startswith('--') and any(x.endswith(d[2:]) for x in seen_dates))}
    other = {d for d in seen_dates if not d.startswith('--') and d not in dates}
    negation = bool(re.search(r"\b(?:cannot|not|never|no|without)\b|n['’]t\b", claim, re.I))
    status = ('no_passages' if not checks else
              'missing_details' if names - seen_names or nums - seen_nums else
              'date_review' if missing else
              'negation_review' if negation else
              'markers_found' if names or nums or dates else 'no_markers')
    return Coverage(status=status, negation_review=negation, names=sorted(names), numbers=sorted(nums), dates=sorted(dates),
        missing_names=sorted(names-seen_names), missing_numbers=sorted(nums-seen_nums),
        missing_dates=sorted(missing), other_full_dates=sorted(other) if dates else [], checks=checks)
