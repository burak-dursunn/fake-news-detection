"""Check saved Colab candidates without network access or model weights."""
import argparse
import json
from pathlib import Path

from src.verification.coverage import analyze_coverage
from src.verification.schemas import EvidenceChunk


def replay(data):
    reports = []
    for case in data['cases']:
        rows = case.get('reranked_candidates') or []
        if not rows or case.get('ranking_method') != 'reranked':
            reports.append(dict(case_id=case['case_id'], skipped=case.get('status', 'unavailable')))
            continue
        items = [EvidenceChunk.model_validate(x) for x in rows]
        check = analyze_coverage(case['claim'], items)
        reports.append(dict(case_id=case['case_id'], claim=case['claim'],
                            coverage=check.model_dump(), passages=rows[:10]))
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    cases = replay(json.loads(args.input.read_bytes()))
    path = Path('artifacts/coverage/replay.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf8')
    for case in cases:
        print(case['case_id'], {k:v for k,v in case.get('coverage', {}).items() if k!='checks'},case.get('skipped',''))
    print(path)
