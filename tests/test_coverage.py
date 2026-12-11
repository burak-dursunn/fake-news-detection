import unittest

from src.verification.coverage import analyze_coverage
from src.verification.schemas import EvidenceChunk


def passage(text):
    return EvidenceChunk(source_id=1, source_name='Agency', title='Report',
                         url='https://example.org/report', published_at='2024-07-14',
                         text=text, relevance_score=0.9)


class CoverageTests(unittest.TestCase):
    def test_publication_date_does_not_override_body(self):
        result = analyze_coverage('NASA launched on 14 July 2024.',
                                  [passage('NASA launched Aug. 14, 2024.')])
        self.assertEqual(result.status, 'date_review')
        self.assertEqual(result.missing_dates, ['2024-07-14'])
        self.assertEqual(result.other_full_dates, ['2024-08-14'])

    def test_date_formats_and_partial_dates(self):
        claim = 'ESA announced the mission on 2024-08-14.'
        self.assertEqual(analyze_coverage(claim, [passage('ESA on 14th August 2024')]).status, 'markers_found')
        self.assertEqual(analyze_coverage(claim, [passage('ESA on August 14')]).status, 'date_review')

    def test_names_and_numbers_are_not_substrings(self):
        report = analyze_coverage('ESA approved Project Blue River 423 on Mars.',
                                  [passage('ESA approved 1423 units in Marseille.')])
        self.assertEqual(report.missing_names, ['Mars', 'Project Blue River 423'])
        self.assertEqual(report.missing_numbers, ['423'])

    def test_no_truth_inference_from_negation(self):
        result = analyze_coverage('ESA did not approve the mission.', [passage('ESA approved it.')])
        self.assertTrue(result.negation_review)
        self.assertEqual(result.status, 'negation_review')

    def test_only_first_ten_can_cover_details(self):
        rows = [passage('Agency announcement.')] * 9 + [passage('ESA approved 2,000 requests.'), passage('Mars')]
        result = analyze_coverage('ESA approved 2000 missions to Mars.', rows)
        self.assertEqual(result.missing_names, ['Mars'])
        self.assertEqual(result.checks[9].matched_numbers, ['2000'])
        self.assertEqual(len(result.checks), 10)

    def test_no_candidates_or_markers(self):
        self.assertEqual(analyze_coverage('NASA released data.', []).status, 'no_passages')
        self.assertEqual(analyze_coverage('a storm began.', [passage('storm')]).status, 'no_markers')
