import json
import unittest
from pathlib import Path

from src.verification.schemas import VerificationRequest
from src.verification.semantic import chunk_text, near_duplicate
from src.verification.extract import usable_body, clean_body
from src.verification.sources import SourceRegistry


class VerificationTests(unittest.TestCase):
    def test_claim_is_normalized_and_empty_claim_is_rejected(self):
        self.assertEqual(VerificationRequest(claim="  The   claim is valid. ").claim, "The claim is valid.")
        with self.assertRaises(ValueError):
            VerificationRequest(claim="   ")

    def test_source_registry_only_accepts_configured_domains(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "verification_sources.json"
        registry = SourceRegistry.from_file(path)
        self.assertEqual(registry.match_url("https://www.reuters.com/world/example").name, "Reuters")
        self.assertIsNone(registry.match_url("https://untrusted-example.com/article"))

    def test_chunks_cover_the_article_without_empty_chunks(self):
        sentences = [' '.join(f'word{i}_{j}' for j in range(30)) + '.' for i in range(8)]
        text = ' '.join(sentences)
        chunks = chunk_text(text, words_per_chunk=100, overlap_words=20)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(chunk.strip() for chunk in chunks))
        self.assertTrue(all(any(sentence in chunk for chunk in chunks) for sentence in sentences))
        self.assertTrue(all(chunk.endswith('.') for chunk in chunks))

    def test_title_only_rejected(self):
        title = 'WHO Director-General declares mpox outbreak a public health emergency of international concern'
        self.assertFalse(usable_body(title + ' Reading time:', title))
        self.assertEqual(clean_body('Media Contacts\n\nActual text.'), 'Actual text.')

    def test_duplicate_with_navigation_prefix(self):
        text = 'On 14 August 2024 WHO declared the mpox outbreak a public health emergency of international concern.'
        self.assertTrue(near_duplicate(text, 'Media Contacts ' + text))
        self.assertFalse(near_duplicate(text, text.replace('August', 'July')))
        self.assertFalse(near_duplicate(text, text.replace('declared', 'did not declare')))
        self.assertFalse(near_duplicate(text, 'The international committee discussed a completely different matter yesterday.'))


if __name__ == "__main__":
    unittest.main()
