"""PII precision tests: entity allowlist, PERSON context rule, and the synthetic sanity set."""

from __future__ import annotations

import unittest

from presidio_analyzer import RecognizerResult

from benchmarks.pii_sanity_set import POSITIVES
from benchmarks.run_benchmark import benign_prompts
from benchmarks.run_pii_eval import evaluate_sanity_set
from presidio_module.analyzer import analyze_text, apply_context_rules
from presidio_module.anonymizer import anonymize_text


class TestPiiPrecision(unittest.TestCase):
    def test_sanity_set_passes(self) -> None:
        sanity = evaluate_sanity_set()
        failed = [p["name"] for p in sanity["positives"] if not p["pass"]]
        failed += [n["text"] for n in sanity["negatives"] if not n["pass"]]
        self.assertEqual(failed, [])

    def test_no_benign_dataset_prompt_is_masked(self) -> None:
        prompts = benign_prompts()
        self.assertEqual(len(prompts), 399)
        self.assertEqual([t[:60] for t in prompts if analyze_text(t)], [])

    def test_every_api_key_format_is_fully_masked(self) -> None:
        for name, text, expected in POSITIVES:
            if "API_KEY" in expected:
                with self.subTest(name=name):
                    self.assertEqual(
                        anonymize_text(text, analyze_text(text)), "My API key is <API_KEY>"
                    )

    def test_context_rule_drops_lone_person_but_keeps_it_with_other_pii(self) -> None:
        person = RecognizerResult("PERSON", 0, 4, 0.85)
        phone = RecognizerResult("PHONE_NUMBER", 10, 20, 0.75)
        self.assertEqual(apply_context_rules([person]), [])
        self.assertEqual(apply_context_rules([person, phone]), [person, phone])

    def test_person_and_phone_are_both_masked(self) -> None:
        text = "John's number is 9876543210"
        self.assertEqual(
            anonymize_text(text, analyze_text(text)), "<PERSON>'s number is <PHONE_NUMBER>"
        )


if __name__ == "__main__":
    unittest.main()
