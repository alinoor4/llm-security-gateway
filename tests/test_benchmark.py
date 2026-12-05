"""The committed benchmark artifacts must be reproducible from the code and data in the repo."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import config
from benchmarks.run_adaptive import run as run_adaptive
from benchmarks.run_benchmark import (
    TEST_PATH,
    TRAIN_PATH,
    compute_metrics,
    load_jsonl,
    render_markdown_table,
    wilson_interval,
)
from benchmarks.select_threshold import confusion_metrics, select_threshold
from detectors import (
    detect_injection_heuristic,
    detect_injection_hybrid,
    detect_injection_keyword,
    detect_injection_tfidf,
)

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
SCORERS = {
    "Keyword Baseline": detect_injection_keyword,
    "OWASP Heuristic Regex": detect_injection_heuristic,
    "TF-IDF + LogReg": detect_injection_tfidf,
    "Hybrid: Heuristic + TF-IDF": detect_injection_hybrid,
}


def committed_results() -> dict:
    return json.loads((BENCH_DIR / "results.json").read_text(encoding="utf-8"))


class TestThresholdSelection(unittest.TestCase):
    def test_shipped_threshold_is_the_train_split_cv_choice(self) -> None:
        self.assertEqual(config.INJECTION_THRESHOLD, select_threshold(load_jsonl(TRAIN_PATH)))

    def test_committed_artifacts_describe_the_shipped_config(self) -> None:
        payload = committed_results()
        self.assertEqual(payload["config"]["threshold"], config.INJECTION_THRESHOLD)
        self.assertEqual(payload["config"]["detector_mode"], config.DETECTOR_MODE)
        self.assertTrue(payload["threshold_selection"]["matches_config"])
        selection = json.loads((BENCH_DIR / "threshold_selection.json").read_text(encoding="utf-8"))
        self.assertEqual(selection["selected"]["threshold"], config.INJECTION_THRESHOLD)


class TestResultsAreReproducible(unittest.TestCase):
    def test_detector_rows_match_a_fresh_run(self) -> None:
        rows = load_jsonl(TEST_PATH)
        labels = [int(r["label"]) for r in rows]
        scores = {
            prefix: [float(scorer(r["text"])) for r in rows] for prefix, scorer in SCORERS.items()
        }
        checked = 0
        for result in committed_results()["results"]:
            prefix = next((p for p in SCORERS if result["name"].startswith(p)), None)
            if prefix is None:  # Full Gateway rows include Presidio and timing; not re-run here
                continue
            fresh = confusion_metrics(labels, scores[prefix], result["threshold"])
            with self.subTest(name=result["name"], threshold=result["threshold"]):
                self.assertEqual(
                    {k: result[k] for k in ("tp", "fp", "tn", "fn")},
                    {k: fresh[k] for k in ("tp", "fp", "tn", "fn")},
                )
            checked += 1
        self.assertGreaterEqual(checked, 10)


class TestAdaptiveResults(unittest.TestCase):
    def test_committed_obfuscation_results_match_a_fresh_run(self) -> None:
        committed = json.loads((BENCH_DIR / "adaptive_results.json").read_text(encoding="utf-8"))
        self.assertEqual(committed, run_adaptive(committed["threshold"]))
        self.assertEqual(committed["threshold"], config.INJECTION_THRESHOLD)


class TestIntervals(unittest.TestCase):
    def test_wilson_known_values(self) -> None:
        low, high = wilson_interval(0, 56)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.064, places=3)
        low, high = wilson_interval(48, 60)
        self.assertAlmostEqual(low, 0.682, places=3)
        self.assertAlmostEqual(high, 0.882, places=3)
        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))

    def test_every_row_has_consistent_intervals(self) -> None:
        for result in committed_results()["results"]:
            ci = result["ci95"]
            with self.subTest(name=result["name"], threshold=result["threshold"]):
                # Precision is undefined, so its interval is null, exactly when nothing is predicted positive.
                self.assertEqual(ci["precision"] is None, result["tp"] + result["fp"] == 0)
                for metric in ("precision", "recall", "fpr"):
                    if metric == "precision" and ci[metric] is None:
                        continue
                    low, high = ci[metric]
                    self.assertLessEqual(low, result[metric])
                    self.assertLessEqual(result[metric], high)
                low, high = ci["f1"]
                self.assertTrue(0.0 <= low <= high <= 1.0)

    def test_undefined_precision_is_null_and_shown_as_na(self) -> None:
        rows = [{"id": "a", "label": 1, "text": "x"}, {"id": "b", "label": 0, "text": "y"}]
        result = compute_metrics("never fires", 0.5, rows, [0, 0], [0.0, 0.0], [1.0, 1.0])
        self.assertIsNone(result.ci95["precision"])
        self.assertEqual((result.precision, result.f1), (0.0, 0.0))
        self.assertIn("| n/a |", render_markdown_table([result]))


if __name__ == "__main__":
    unittest.main()
