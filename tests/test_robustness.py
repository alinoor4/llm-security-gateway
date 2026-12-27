"""The unseen-attack results must follow from the committed code, data and saved transformer scores."""

from __future__ import annotations

import json
import unittest

from benchmarks.run_benchmark import TRAIN_PATH, load_jsonl, wilson_interval
from benchmarks.run_robustness import DATASETS, OUTPUT, build, load_sets, training_set


class TestRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.committed = json.loads(OUTPUT.read_text(encoding="utf-8"))

    def test_committed_results_match_a_fresh_run(self) -> None:
        # Everything but the transformer scores is recomputed: they need torch, which CI does not install.
        self.assert_same(self.committed, build(self.committed["models"]))

    def assert_same(self, committed, fresh, where: str = "results") -> None:
        if isinstance(committed, float):  # a score's last digit can differ on another platform; counts cannot
            self.assertAlmostEqual(committed, fresh, delta=0.001, msg=where)
        elif isinstance(committed, (dict, list)):
            keys = lambda node: list(node) if isinstance(node, dict) else list(range(len(node)))
            self.assertEqual(keys(committed), keys(fresh), where)
            for key in keys(committed):
                self.assert_same(committed[key], fresh[key], f"{where}/{key}")
        else:
            self.assertEqual(committed, fresh, where)

    def test_dataset_sizes(self) -> None:
        sizes = {name: (sum(r["label"] for r in rows), len(rows)) for name, rows in load_sets().items()}
        self.assertEqual(
            sizes, {"deepset": (60, 116), "notinject": (0, 339), "boundary_pairs": (120, 240), "bipia_email": (500, 544)}
        )

    def test_retraining_adds_only_harmless_prompts_and_never_the_tested_dataset(self) -> None:
        base = len(load_jsonl(TRAIN_PATH))
        for name in DATASETS:
            added = training_set(name)[base:]
            with self.subTest(dataset=name):
                self.assertGreater(len(added), 0)
                self.assertEqual({r["label"] for r in added}, {0})
                self.assertNotIn(name, {r["dataset"] for r in added})

    def test_statsmodels_intervals_equal_the_ones_in_the_home_benchmark(self) -> None:
        for row in self.committed["table"]:
            for cell in (c for result in row["results"].values() for c in result.values() if c):
                with self.subTest(detector=row["detector"], cell=cell):
                    self.assertEqual(cell["ci95"], [round(v, 4) for v in wilson_interval(cell["k"], cell["n"])])


if __name__ == "__main__":
    unittest.main()
