"""README numbers are rendered from the JSON artifacts; they must not drift or be typed by hand."""

from __future__ import annotations

import re
import unittest

from benchmarks.render_readme import BLOCK, BLOCKS, README, render


class TestReadme(unittest.TestCase):
    def setUp(self) -> None:
        self.text = README.read_text(encoding="utf-8")

    def test_generated_blocks_are_up_to_date(self) -> None:
        self.assertEqual(
            render(self.text), self.text, "README is stale: run `python benchmarks/render_readme.py`"
        )

    def test_every_renderer_block_is_present(self) -> None:
        self.assertEqual({m[0] for m in BLOCK.findall(self.text)}, set(BLOCKS))

    def test_no_metrics_are_typed_outside_generated_blocks(self) -> None:
        outside = BLOCK.sub("", self.text).replace('width="100%"', "")  # image layout
        # "95%" is the interval level, not a measurement
        typed = [m for m in re.findall(r"\d+(?:\.\d+)?\s?(?:%|ms\b)", outside) if m.strip() != "95%"]
        self.assertEqual(typed, [])


if __name__ == "__main__":
    unittest.main()
