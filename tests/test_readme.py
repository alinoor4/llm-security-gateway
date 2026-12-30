"""Numbers in the README and the report are rendered from the JSON artifacts; they must not drift or be typed by hand."""

from __future__ import annotations

import re
import unittest

from benchmarks.render_readme import BLOCK, BLOCKS, PDF, README, REPORT, render, stamp


class TestDocuments(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = {path.name: path.read_text(encoding="utf-8") for path in (README, REPORT)}

    def test_generated_blocks_are_up_to_date(self) -> None:
        for name, text in self.texts.items():
            with self.subTest(document=name):
                self.assertEqual(render(text), text, f"{name} is stale: run `python benchmarks/render_readme.py`")

    def test_every_renderer_block_is_used(self) -> None:
        self.assertEqual({m[0] for text in self.texts.values() for m in BLOCK.findall(text)}, set(BLOCKS))

    def test_no_metrics_are_typed_outside_generated_blocks(self) -> None:
        for name, text in self.texts.items():
            outside = BLOCK.sub("", text)
            # "95%" is the interval level, not a measurement
            typed = [m for m in re.findall(r"\d+(?:\.\d+)?\s?(?:%|ms\b)", outside) if m.strip() != "95%"]
            with self.subTest(document=name):
                self.assertEqual(typed, [])

    def test_pdf_was_printed_from_the_current_report(self) -> None:
        self.assertTrue(
            PDF.read_bytes().endswith(stamp(self.texts[REPORT.name])), "report.pdf is stale: run `python benchmarks/render_readme.py`"
        )


if __name__ == "__main__":
    unittest.main()
