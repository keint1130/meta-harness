from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from plot_test_comparison import TestPoint, ranked_pareto, render_comparison_svg


class TestComparisonPlotTests(unittest.TestCase):
    def test_pareto_ranking_uses_accuracy_then_context(self) -> None:
        points = [
            TestPoint("Global", "low", 60, 100),
            TestPoint("Global", "wide", 80, 300),
            TestPoint("Global", "compact", 80, 200),
            TestPoint("Global", "dominated", 70, 400),
        ]
        self.assertEqual(
            [point.name for point in ranked_pareto(points)],
            ["compact", "low"],
        )

    def test_legend_lists_both_pareto_ranks_for_shared_method(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            output = Path(tmp) / "comparison.svg"
            render_comparison_svg(
                [TestPoint("Global", "shared", 70, 200)],
                [TestPoint("Specific", "shared", 80, 300)],
                "Dataset",
                output,
            )
            svg = output.read_text(encoding="utf-8")
        self.assertIn("Global No. 1 / Specific No. 1", svg)
        self.assertIn("G No.1", svg)
        self.assertIn("S No.1", svg)


if __name__ == "__main__":
    unittest.main()
