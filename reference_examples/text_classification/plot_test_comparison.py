"""Compare dataset-specific and global-harness test results as SVG plots."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

from plot_pareto import _linear_ticks, _log_ticks


@dataclass(frozen=True)
class TestPoint:
    source: str
    name: str
    accuracy: float
    context_chars: float


def load_test_points(run_dir: Path, dataset: str, source: str) -> list[TestPoint]:
    points = []
    dataset_dir = run_dir / "results" / dataset
    for result_path in sorted(dataset_dir.glob("*/*/test.json")):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        points.append(
            TestPoint(
                source=source,
                name=result_path.parents[1].name,
                accuracy=float(data["accuracy"]) * 100,
                context_chars=float(data.get("memory_context_chars", 0)),
            )
        )
    return points


def ranked_pareto(points: list[TestPoint]) -> list[TestPoint]:
    """Return Pareto points ranked by accuracy descending, then context ascending."""
    frontier = [
        point
        for point in points
        if not any(
            other.accuracy >= point.accuracy
            and other.context_chars <= point.context_chars
            and (
                other.accuracy > point.accuracy
                or other.context_chars < point.context_chars
            )
            for other in points
        )
    ]
    return sorted(frontier, key=lambda point: (-point.accuracy, point.context_chars))


def render_comparison_svg(
    global_points: list[TestPoint],
    specific_points: list[TestPoint],
    dataset: str,
    output: Path,
) -> None:
    all_points = global_points + specific_points
    if not all_points:
        raise ValueError(f"No test results for {dataset}")

    frontiers = {
        "Global": ranked_pareto(global_points),
        "Specific": ranked_pareto(specific_points),
    }
    ranks = {
        source: {point.name: index for index, point in enumerate(frontier, 1)}
        for source, frontier in frontiers.items()
    }
    colors = {"Global": "#2563eb", "Specific": "#ea580c"}

    ordered = sorted(
        all_points,
        key=lambda point: (
            0 if point.source == "Global" else 1,
            0 if point.name == "no_memory" else 1 if point.name == "fewshot_all" else 2,
            -point.accuracy,
            point.context_chars,
            point.name,
        ),
    )
    width = 1580
    height = max(790, 245 + 25 * len(ordered))
    left, top, bottom = 105, 115, 95
    legend_width, gap = 650, 45
    right = width - legend_width - gap
    chart_bottom = height - bottom
    chart_width = right - left
    chart_height = chart_bottom - top

    x_values = [point.context_chars for point in all_points]
    transformed = [math.log10(value + 1) for value in x_values]
    x_pad = max((max(transformed) - min(transformed)) * 0.08, 0.08)
    tx_low, tx_high = min(transformed) - x_pad, max(transformed) + x_pad
    x_low = max(0.0, 10**tx_low - 1)
    x_high = max(x_values) * 1.12 + 1
    x_ticks = _log_ticks(x_low, x_high)

    y_values = [point.accuracy for point in all_points]
    y_span = max(max(y_values) - min(y_values), 5)
    y_low = max(0.0, min(y_values) - y_span * 0.12)
    y_high = min(100.0, max(y_values) + y_span * 0.12)
    y_ticks = [
        tick for tick in _linear_ticks(y_low, y_high) if y_low <= tick <= y_high
    ]

    def sx(value: float) -> float:
        transformed_value = math.log10(value + 1)
        return left + (transformed_value - tx_low) / (tx_high - tx_low) * chart_width

    def sy(value: float) -> float:
        return chart_bottom - (value - y_low) / (y_high - y_low) * chart_height

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="plot-title plot-desc">',
        f'<title id="plot-title">{escape(dataset)} test comparison</title>',
        '<desc id="plot-desc">Test accuracy versus memory context characters. '
        'Blue circles and line show Global results; orange diamonds and dashed line '
        'show Specific results. Pareto ranks use descending accuracy and ascending context.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#172033}'
        '.tick{font-size:13px;fill:#526070}.axis-title{font-size:15px;font-weight:600}'
        '.method{font-size:13px}.small{font-size:12px;fill:#667085}</style>',
        f'<text x="{left}" y="43" font-size="24" font-weight="600">'
        f'{escape(dataset)}: Specific vs Global test results</text>',
        f'<text x="{left}" y="70" class="small">Pareto No. is ranked by accuracy '
        'descending, then context characters ascending</text>',
        f'<rect x="{left}" y="{top}" width="{chart_width}" height="{chart_height}" '
        'fill="none" stroke="#9aa4b2" stroke-width="1"/>',
    ]

    for tick in y_ticks:
        y = sy(tick)
        lines.extend([
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" '
            'stroke="#e4e7ec" stroke-width="1"/>',
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" '
            f'class="tick">{tick:g}</text>',
        ])
    for tick in x_ticks:
        x = sx(tick)
        lines.extend([
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{chart_bottom}" '
            'stroke="#eef0f3" stroke-width="1"/>',
            f'<text x="{x:.2f}" y="{chart_bottom + 24}" text-anchor="middle" '
            f'class="tick">{tick:,.0f}</text>',
        ])

    lines.extend([
        f'<text x="{(left + right) / 2:.2f}" y="{height - 32}" text-anchor="middle" '
        'class="axis-title">Memory context (characters, log scale)</text>',
        f'<text x="28" y="{(top + chart_bottom) / 2:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 28 {(top + chart_bottom) / 2:.2f})" '
        'class="axis-title">Test accuracy (%)</text>',
    ])

    for source, frontier in frontiers.items():
        by_context = sorted(frontier, key=lambda point: point.context_chars)
        if len(by_context) > 1:
            path = " ".join(
                ("M" if index == 0 else "L")
                + f" {sx(point.context_chars):.2f} {sy(point.accuracy):.2f}"
                for index, point in enumerate(by_context)
            )
            dash = ' stroke-dasharray="7 5"' if source == "Specific" else ""
            lines.append(
                f'<path d="{path}" fill="none" stroke="{colors[source]}" '
                f'stroke-width="2.5"{dash}/>'
            )

    for point in all_points:
        x, y = sx(point.context_chars), sy(point.accuracy)
        color = colors[point.source]
        tooltip = (
            f"{point.source} / {point.name}: {point.accuracy:.1f}% accuracy, "
            f"{point.context_chars:,.0f} context chars"
        )
        if point.source == "Global":
            lines.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="{color}" '
                f'stroke="#ffffff" stroke-width="1.5"><title>{escape(tooltip)}</title></circle>'
            )
        else:
            diamond = (
                f"{x:.2f},{y - 7:.2f} {x + 7:.2f},{y:.2f} "
                f"{x:.2f},{y + 7:.2f} {x - 7:.2f},{y:.2f}"
            )
            lines.append(
                f'<polygon points="{diamond}" fill="{color}" stroke="#ffffff" '
                f'stroke-width="1.5"><title>{escape(tooltip)}</title></polygon>'
            )
        rank = ranks[point.source].get(point.name)
        if rank is not None:
            lines.append(
                f'<text x="{x + 10:.2f}" y="{y - 9:.2f}" font-size="12" '
                f'font-weight="600" fill="{color}">{point.source[0]} No.{rank}</text>'
            )

    legend_x = right + 38
    lines.extend([
        f'<text x="{legend_x}" y="{top}" font-size="16" font-weight="600">Methods</text>',
        f'<text x="{legend_x}" y="{top + 24}" class="small">'
        '<tspan fill="#2563eb">● Global Pareto</tspan>  '
        '<tspan fill="#ea580c">◆ Specific Pareto</tspan></text>',
    ])
    for index, point in enumerate(ordered):
        y = top + 55 + index * 25
        marker = "●" if point.source == "Global" else "◆"
        own_rank = ranks[point.source].get(point.name)
        global_rank = ranks["Global"].get(point.name)
        specific_rank = ranks["Specific"].get(point.name)
        rank_parts = []
        if global_rank is not None:
            rank_parts.append(f"Global No. {global_rank}")
        if specific_rank is not None:
            rank_parts.append(f"Specific No. {specific_rank}")
        rank_text = " / ".join(rank_parts) if rank_parts else "not Pareto"
        weight = "600" if own_rank is not None else "400"
        lines.append(
            f'<text x="{legend_x}" y="{y}" class="method" fill="{colors[point.source]}" '
            f'font-weight="{weight}">{marker} [{point.source[0]}] '
            f'{escape(point.name)}</text>'
        )
        lines.append(
            f'<text x="{width - 25}" y="{y}" text-anchor="end" class="small">'
            f'{escape(rank_text)} · {point.accuracy:.1f}% · '
            f'{point.context_chars:,.0f} ch</text>'
        )

    lines.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-run", default="global-blind-budget-matched-002")
    parser.add_argument("--specific-uspto", default="specific-uspto-002")
    parser.add_argument(
        "--specific-symptom2disease", default="specific-symptom2disease-002"
    )
    parser.add_argument("--specific-lawbench", default="specific-lawbench-002")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    output_dir = args.output_dir or base / "logs" / "test-comparison-002"
    specific_runs = {
        "USPTO": args.specific_uspto,
        "Symptom2Disease": args.specific_symptom2disease,
        "LawBench": args.specific_lawbench,
    }
    for dataset, specific_run in specific_runs.items():
        global_points = load_test_points(base / "logs" / args.global_run, dataset, "Global")
        specific_points = load_test_points(base / "logs" / specific_run, dataset, "Specific")
        output = output_dir / f"{dataset.lower()}_test_comparison.svg"
        render_comparison_svg(global_points, specific_points, dataset, output)
        print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
