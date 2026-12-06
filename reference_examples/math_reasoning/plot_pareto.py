"""Plot development accuracy against solver token cost for one math run."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path


@dataclass(frozen=True)
class Point:
    name: str
    accuracy: float
    tokens: float
    iteration: int


def pareto_front(points: list[Point]) -> list[Point]:
    return sorted(
        [
            point
            for point in points
            if not any(
                other.accuracy >= point.accuracy
                and other.tokens <= point.tokens
                and (other.accuracy > point.accuracy or other.tokens < point.tokens)
                for other in points
            )
        ],
        key=lambda point: (point.tokens, point.accuracy),
    )


def load_points(run_dir: Path, split: str = "val") -> list[Point]:
    if split not in {"val", "dev"}:
        raise ValueError(f"Unsupported split for Pareto selection: {split}")
    payload = json.loads((run_dir / "frontier_val.json").read_text(encoding="utf-8"))
    if payload.get("selection_split") != "dev":
        raise ValueError(
            "frontier_val.json is not based on the development/validation split"
        )
    iterations = {"no_memory": 0}
    evolution = run_dir / "evolution_summary.jsonl"
    for line in evolution.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            name = row.get("candidate") or row.get("system")
            if name and row.get("iteration") is not None:
                iterations[name] = int(row["iteration"])
    return [
        Point(
            name=row["system"],
            accuracy=100 * float(row["accuracy"]),
            tokens=float(row["solver_tokens_per_problem"]),
            iteration=iterations.get(row["system"], 0),
        )
        for row in payload["systems"]
    ]


def render_svg(points: list[Point], output: Path, title: str) -> None:
    width, height = 1280, 760
    left, top, bottom, right = 105, 100, 105, 410
    plot_right, plot_bottom = width - right, height - bottom
    plot_width, plot_height = plot_right - left, plot_bottom - top
    x_min, x_max = min(p.tokens for p in points), max(p.tokens for p in points)
    y_min, y_max = min(p.accuracy for p in points), max(p.accuracy for p in points)
    x_pad = max(100, (x_max - x_min) * 0.1)
    y_pad = max(3, (y_max - y_min) * 0.12)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = max(0, y_min - y_pad), min(100, y_max + y_pad)

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def sy(value: float) -> float:
        return plot_bottom - (value - y_min) / (y_max - y_min) * plot_height

    frontier = pareto_front(points)
    frontier_names = {point.name for point in frontier}
    colors = {0: "#64748b", 1: "#2563eb", 2: "#16a34a"}
    ordered = sorted(points, key=lambda p: (p.iteration, -p.accuracy, p.tokens))
    identifiers = {point.name: f"I{point.iteration}-{index + 1}" for index, point in enumerate(ordered)}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f'<title>{escape(title)}</title>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#172033}.tick{font-size:13px;fill:#526070}.small{font-size:12px;fill:#667085}.label{font-size:12px;font-weight:600}</style>',
        f'<text x="{left}" y="40" font-size="24" font-weight="600">{escape(title)}</text>',
        f'<text x="{left}" y="67" class="small">Validation split (dev holdout) · higher accuracy and lower solver-token cost are better</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#9aa4b2"/>',
    ]
    for tick in range(int(y_min // 5 * 5), int(y_max // 5 * 5) + 6, 5):
        if y_min <= tick <= y_max:
            y = sy(tick)
            lines += [
                f'<line x1="{left}" y1="{y:.1f}" x2="{plot_right}" y2="{y:.1f}" stroke="#e4e7ec"/>',
                f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="tick">{tick}</text>',
            ]
    step = 500
    first_tick = int((x_min + step - 1) // step * step)
    for tick in range(first_tick, int(x_max) + 1, step):
        x = sx(tick)
        lines += [
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{plot_bottom}" stroke="#eef0f3"/>',
            f'<text x="{x:.1f}" y="{plot_bottom + 25}" text-anchor="middle" class="tick">{tick:,}</text>',
        ]
    lines += [
        f'<text x="{(left + plot_right) / 2:.1f}" y="{height - 35}" text-anchor="middle" font-size="15" font-weight="600">Solver input + output tokens per problem</text>',
        f'<text x="28" y="{(top + plot_bottom) / 2:.1f}" text-anchor="middle" transform="rotate(-90 28 {(top + plot_bottom) / 2:.1f})" font-size="15" font-weight="600">Accuracy (%)</text>',
    ]
    if len(frontier) > 1:
        path = " ".join(("M" if i == 0 else "L") + f" {sx(p.tokens):.1f} {sy(p.accuracy):.1f}" for i, p in enumerate(frontier))
        lines.append(f'<path d="{path}" fill="none" stroke="#dc2626" stroke-width="2.5"/>')
    for point in points:
        x, y = sx(point.tokens), sy(point.accuracy)
        color = colors.get(point.iteration, "#9333ea")
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}" stroke="#fff" stroke-width="1.5"><title>{escape(point.name)}: {point.accuracy:.1f}%, {point.tokens:,.0f} tokens/problem</title></circle>')
        if point.name in frontier_names:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="13" fill="none" stroke="#dc2626" stroke-width="4"/>')
        label_weight = "700" if point.name in frontier_names else "400"
        label_suffix = " · PARETO" if point.name in frontier_names else ""
        lines.append(f'<text x="{x + 12:.1f}" y="{y - 9:.1f}" class="label" style="font-weight:{label_weight};fill:{color}">{identifiers[point.name]}{label_suffix}</text>')
    legend_x = plot_right + 38
    lines += [
        f'<text x="{legend_x}" y="{top}" font-size="16" font-weight="600">Methods</text>',
        f'<text x="{legend_x}" y="{top + 24}" class="small">Red ring = Pareto-optimal</text>',
    ]
    for index, point in enumerate(ordered):
        y = top + 58 + index * 54
        color = colors.get(point.iteration, "#9333ea")
        weight = "600" if point.name in frontier_names else "400"
        lines += [
            f'<text x="{legend_x}" y="{y}" font-size="13" style="font-weight:{weight};fill:{color}">● {identifiers[point.name]}  {escape(point.name)}{"  · PARETO" if point.name in frontier_names else ""}</text>',
            f'<text x="{legend_x + 16}" y="{y + 19}" class="small">{point.accuracy:.1f}% · {point.tokens:,.0f} tokens/problem</text>',
        ]
    lines.append("</svg>")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--split",
        choices=("val", "dev"),
        default="val",
        help="Validation split to plot; 'dev' is accepted as an alias for 'val'",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    run_dir = root / "logs" / args.run_name
    points = load_points(run_dir, split=args.split)
    output = args.output or run_dir / "pareto_plot.svg"
    render_svg(points, output, f"Math harness cost–accuracy trade-off · {args.run_name}")
    print(f"Wrote {output}")
    for point in pareto_front(points):
        print(f"Pareto: {point.name} ({point.accuracy:.1f}%, {point.tokens:,.0f} tokens/problem)")


if __name__ == "__main__":
    main()
