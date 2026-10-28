"""Overlay dataset-specific evolution and Pareto plots from two runs.

Example:
    uv run python plot_compare_runs.py --dataset LawBench
"""

from __future__ import annotations

import argparse
from pathlib import Path

from plot_evolution import load_baselines, load_candidates, running_best_series
from plot_pareto import load_points, pareto_frontier

HERE = Path(__file__).resolve().parent
DEFAULT_SUMMARY_A = HERE / "logs" / "offline-1epoch-20iter" / "evolution_summary.jsonl"
DEFAULT_SUMMARY_B = HERE / "logs" / "lawbench-offline-20iter" / "evolution_summary.jsonl"
DEFAULT_OUTPUT_DIR = HERE / "logs" / "lawbench-run-comparison"


def plot_evolution_comparison(
    summary_a: Path,
    summary_b: Path,
    label_a: str,
    label_b: str,
    dataset: str,
    output_path: Path,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    grouped_a = load_candidates(summary_a, dataset)
    grouped_b = load_candidates(summary_b, dataset)
    baselines = load_baselines(summary_a, dataset)
    runs = [
        (label_a, grouped_a, "tab:blue", "o", "-", (-0.14, -0.04)),
        (label_b, grouped_b, "tab:orange", "s", "--", (0.04, 0.14)),
    ]

    fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
    all_values = [row["accuracy"] for row in baselines]

    for baseline_index, row in enumerate(baselines):
        ax.scatter(
            -0.05 + baseline_index * 0.1,
            row["accuracy"],
            color="tab:purple",
            marker="^",
            s=80,
            edgecolors="white",
            linewidths=0.7,
            label="Baselines" if baseline_index == 0 else None,
            zorder=4,
        )
        ax.annotate(
            row["system"],
            (-0.05 + baseline_index * 0.1, row["accuracy"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    for label, grouped, color, marker, line_style, offsets in runs:
        for iteration, rows in grouped.items():
            for candidate_index, row in enumerate(rows):
                offset = offsets[min(candidate_index, len(offsets) - 1)]
                ax.scatter(
                    iteration + offset,
                    row["accuracy"],
                    color=color,
                    marker=marker,
                    s=48,
                    alpha=0.55,
                    edgecolors="white",
                    linewidths=0.6,
                    label=f"{label}: candidates" if iteration == min(grouped) and candidate_index == 0 else None,
                    zorder=2,
                )
                all_values.append(row["accuracy"])

        with_baselines = {0: baselines, **grouped}
        iterations, best_values = running_best_series(with_baselines)
        ax.plot(
            iterations,
            best_values,
            color=color,
            linestyle=line_style,
            marker=marker,
            linewidth=2.2,
            markersize=4.5,
            label=f"{label}: best so far",
            zorder=3,
        )
        all_values.extend(best_values)

    max_iteration = max(max(grouped_a), max(grouped_b))
    padding = max(2.0, (max(all_values) - min(all_values)) * 0.12)
    ax.set_title(f"Validation accuracy by iteration — {dataset}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_xticks(range(max_iteration + 1))
    ax.set_xlim(-0.6, max_iteration + 0.6)
    ax.set_ylim(max(0, min(all_values) - padding), min(100, max(all_values) + padding))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=2, loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"Saved plot to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_pareto_comparison(
    summary_a: Path,
    summary_b: Path,
    label_a: str,
    label_b: str,
    dataset: str,
    output_path: Path,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    points_a = load_points(summary_a, dataset)
    points_b = load_points(summary_b, dataset)
    frontier_a = pareto_frontier(points_a)
    frontier_b = pareto_frontier(points_b)
    baselines = [point for point in points_a if point["baseline"]]
    runs = [
        (label_a, points_a, frontier_a, "tab:blue", "o", "-"),
        (label_b, points_b, frontier_b, "tab:orange", "s", "--"),
    ]

    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    all_points = baselines.copy()
    for label, points, frontier, color, marker, line_style in runs:
        candidates = [point for point in points if not point["baseline"]]
        all_points.extend(candidates)
        ax.scatter(
            [point["context_len"] for point in candidates],
            [point["accuracy"] for point in candidates],
            color=color,
            marker=marker,
            s=46,
            alpha=0.45,
            edgecolors="white",
            linewidths=0.6,
            label=f"{label}: candidates",
            zorder=2,
        )
        ax.plot(
            [point["context_len"] for point in frontier],
            [point["accuracy"] for point in frontier],
            color=color,
            linestyle=line_style,
            linewidth=2.3,
            marker=marker,
            markersize=4.5,
            label=f"{label}: Pareto frontier",
            zorder=3,
        )
        annotation_offset = (6, -13) if color == "tab:blue" else (6, 7)
        for point in frontier:
            if point["baseline"]:
                continue
            ax.annotate(
                point["system"],
                (point["context_len"], point["accuracy"]),
                xytext=annotation_offset,
                textcoords="offset points",
                fontsize=8,
                color=color,
            )

    ax.scatter(
        [point["context_len"] for point in baselines],
        [point["accuracy"] for point in baselines],
        color="tab:purple",
        marker="^",
        s=90,
        edgecolors="white",
        linewidths=0.8,
        label="Baselines",
        zorder=4,
    )
    for point in baselines:
        ax.annotate(
            point["system"],
            (point["context_len"], point["accuracy"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )

    x_values = [point["context_len"] for point in all_points]
    y_values = [point["accuracy"] for point in all_points]
    x_padding = max(500.0, (max(x_values) - min(x_values)) * 0.07)
    y_padding = max(2.0, (max(y_values) - min(y_values)) * 0.10)
    ax.set_title(f"Accuracy–context Pareto comparison — {dataset}")
    ax.set_xlabel("Memory context length (characters)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_xlim(max(0, min(x_values) - x_padding), max(x_values) + x_padding)
    ax.set_ylim(max(0, min(y_values) - y_padding), min(100, max(y_values) + y_padding))
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncols=2, loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"Saved plot to {output_path}")
    for label, _, frontier, _, _, _ in runs:
        names = ", ".join(point["system"] for point in frontier)
        print(f"{label} frontier: {names}")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-a", type=Path, default=DEFAULT_SUMMARY_A)
    parser.add_argument("--summary-b", type=Path, default=DEFAULT_SUMMARY_B)
    parser.add_argument("--label-a", default="All-dataset run")
    parser.add_argument("--label-b", default="LawBench-only run")
    parser.add_argument("--dataset", default="LawBench")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    slug = args.dataset.lower()
    plot_evolution_comparison(
        args.summary_a.resolve(),
        args.summary_b.resolve(),
        args.label_a,
        args.label_b,
        args.dataset,
        output_dir / f"evolution_comparison_{slug}.svg",
        args.show,
    )
    plot_pareto_comparison(
        args.summary_a.resolve(),
        args.summary_b.resolve(),
        args.label_a,
        args.label_b,
        args.dataset,
        output_dir / f"pareto_comparison_{slug}.svg",
        args.show,
    )


if __name__ == "__main__":
    main()
