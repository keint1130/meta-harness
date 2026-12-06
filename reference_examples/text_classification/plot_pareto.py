"""Plot validation accuracy against memory context length with a Pareto frontier.

Example:
    uv run python plot_pareto.py --show
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_SUMMARY = HERE / "logs" / "offline-1epoch-20iter" / "evolution_summary.jsonl"
BASELINE_SYSTEMS = ("no_memory", "fewshot_all")


def candidate_metadata(summary_path: Path) -> dict[str, dict[str, Any]]:
    """Return iteration metadata for every generated candidate."""
    candidates: dict[str, dict[str, Any]] = {}
    with summary_path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                name = str(row["system"])
                iteration = int(row["iteration"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid row at {summary_path}:{line_number}: {exc}") from exc
            candidates[name] = {"iteration": iteration, "baseline": False}
    return candidates


def load_points(summary_path: Path, dataset: str | None = None) -> list[dict[str, Any]]:
    """Aggregate accuracy and non-zero context length across datasets."""
    result_path = summary_path.with_name("summary.json")
    try:
        results = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load results from {result_path}: {exc}") from exc

    if not isinstance(results, dict) or not results:
        raise ValueError(f"No dataset results found in {result_path}")

    systems = candidate_metadata(summary_path)
    systems.update({name: {"iteration": 0, "baseline": True} for name in BASELINE_SYSTEMS})
    if dataset is not None:
        if dataset not in results:
            raise ValueError(f"Dataset {dataset!r} not found in {result_path}")
        selected_results = {dataset: results[dataset]}
    else:
        selected_results = results
    dataset_count = len(selected_results)
    points: list[dict[str, Any]] = []

    for name, metadata in systems.items():
        accuracies: list[float] = []
        context_lengths: list[float] = []
        for dataset_results in selected_results.values():
            if not isinstance(dataset_results, dict):
                continue
            result = dataset_results.get(name)
            if not isinstance(result, dict):
                continue
            accuracy = result.get("accuracy")
            context_length = result.get("memory_context_chars")
            if isinstance(accuracy, (int, float)):
                accuracies.append(float(accuracy) * 100)
            if isinstance(context_length, (int, float)) and context_length > 0:
                context_lengths.append(float(context_length))

        if not accuracies:
            warnings.warn(f"Skipping {name}: no accuracy results found.", stacklevel=2)
            continue
        complete = len(accuracies) == dataset_count
        if not complete:
            warnings.warn(
                f"{name} has results for {len(accuracies)}/{dataset_count} datasets; "
                "the plotted average is incomplete.",
                stacklevel=2,
            )

        points.append(
            {
                "system": name,
                "iteration": metadata["iteration"],
                "baseline": metadata["baseline"],
                "complete": complete,
                "accuracy": sum(accuracies) / len(accuracies),
                "context_len": (sum(context_lengths) / len(context_lengths) if context_lengths else 0.0),
            }
        )

    return points


def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return points not dominated on accuracy (higher) and context (lower)."""
    eligible_points = [point for point in points if point["complete"]]
    frontier = []
    for point in eligible_points:
        dominated = any(
            other["accuracy"] >= point["accuracy"]
            and other["context_len"] <= point["context_len"]
            and (other["accuracy"] > point["accuracy"] or other["context_len"] < point["context_len"])
            for other in eligible_points
            if other is not point
        )
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda point: point["context_len"])


def plot_pareto(
    points: list[dict[str, Any]],
    output_path: Path,
    show: bool,
    dataset: str | None = None,
    xscale: str = "log",
) -> None:
    """Create and save the accuracy/context Pareto plot."""
    import matplotlib.pyplot as plt

    baselines = [point for point in points if point["baseline"]]
    candidates = [point for point in points if not point["baseline"] and point["complete"]]
    incomplete = [point for point in points if not point["baseline"] and not point["complete"]]
    frontier = pareto_frontier(points)

    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")

    if candidates:
        ax.scatter(
            [point["context_len"] for point in candidates],
            [point["accuracy"] for point in candidates],
            color="tab:blue",
            marker="o",
            s=50,
            alpha=0.65,
            edgecolors="white",
            linewidths=0.6,
            zorder=2,
        )

    if incomplete:
        ax.scatter(
            [point["context_len"] for point in incomplete],
            [point["accuracy"] for point in incomplete],
            color="tab:blue",
            marker="x",
            s=65,
            linewidths=1.4,
            zorder=2,
        )

    ax.plot(
        [point["context_len"] for point in frontier],
        [point["accuracy"] for point in frontier],
        color="tab:green",
        linewidth=2.2,
        label="Pareto frontier",
        zorder=1,
    )

    if baselines:
        ax.scatter(
            [point["context_len"] for point in baselines],
            [point["accuracy"] for point in baselines],
            color="tab:purple",
            marker="^",
            s=95,
            edgecolors="white",
            linewidths=0.8,
            label="Baseline",
            zorder=4,
        )

    labeled_names = {point["system"] for point in frontier}
    labeled_names.update(point["system"] for point in baselines)
    labeled_names.update(point["system"] for point in incomplete)
    for point in points:
        if point["system"] not in labeled_names:
            continue
        ax.annotate(
            point["system"] + (" (incomplete)" if not point["complete"] else ""),
            (point["context_len"], point["accuracy"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )

    title_suffix = f" — {dataset}" if dataset is not None else ""
    ax.set_title(f"Validation accuracy vs. memory context length{title_suffix}")
    ax.set_xlabel(
        "Memory context length (characters)" if dataset is not None else "Average memory context length (characters)"
    )
    ax.set_ylabel("Validation accuracy (%)" if dataset is not None else "Average validation accuracy (%)")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="lower right")

    x_values = [point["context_len"] for point in points]
    y_values = [point["accuracy"] for point in points]
    y_padding = max(2.0, (max(y_values) - min(y_values)) * 0.10)
    if xscale == "log":
        if any(value <= 0 for value in x_values):
            raise ValueError("Logarithmic context axis requires positive context lengths; use --xscale linear for zero context.")
        ax.set_xscale("log")
        factor = max(1.15, (max(x_values) / min(x_values)) ** 0.07)
        ax.set_xlim(min(x_values) / factor, max(x_values) * factor)
        ax.set_xlabel(ax.get_xlabel() + " [log scale]")
    else:
        x_padding = max(500.0, (max(x_values) - min(x_values)) * 0.07)
        ax.set_xlim(max(0, min(x_values) - x_padding), max(x_values) + x_padding)
    ax.set_ylim(max(0, min(y_values) - y_padding), min(100, max(y_values) + y_padding))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"Saved plot to {output_path}")
    print("Pareto frontier:")
    for point in frontier:
        print(f"  {point['system']}: accuracy={point['accuracy']:.1f}%, " f"context_len={point['context_len']:.0f}")

    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot candidate accuracy/context trade-offs and Pareto frontier.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help=f"Evolution summary JSONL (default: {DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Plot one dataset from summary.json instead of the cross-dataset average.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="PNG output path (default: next to the summary file)",
    )
    parser.add_argument(
        "--xscale",
        choices=("linear", "log"),
        default="log",
        help="Context axis scale (default: log; use linear to restore the original view).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive plot window after saving the PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_path = args.summary.resolve()
    output_path = (
        args.output.resolve()
        if args.output is not None
        else summary_path.with_name(
            f"accuracy_context_pareto_{args.dataset.lower()}.svg" if args.dataset else "accuracy_context_pareto.svg"
        )
    )
    plot_pareto(
        load_points(summary_path, args.dataset),
        output_path,
        args.show,
        args.dataset,
        args.xscale,
    )


if __name__ == "__main__":
    main()
