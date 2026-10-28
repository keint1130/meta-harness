"""Plot baselines, candidates, and best-so-far accuracy by iteration.

Example:
    uv run python plot_evolution.py --show
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_SUMMARY = HERE / "logs" / "offline-1epoch-20iter" / "evolution_summary.jsonl"
BASELINE_SYSTEMS = ("no_memory", "fewshot_all")


def load_candidates(summary_path: Path, dataset: str | None = None) -> dict[int, list[dict[str, Any]]]:
    """Load candidate rows grouped by iteration."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dataset_results: dict[str, Any] | None = None
    if dataset is not None:
        results_path = summary_path.with_name("summary.json")
        try:
            all_results = json.loads(results_path.read_text(encoding="utf-8"))
            dataset_results = all_results[dataset]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Could not load dataset {dataset!r} from {results_path}: {exc}") from exc

    with summary_path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                iteration = int(row["iteration"])
                system = str(row.get("system", f"candidate_{line_number}"))
                if dataset_results is None:
                    accuracy = float(row["avg_val"])
                else:
                    accuracy = float(dataset_results[system]["accuracy"]) * 100
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid row at {summary_path}:{line_number}: {exc}") from exc

            if not math.isfinite(accuracy):
                raise ValueError(f"Non-finite avg_val at {summary_path}:{line_number}")

            grouped[iteration].append(
                {
                    "iteration": iteration,
                    "system": system,
                    "accuracy": accuracy,
                    "axis": str(row.get("axis", "unknown")),
                    "outcome": str(row.get("outcome", "")),
                }
            )

    if not grouped:
        raise ValueError(f"No candidate results found in {summary_path}")

    for iteration, rows in sorted(grouped.items()):
        if len(rows) != 2:
            warnings.warn(
                f"Iteration {iteration} has {len(rows)} candidates; expected 2.",
                stacklevel=2,
            )

    return dict(sorted(grouped.items()))


def load_baselines(summary_path: Path, dataset: str | None = None) -> list[dict[str, Any]]:
    """Load mean validation accuracy for the two baselines as iteration 0."""
    results_path = summary_path.with_name("summary.json")
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load baseline results from {results_path}: {exc}") from exc

    baselines: list[dict[str, Any]] = []
    for system in BASELINE_SYSTEMS:
        accuracies = []
        selected_results = [results[dataset]] if dataset is not None and dataset in results else results.values()
        if dataset is not None and dataset not in results:
            raise ValueError(f"Dataset {dataset!r} not found in {results_path}")
        for dataset_results in selected_results:
            if not isinstance(dataset_results, dict):
                continue
            result = dataset_results.get(system)
            if isinstance(result, dict) and isinstance(result.get("accuracy"), (int, float)):
                accuracies.append(float(result["accuracy"]) * 100)

        if not accuracies:
            raise ValueError(f"No validation results found for baseline {system!r}")

        baselines.append(
            {
                "iteration": 0,
                "system": system,
                "accuracy": sum(accuracies) / len(accuracies),
                "axis": "baseline",
                "outcome": "baseline",
            }
        )

    return baselines


def running_best_series(
    grouped: dict[int, list[dict[str, Any]]],
) -> tuple[list[int], list[float]]:
    """Return the cumulative best candidate accuracy at every iteration."""
    iterations: list[int] = []
    best_values: list[float] = []
    best_so_far = -math.inf

    for iteration, rows in grouped.items():
        best_so_far = max(best_so_far, *(row["accuracy"] for row in rows))
        iterations.append(iteration)
        best_values.append(best_so_far)

    return iterations, best_values


def plot_evolution(
    grouped: dict[int, list[dict[str, Any]]],
    output_path: Path,
    show: bool,
    dataset: str | None = None,
) -> None:
    """Create and save the evolution plot."""
    import matplotlib.pyplot as plt

    iterations, best_values = running_best_series(grouped)
    axis_styles = {
        "baseline": ("tab:purple", "^", "Baseline"),
        "exploitation": ("tab:blue", "o", "Candidate: exploitation"),
        "exploration": ("tab:orange", "s", "Candidate: exploration"),
        "unknown": ("tab:gray", "D", "Candidate: other"),
    }

    fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")

    plotted_axes: set[str] = set()
    offsets = (-0.09, 0.09)
    all_accuracies: list[float] = []
    for iteration, rows in grouped.items():
        for candidate_index, row in enumerate(rows):
            axis_name = row["axis"] if row["axis"] in axis_styles else "unknown"
            color, marker, label = axis_styles[axis_name]
            offset = offsets[candidate_index] if candidate_index < len(offsets) else 0
            ax.scatter(
                iteration + offset,
                row["accuracy"],
                color=color,
                marker=marker,
                s=58,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.7,
                label=label if axis_name not in plotted_axes else None,
                zorder=3,
            )
            plotted_axes.add(axis_name)
            all_accuracies.append(row["accuracy"])

            if iteration == 0:
                ax.annotate(
                    row["system"],
                    (iteration + offset, row["accuracy"]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                )

    ax.plot(
        iterations,
        best_values,
        color="tab:green",
        marker="o",
        linewidth=2.2,
        markersize=5,
        label="Best accuracy so far",
        zorder=2,
    )

    title_suffix = f" — {dataset}" if dataset is not None else ""
    ax.set_title(f"Meta-Harness validation accuracy by iteration{title_suffix}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Validation accuracy (%)" if dataset is not None else "Average validation accuracy (%)")
    ax.set_xticks(iterations)
    ax.set_xlim(min(iterations) - 0.6, max(iterations) + 0.6)

    values_for_limits = all_accuracies + best_values
    value_min, value_max = min(values_for_limits), max(values_for_limits)
    padding = max(2.0, (value_max - value_min) * 0.12)
    ax.set_ylim(max(0, value_min - padding), min(100, value_max + padding))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=3, loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"Saved plot to {output_path}")

    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Plot iteration-0 baselines, two candidate accuracies per iteration, " "and the running best.")
    )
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
            f"evolution_accuracy_{args.dataset.lower()}.svg" if args.dataset else "evolution_accuracy.svg"
        )
    )
    grouped = load_candidates(summary_path, args.dataset)
    if 0 in grouped:
        raise ValueError("Iteration 0 already exists in the evolution summary")
    grouped = {0: load_baselines(summary_path, args.dataset), **grouped}
    plot_evolution(grouped, output_path, args.show, args.dataset)


if __name__ == "__main__":
    main()
