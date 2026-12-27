#!/usr/bin/env python3
"""Plot paired 100% stacked height-source bars, with default at the top.

uav-city plot-height-ratios
Denominator: all building_features, including water; exports counts and percentages.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from uav_city_data.visualization.plot_height_supplement_common import (
    ROOT,
    METHODS,
    COLORS,
    load_json,
    translated_city,
    counts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--translate-dir", type=Path, default=ROOT / "data/interim/height_supplement"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/height_supplement")
    parser.add_argument("--cities", nargs="+", help="Optional city names in display order")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--buildings-only",
        action="store_true",
        help="Exclude water from both counts and denominator",
    )
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=("png", "pdf"))
    args = parser.parse_args()
    methods = tuple(m for m in METHODS if not args.buildings_only or m != "water")
    cities = args.cities or [
        "Manhattan",
        "Barcelona",
        "Paris",
        "Japan",
        "Singapore",
        "Shenzhen",
        "San_Francisco",
    ]
    values, rows = [], []
    for city in cities:
        directory = args.translate_dir / city
        if (directory / "report.json").is_file():
            before, after, _ = translated_city(directory)
        else:
            before = after = load_json(args.data_dir / city / f"{city}_reference_map.json")
        pair = []
        for stage, data in [("Before", before), ("After", after)]:
            all_counts = counts(data)
            numbers = {m: all_counts[m] for m in methods}
            total = sum(numbers.values())
            pair.append(numbers)
            for method in methods:
                rows.append(
                    dict(
                        city=city,
                        stage=stage,
                        method=method,
                        count=numbers[method],
                        total=total,
                        percentage=100 * numbers[method] / total,
                    )
                )
        values.append(pair)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(10, len(cities) * 1.65), 6.2))
    x = np.arange(len(cities))
    for index, stage in enumerate(["Before", "After"]):
        positions = x + (-0.19 if index == 0 else 0.19)
        bottom = np.zeros(len(cities))
        # Reverse the requested legend order to place default at the very top.
        for method in reversed(methods):
            heights = np.array(
                [100 * pair[index][method] / sum(pair[index].values()) for pair in values]
            )
            ax.bar(
                positions,
                heights,
                0.34,
                bottom=bottom,
                color=COLORS[method],
                edgecolor="white",
                linewidth=0.45,
            )
            for position, height, base in zip(positions, heights, bottom):
                if height >= 5:
                    ax.text(
                        position,
                        base + height / 2,
                        f"{height:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#17202a",
                    )
            bottom += heights
        for position in positions:
            ax.text(position, -2.2, stage, ha="center", va="top", fontsize=8)
    ax.set_xticks(x, [c.replace("_", " ") for c in cities])
    ax.tick_params(axis="x", length=0, pad=28)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20), [f"{n}%" for n in range(0, 101, 20)])
    ax.set_ylabel(
        "Share of building records (%)" if args.buildings_only else "Share of all map features (%)"
    )
    ax.set_title("Building height sources before and after supplementation", pad=46)
    ax.legend(
        handles=[Patch(facecolor=COLORS[m], label=m) for m in methods],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=5,
        frameon=False,
    )
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.015,
        (
            "Water features excluded."
            if args.buildings_only
            else "Each bar includes buildings and water. Unchanged cities retain identical Before / After bars."
        ),
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for extension in args.formats:
        path = args.output_dir / f"height_source_ratios.{extension}"
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)
    with (args.output_dir / "height_source_ratios.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
