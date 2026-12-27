"""Overlay one seed's algorithms using a benchmark's complete empirical reference."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from uav_city_data.baselines.io import load_result, read_json, save_json
from uav_city_data.baselines.metrics import hypervolume, igd, points

LABELS = ("Makespan (s)", "Total energy (J)", "Total risk")
ALGORITHM_LABELS = {"nsga2": "NSGA-II", "moead_aco": "MOEA/D-ACO", "mpmo_acs": "MPMO-ACS"}


def plot_seed_comparison(
    directory,
    *,
    seed=0,
    mode="evaluations",
    algorithms=None,
    output_dir=None,
    dpi=180,
    formats=("png", "pdf"),
    show_reference=False,
):
    """Read one instance directory; never rebuild its reference from selected runs.

    Metrics are recomputed with saved global scales and checked against metrics.json.
    Returns the manifest also saved beside the figures. Input results and aggregate
    metrics are read-only. Missing/stale files fail rather than silently changing R.
    """
    if dpi <= 0 or mode not in {"evaluations", "time"}:
        raise ValueError("Require positive dpi and mode evaluations or time")
    formats = tuple(dict.fromkeys(formats))
    if not formats or not set(formats) <= {"png", "pdf", "svg"}:
        raise ValueError("Formats must be png, pdf or svg")
    directory = Path(directory).resolve()
    reference_path = directory / "reference_front.json"
    reference = read_json(reference_path)
    if reference.get("type") != "empirical_nondominated_union_of_final_archives":
        raise ValueError("Expected the benchmark's empirical reference_front.json")
    reference_front = points(reference["front"])
    if not len(reference_front):
        raise ValueError("No feasible reference front to plot")
    lower, scale, hv_reference = (
        np.asarray(reference[key], dtype=float)
        for key in ("lower", "scale", "hv_reference_normalized")
    )
    if any(
        x.shape != (3,) or not np.isfinite(x).all() for x in (lower, scale, hv_reference)
    ) or np.any(scale <= 0):
        raise ValueError("Invalid saved normalization or HV reference")
    normalized_reference = (reference_front - lower) / scale
    metric_rows = read_json(directory / "metrics.json").get("runs", [])
    catalog = reference.get("source_runs", metric_rows)
    available = list(dict.fromkeys(row["algorithm"] for row in catalog if row["mode"] == mode))
    algorithms = list(dict.fromkeys(available if algorithms is None else algorithms))
    if not algorithms or not set(algorithms) <= set(available):
        raise ValueError(f"No matching algorithms for mode {mode}; available: {available}")
    selected = []
    for algorithm in algorithms:
        matches = [
            row
            for row in metric_rows
            if (row["algorithm"], row["mode"], row["seed"]) == (algorithm, mode, seed)
        ]
        sources = [
            row
            for row in catalog
            if (row["algorithm"], row["mode"], row["seed"]) == (algorithm, mode, seed)
        ]
        if len(matches) != 1 or len(sources) != 1:
            raise ValueError(f"Missing or duplicate run: {algorithm}, {mode}, seed={seed}")
        path = directory / sources[0].get("result_file", f"{mode}/{algorithm}_seed{seed}.json")
        result = load_result(path)
        if (result.get("algorithm"), result.get("seed")) != (algorithm, seed):
            raise ValueError(f"Result algorithm/seed disagrees with selection: {path}")
        if result["evaluations"] != matches[0]["evaluations"]:
            raise ValueError(f"Result changed since the comparison: {path}")
        front = points(result["pareto_front"])
        score = {
            "algorithm": algorithm,
            "mode": mode,
            "seed": seed,
            "evaluations": result["evaluations"],
            "pareto_size": len(front),
            "HV": hypervolume((front - lower) / scale, hv_reference),
            "IGD": igd((front - lower) / scale, normalized_reference) if len(front) else None,
        }
        for key in ("HV", "IGD"):
            saved = matches[0][key]
            if (score[key] is None) != (saved is None) or (
                saved is not None and not np.isclose(score[key], saved, rtol=1e-10, atol=1e-12)
            ):
                raise ValueError(f"Saved {key} disagrees with the global reference: {path}")
        selected.append({"front": front, "metrics": score, "result_file": str(path)})
        del result

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir).resolve() if output_dir else directory / "seed_comparison"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"seed{seed}_{mode}"
    title = f"{directory.name} | seed {seed} | {mode}"
    colors = plt.get_cmap("tab10")
    markers = ("o", "^", "s", "D", "v", "P", "X")
    figure3d = plt.figure(figsize=(9, 7), constrained_layout=True)
    axis3d = figure3d.add_subplot(projection="3d")
    figure2d, axes2d = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    pairs = ((0, 1), (0, 2), (1, 2))
    try:
        if show_reference:
            axis3d.scatter(
                *reference_front.T, color="0.65", s=10, alpha=0.35, label="Reference (all runs)"
            )
            for axis, (x, y) in zip(axes2d, pairs):
                axis.scatter(
                    reference_front[:, x],
                    reference_front[:, y],
                    color="0.65",
                    s=10,
                    alpha=0.35,
                    label="Reference (all runs)",
                )
        for index, item in enumerate(selected):
            front, score = item["front"], item["metrics"]
            label = (
                f"{ALGORITHM_LABELS.get(score['algorithm'], score['algorithm'])} (n={len(front)})"
            )
            style = {
                "color": colors(index % 10),
                "marker": markers[index % len(markers)],
                "s": 26,
                "alpha": 0.85,
                "label": label,
            }
            axis3d.scatter(*front.T, **style)
            for axis, (x, y) in zip(axes2d, pairs):
                axis.scatter(front[:, x], front[:, y], **style)
        axis3d.set(xlabel=LABELS[0], ylabel=LABELS[1], zlabel=LABELS[2], title=title)
        axis3d.legend(fontsize=9)
        for axis, (x, y) in zip(axes2d, pairs):
            axis.set(xlabel=LABELS[x], ylabel=LABELS[y])
            axis.grid(alpha=0.2)
        handles, labels = axes2d[0].get_legend_handles_labels()
        figure2d.legend(
            handles, labels, loc="outside lower center", ncol=min(len(handles), 4), fontsize=9
        )
        figure2d.suptitle(title)
        artifacts = []
        for suffix in formats:
            for dimension, figure in (("3d", figure3d), ("2d", figure2d)):
                path = output / f"pareto_{stem}_{dimension}.{suffix}"
                figure.savefig(path, dpi=dpi)
                artifacts.append(path.name)
    finally:
        plt.close(figure3d)
        plt.close(figure2d)
    csv_path = output / f"{stem}_metrics.csv"
    scores = [item["metrics"] for item in selected]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    manifest = {
        "seed": seed,
        "mode": mode,
        "algorithms": algorithms,
        "reference_front": str(reference_path),
        "reference_run_count": reference.get("run_count", len(catalog)),
        "reference_point_count": len(reference_front),
        "lower": lower,
        "scale": scale,
        "hv_reference_normalized": hv_reference,
        "show_reference": show_reference,
        "dpi": dpi,
        "formats": formats,
        "selected_runs": [
            {key: value for key, value in item.items() if key != "front"} for item in selected
        ],
        "plots": artifacts,
        "metrics_csv": csv_path.name,
    }
    save_json(output / f"{stem}_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="One instance directory produced by benchmark-baselines"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("evaluations", "time"), default="evaluations")
    parser.add_argument(
        "--algorithms", nargs="+", help="Defaults to all algorithms in the selected mode"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"]
    )
    parser.add_argument(
        "--show-reference", action="store_true", help="Overlay the full empirical reference in grey"
    )
    args = parser.parse_args()
    try:
        manifest = plot_seed_comparison(
            args.directory,
            seed=args.seed,
            mode=args.mode,
            algorithms=args.algorithms,
            output_dir=args.output_dir,
            dpi=args.dpi,
            formats=args.formats,
            show_reference=args.show_reference,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(
        f"seed={args.seed}; reference from {manifest['reference_run_count']} runs, "
        f"{manifest['reference_point_count']} points; saved {len(manifest['plots'])} plots"
    )
    for item in manifest["selected_runs"]:
        score = item["metrics"]
        print(f"{score['algorithm']}: HV={score['HV']:.8g}, IGD={score['IGD']}")


if __name__ == "__main__":
    main()
