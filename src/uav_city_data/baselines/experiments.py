"""Single-run and repeated benchmark CLIs; metrics are computed after search."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from uav_city_data.paths import ROOT
from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, RESULT_SCHEMA_VERSION, MODEL_NAME

from .api import solve_baseline
from .registry import list_algorithms
from .io import jsonable, save_json, load_instance
from .common import AssignmentProblem, OBJECTIVES, SearchBudget
from .metrics import hypervolume, igd, nondominated, points, replay

BENCHMARK = ROOT / "data/processed/muta/benchmark"
DEFAULT_INSTANCES = [
    BENCHMARK / "B01_Manhattan_m20_n4_l2.json",
    BENCHMARK / "B07_San_Francisco_m100_n20_l4.json",
]


def _graph_arguments(parser):
    parser.add_argument("--grid-step", type=float, default=10.0)
    parser.add_argument(
        "--building-buffer-m",
        type=float,
        default=1.0,
        help="Horizontal building buffer for the upper layer (m)",
    )
    parser.add_argument(
        "--low-building-buffer-m",
        type=float,
        default=0.0,
        help="Horizontal building buffer for the lower layer (m)",
    )
    parser.add_argument(
        "--exclude-boundary-buildings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude clipped boundary buildings on both layers",
    )
    parser.add_argument("--height-margin-m", type=float, default=2.0)
    parser.add_argument("--max-turn-deg", type=float, default=45.0)
    parser.add_argument("--min-turn-radius-m", type=float, default=10.0)


def _graph_options(args):
    return {
        name: getattr(args, name)
        for name in (
            "grid_step",
            "building_buffer_m",
            "low_building_buffer_m",
            "exclude_boundary_buildings",
            "height_margin_m",
            "max_turn_deg",
            "min_turn_radius_m",
        )
    }


def main():
    parser = argparse.ArgumentParser(description="Run one MUTA multiobjective baseline")
    parser.add_argument("--algorithm", choices=list_algorithms(), required=True)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--config", type=Path, help="JSON object of this algorithm's config fields")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-evaluations", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    _graph_arguments(parser)
    args = parser.parse_args()
    instance, city, provenance = load_instance(args.instance, args.environment)
    config = json.loads(args.config.read_text()) if args.config else None
    evaluations = args.max_evaluations
    if evaluations is None and args.max_seconds is None:
        evaluations = 10000
    start = perf_counter()
    result = solve_baseline(
        args.algorithm,
        instance,
        city,
        config=config,
        budget=SearchBudget(evaluations, args.max_seconds),
        seed=args.seed,
        **_graph_options(args),
    )
    result.update(
        provenance=provenance,
        graph_options=_graph_options(args),
        total_seconds=perf_counter() - start,
    )
    save_json(args.output, result)
    print(
        f"{args.algorithm}: evaluations={result['evaluations']}, "
        f"nondominated={len(result['solutions'])}, "
        f"search_seconds={result['search_seconds']:.3f}; {args.output}"
    )


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(jsonable(rows))


def _convergence(result, lower, span, reference_front, hv_reference):
    records = []
    for event, front in replay(result["history"]):
        normalized = (front - lower) / span
        best = front.min(axis=0)
        records.append(
            {
                "evaluations": event["evaluations"],
                "seconds": event["seconds"],
                "HV": hypervolume(normalized, hv_reference),
                "IGD": igd(normalized, reference_front),
                **dict(zip(OBJECTIVES, best)),
                "archive_size": len(front),
            }
        )
    return records


def _plots(directory, runs, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = ("HV", "IGD", *OBJECTIVES, "archive_size")
    for mode in sorted({run["mode"] for run in runs}):
        subset = [(run, metric) for run, metric in zip(runs, metrics) if run["mode"] == mode]
        coordinate = "evaluations" if mode == "evaluations" else "seconds"
        limit = max(
            (
                run["result"]["evaluations"]
                if coordinate == "evaluations"
                else run["result"]["search_seconds"]
            )
            for run, _ in subset
        )
        grid = np.linspace(0, limit, 151)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        for algorithm in sorted({run["algorithm"] for run, _ in subset}):
            selected = [(run, metric) for run, metric in subset if run["algorithm"] == algorithm]
            for axis, column in zip(axes.ravel(), columns):
                samples = []
                for run, metric in selected:
                    trace = metric["convergence"]
                    x = np.array([row[coordinate] for row in trace])
                    y = np.array([row[column] for row in trace])
                    indices = np.searchsorted(x, grid, side="right") - 1
                    baseline = 0.0 if column in {"HV", "archive_size"} else np.nan
                    curve = np.full(len(grid), baseline)
                    valid = indices >= 0
                    curve[valid] = y[indices[valid]]
                    samples.append(curve)
                samples = np.array(samples)
                valid_count = np.isfinite(samples).sum(axis=0)
                mean = np.divide(
                    np.nansum(samples, axis=0),
                    valid_count,
                    out=np.full(len(grid), np.nan),
                    where=valid_count > 0,
                )
                variance = np.divide(
                    np.nansum((samples - mean) ** 2, axis=0),
                    valid_count,
                    out=np.zeros(len(grid)),
                    where=valid_count > 0,
                )
                (line,) = axis.plot(grid, mean, label=algorithm, drawstyle="steps-post")
                deviation = np.sqrt(variance)
                axis.fill_between(
                    grid,
                    mean - deviation,
                    mean + deviation,
                    color=line.get_color(),
                    alpha=0.12,
                    step="post",
                )
        for axis, column in zip(axes.ravel(), columns):
            axis.set(xlabel=coordinate, ylabel=column)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        fig.savefig(directory / f"convergence_{mode}.png", dpi=160)
        plt.close(fig)
    fig = plt.figure(figsize=(8, 6), constrained_layout=True)
    axis = fig.add_subplot(projection="3d")
    for algorithm in sorted({run["algorithm"] for run in runs}):
        fronts = [
            points(run["result"]["pareto_front"]) for run in runs if run["algorithm"] == algorithm
        ]
        front = nondominated(np.vstack(fronts))
        if len(front):
            axis.scatter(*front.T, label=algorithm, s=16)
    axis.set(xlabel="Makespan (s)", ylabel="Energy (J)", zlabel="Risk")
    axis.legend()
    fig.savefig(directory / "pareto_fronts.png", dpi=160)
    plt.close(fig)


def summarize(directory, runs, *, make_plots=True, plot_seeds=None):
    """Use the same empirical reference and scale for all runs of one instance."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    finals = [points(run["result"]["pareto_front"]) for run in runs]
    reference = nondominated(np.vstack(finals))
    if not len(reference):
        save_json(directory / "metrics.json", {"status": "no_feasible_solution", "runs": runs})
        return []
    events = [event["added"] for run in runs for event in run["result"]["history"]]
    pool = np.vstack([*finals, np.array(events).reshape(-1, 3)])
    lower, upper = pool.min(axis=0), pool.max(axis=0)
    span = np.where(upper > lower, upper - lower, 1.0)
    reference_normalized = (reference - lower) / span
    hv_reference = np.full(3, 1.1)
    save_json(
        directory / "reference_front.json",
        {
            "type": "empirical_nondominated_union_of_final_archives",
            "objectives": OBJECTIVES,
            "front": reference,
            "lower": lower,
            "upper": upper,
            "scale": span,
            "hv_reference_normalized": hv_reference,
            "run_count": len(runs),
            "source_runs": [
                {
                    "algorithm": run["algorithm"],
                    "mode": run["mode"],
                    "seed": run["seed"],
                    **run.get("source", {}),
                }
                for run in runs
            ],
            "reference_pool": "all final Pareto fronts from the listed source_runs; duplicates removed",
            "normalization_pool": "all final fronts and archive admission events from the listed source_runs",
        },
    )
    rows, metrics = [], []
    for run, front in zip(runs, finals):
        result = run["result"]
        normalized = (front - lower) / span
        row = {
            "algorithm": run["algorithm"],
            "mode": run["mode"],
            "seed": run["seed"],
            "evaluations": result["evaluations"],
            "search_seconds": result["search_seconds"],
            "feasible_evaluations": result["feasible_evaluations"],
            "pareto_size": len(front),
            "HV": hypervolume(normalized, hv_reference),
            "IGD": igd(normalized, reference_normalized) if len(front) else None,
        }
        rows.append(row)
        trace = _convergence(result, lower, span, reference_normalized, hv_reference)
        metrics.append({**row, "convergence": trace})
        _write_csv(
            directory / f"{run['mode']}_{run['algorithm']}_seed{run['seed']}_trace.csv", trace
        )
    _write_csv(directory / "runs.csv", rows)
    save_json(directory / "metrics.json", {"runs": metrics})
    aggregates = []
    for mode, algorithm in sorted({(r["mode"], r["algorithm"]) for r in rows}):
        group = [r for r in rows if (r["mode"], r["algorithm"]) == (mode, algorithm)]
        row = {
            "mode": mode,
            "algorithm": algorithm,
            "runs": len(group),
            "successful_runs": sum(r["pareto_size"] > 0 for r in group),
        }
        for column in ("HV", "IGD", "evaluations", "search_seconds", "pareto_size"):
            values = [r[column] for r in group if r[column] is not None]
            row[column + "_mean"] = float(np.mean(values)) if values else None
            row[column + "_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)
            )
        aggregates.append(row)
    _write_csv(directory / "summary.csv", aggregates)
    if make_plots:
        _plots(directory, runs, metrics)
        if plot_seeds:
            from uav_city_data.visualization.plot_baseline_comparison import plot_seed_comparison

            for mode in sorted({run["mode"] for run in runs}):
                for seed in dict.fromkeys(plot_seeds):
                    plot_seed_comparison(directory, seed=seed, mode=mode)
    return rows


def benchmark_main():
    parser = argparse.ArgumentParser(description="Compare MUTA baselines with repeated seeded runs")
    parser.add_argument("--instances", nargs="+", type=Path, default=DEFAULT_INSTANCES)
    parser.add_argument(
        "--algorithms", nargs="+", choices=list_algorithms(), default=list(list_algorithms())
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--modes", nargs="+", choices=("evaluations", "time"), default=["evaluations"]
    )
    parser.add_argument("--max-evaluations", type=int, default=10000)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument(
        "--configs", type=Path, help="JSON mapping algorithm names to config objects"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--plot-seeds",
        type=int,
        nargs="+",
        help="Also overlay algorithms for each selected seed using the full reference front",
    )
    _graph_arguments(parser)
    args = parser.parse_args()
    if args.plot_seeds and (args.no_plots or not set(args.plot_seeds) <= set(args.seeds)):
        parser.error("--plot-seeds must be among --seeds and cannot be combined with --no-plots")
    if not args.no_plots:
        import importlib.util

        if importlib.util.find_spec("matplotlib") is None:
            parser.error("Plots require matplotlib; install .[plots] or pass --no-plots")
    configs = json.loads(args.configs.read_text()) if args.configs else {}
    unknown = set(configs) - set(list_algorithms())
    if unknown:
        parser.error(f"Unknown algorithms in config: {sorted(unknown)}")
    options = _graph_options(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        args.output_dir / "experiment.json",
        {
            "instances": list(map(str, args.instances)),
            "algorithms": args.algorithms,
            "seeds": args.seeds,
            "modes": args.modes,
            "configs": configs,
            "max_evaluations": args.max_evaluations,
            "max_seconds": args.max_seconds,
            "plot_seeds": args.plot_seeds,
            "graph_options": options,
            "schema_version": RESULT_SCHEMA_VERSION,
            "instance_schema_version": INSTANCE_SCHEMA_VERSION,
            "model": MODEL_NAME,
            "budget_accounting": "one returned candidate assessment counts once, including infeasible results; "
            "search includes cold lazy path/metric cache and alliance enumeration; "
            "shared graph construction and final materialization/core validation excluded",
        },
    )
    for path in args.instances:
        instance, city, provenance = load_instance(path)
        print(f"Building shared graphs: {path.name}", flush=True)
        started = perf_counter()
        prepared = AssignmentProblem(instance, city, **options)
        preparation_seconds = perf_counter() - started
        directory = args.output_dir / path.stem
        runs = []
        for mode in dict.fromkeys(args.modes):
            budget = (
                SearchBudget(args.max_evaluations, None)
                if mode == "evaluations"
                else SearchBudget(None, args.max_seconds)
            )
            for seed in dict.fromkeys(args.seeds):
                # Rotate order by seed; each run has a cold, private route cache.
                names = list(dict.fromkeys(args.algorithms))
                offset = seed % len(names)
                names = names[offset:] + names[:offset]
                for algorithm in names:
                    print(f"{path.stem}: {mode}, {algorithm}, seed={seed}", flush=True)
                    config = configs.get(algorithm, {})
                    result = solve_baseline(
                        algorithm,
                        instance,
                        city,
                        config=config,
                        budget=budget,
                        seed=seed,
                        prebuilt_graphs=prepared.graphs,
                    )
                    result.update(
                        provenance=provenance,
                        graph_options=options,
                        shared_graph_preparation_seconds=preparation_seconds,
                    )
                    result_file = directory / mode / f"{algorithm}_seed{seed}.json"
                    save_json(result_file, result)
                    # Complete paths remain on disk; only statistics stay resident across runs.
                    statistics = {
                        key: result[key]
                        for key in (
                            "pareto_front",
                            "history",
                            "evaluations",
                            "feasible_evaluations",
                            "search_seconds",
                        )
                    }
                    runs.append(
                        {
                            "algorithm": algorithm,
                            "mode": mode,
                            "seed": seed,
                            "result": statistics,
                            "source": {
                                "result_file": result_file.relative_to(directory).as_posix()
                            },
                        }
                    )
                    print(
                        f"  {result['evaluations']} evaluations, {len(result['solutions'])} Pareto, "
                        f"{result['search_seconds']:.2f}s",
                        flush=True,
                    )
                    del result
        summarize(directory, runs, make_plots=not args.no_plots, plot_seeds=args.plot_seeds)
        print(f"Metrics saved: {directory}", flush=True)


if __name__ == "__main__":
    main()
