"""Rebuild a comparison from saved runs without invoking any solver."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiments import summarize
from .io import load_result
from .registry import list_algorithms


def load_runs(directory, *, algorithms, seeds, modes):
    """Require the entire selected algorithm × seed × mode matrix before writing."""
    directory = Path(directory)
    selections = [
        (algorithm, seed, mode, directory / mode / f"{algorithm}_seed{seed}.json")
        for mode in dict.fromkeys(modes)
        for seed in dict.fromkeys(seeds)
        for algorithm in dict.fromkeys(algorithms)
    ]
    if not selections:
        raise ValueError("Select at least one algorithm, seed and mode")
    missing = [str(path) for _, _, _, path in selections if not path.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} selected result files:\n" + "\n".join(missing))
    runs, identity, budgets, configs = [], None, {}, {}
    for algorithm, seed, mode, path in selections:
        result = load_result(path)
        if result.get("algorithm") != algorithm or result.get("seed") != seed:
            raise ValueError(f"Algorithm/seed does not match filename: {path}")
        provenance = result.get("provenance", {})
        if not all(provenance.get(key) for key in ("instance", "environment")):
            raise ValueError(f"Missing instance/environment paths: {path}")
        if not isinstance(result.get("graph_options"), dict):
            raise ValueError(f"Missing graph_options: {path}")
        current = (provenance["instance"], provenance["environment"], result["graph_options"])
        if identity is not None and current != identity:
            raise ValueError(f"Instance, environment or graph options differ: {path}")
        identity = current
        budget = result.get("budget", {})
        primary, secondary = (
            ("max_evaluations", "max_seconds")
            if mode == "evaluations"
            else ("max_seconds", "max_evaluations")
        )
        if budget.get(primary) is None or budget.get(secondary) is not None:
            raise ValueError(f"Budget does not match mode {mode}: {path}")
        if mode in budgets and budget != budgets[mode]:
            raise ValueError(f"Search budgets differ within mode {mode}: {path}")
        budgets[mode] = budget
        config = result.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"Missing algorithm config: {path}")
        if algorithm in configs and config != configs[algorithm]:
            raise ValueError(
                f"Configs differ for {algorithm}; do not mix algorithm variants: {path}"
            )
        configs[algorithm] = config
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
                "seed": seed,
                "mode": mode,
                "result": statistics,
                "source": {"result_file": path.relative_to(directory).as_posix()},
            }
        )
        # Do not retain complete paths from every result simultaneously.
        del result
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="One instance directory with mode/result JSON files"
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=list_algorithms(),
        default=["nsga2", "moead_aco", "mpmo_acs"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    parser.add_argument(
        "--modes", nargs="+", choices=("evaluations", "time"), default=["evaluations"]
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--plot-seeds", nargs="+", type=int)
    args = parser.parse_args()
    if args.plot_seeds and (args.no_plots or not set(args.plot_seeds) <= set(args.seeds)):
        parser.error("--plot-seeds must be among --seeds and cannot be combined with --no-plots")
    try:
        runs = load_runs(
            args.directory, algorithms=args.algorithms, seeds=args.seeds, modes=args.modes
        )
        summarize(args.directory, runs, make_plots=not args.no_plots, plot_seeds=args.plot_seeds)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(
        f"Rebuilt reference, HV/IGD and comparison outputs from {len(runs)} saved runs: {args.directory}"
    )


if __name__ == "__main__":
    main()
