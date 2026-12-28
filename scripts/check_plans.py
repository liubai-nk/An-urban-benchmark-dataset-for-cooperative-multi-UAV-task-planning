"""Regenerate each mission and evaluate archived routes with the public model."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from uav_city_data.baselines.io import load_instance
from uav_city_data.benchmarks.generate_data import Config, make_random_instance
from uav_city_data.core.muta_core import (
    build_from_dataset_instance,
    evaluate_solution,
    prepare_city_map,
)

from uav_city_data.validation.dataset import add_dataset_argument, study_recipe


def check(folder, full, *, v1=False):
    recipe = study_recipe(folder, v1=v1)
    instance, city, _ = load_instance(folder / recipe["instance"])
    regenerated = make_random_instance(city, Config(**recipe["parameters"]))
    for key in ("Sp", "Sp_meta", "UAV", "tasks"):
        if regenerated[key] != instance[key]:
            raise ValueError(f"{folder.name} generation mismatch in {key}")
    tasks, fleet, start = build_from_dataset_instance(instance)
    env = prepare_city_map(city, v1=v1)
    base = folder / "baseline"
    reference = json.loads((base / "reference_front.json").read_bytes())
    fields = reference["objectives"]
    with (base / "run_fronts.csv").open() as stream:
        source = {
            (r["algorithm"], int(r["seed"]), int(r["point_index"])): [float(r[f]) for f in fields]
            for r in csv.DictReader(stream)
        }
    count = 0
    legs = Counter()
    with (base / "reference_plans.jsonl").open() as stream:
        for i, line in enumerate(stream):
            plan = json.loads(line)
            key = (plan["algorithm"], plan["seed"], plan["point_index"])
            target = reference["front"][i]
            if plan["reference_index"] != i or source[key] != target:
                raise ValueError(f"Invalid source link at {folder.name} index {i}")
            np.testing.assert_allclose(plan["objectives"], target, rtol=1e-10)
            if full or i == 0:
                result = evaluate_solution(plan["solution"], tasks, fleet, env, start)
                if not result["_feasible"]:
                    detail = result["_spatial_error"] or "invalid assignment, schedule or path input"
                    raise ValueError(f"Infeasible plan at {folder.name} index {i}: {detail}")
                for path in plan["solution"]["uav_paths"].values():
                    for leg in path:
                        legs[leg["layer"]] += 1
                        legs["returns"] += int(leg["End"] == "Sp")
                np.testing.assert_allclose([result[f] for f in fields], target, rtol=1e-9)
                np.testing.assert_allclose([plan[f] for f in fields], target, rtol=1e-9)
            count += 1
    if not count or count != len(reference["front"]):
        raise ValueError(f"Reference count mismatch for {folder.name}")
    print(
        f"{folder.name}: regenerated, linked {count} plans, replayed {count if full else 1}, "
        f"v{1 if v1 else 2} spatial and schedule checks passed ({legs['low']} low, {legs['high']} high, "
        f"including {legs['returns']} returns)",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_argument(parser, allow_area=True)
    parser.add_argument(
        "--all", action="store_true", help="Replay every plan instead of the first per area"
    )
    parser.add_argument(
        "--v1", action="store_true", help="Check the older 2–30 minute release explicitly"
    )
    args = parser.parse_args()
    folders = (
        [args.dataset]
        if (args.dataset / "metadata/generation_parameters.json").is_file()
        else sorted(path.parent for path in args.dataset.glob("*/metadata") if path.is_dir())
    )
    if not folders:
        parser.error(f"No study areas found in {args.dataset}. Extract a study-area ZIP first.")
    for folder in folders:
        try:
            check(folder, args.all, v1=args.v1)
        except ValueError as exc:
            parser.error(str(exc))
