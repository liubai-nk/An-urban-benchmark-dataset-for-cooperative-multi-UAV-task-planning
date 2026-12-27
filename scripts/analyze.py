"""Recompute Table 5 and the numerical results in Figures 7–9 from Figshare."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from uav_city_data.baselines.metrics import hypervolume, igd
from uav_city_data.core import muta_core as mc
from uav_city_data.validation.dataset import add_dataset_argument, check_collection


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def front_indices(points):
    """First occurrence of each nondominated vector, in lexicographic order."""
    ordered, first = np.unique(points, axis=0, return_index=True)
    energies, ranks = np.unique(ordered[:, 1], return_inverse=True)
    best_risk = np.full(len(energies), np.inf)
    kept = []
    for i, rank in enumerate(ranks.ravel()):
        risk = ordered[i, 2]
        if risk < best_risk[: rank + 1].min():
            best_risk[rank] = risk
            kept.append(first[i])
    return kept


def tradeoffs(code, pool, base):
    """Round only for the dominance relation. Measure deterioration before rounding."""
    lo, span = pool.min(axis=0), np.ptp(pool, axis=0)
    normalized = (pool - lo) / span
    indices = front_indices(normalized.round(10))
    raw, z = pool[indices], normalized[indices]
    stored = read_csv(base / "tradeoff_front.tsv", sep="\t")
    np.testing.assert_array_equal(stored.iloc[:, 1:4], raw)
    np.testing.assert_allclose(stored.iloc[:, 4:7], z)
    result = dict(instance=code, front_size=len(z))
    for j in range(3):
        projected = np.delete(z.round(10), j, axis=1)
        a, b = projected[:, None, :], projected[None, :, :]
        better, worse = np.nonzero((a <= b).all(axis=2) & (a < b).any(axis=2))
        lost = np.unique(worse)
        np.testing.assert_array_equal(lost, np.flatnonzero(stored.iloc[:, 7 + j].to_numpy() == 0))
        result[f"loss_pct_F{j+1}"] = 100 * len(lost) / len(z)
        result[f"delta_F{j+1}"] = (z[better, j] - z[worse, j]).max(initial=0)
    rho = spearmanr(raw).statistic
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        result[f"spearman_F{i+1}_F{j+1}"] = rho[i, j]
    return result


def score_runs(code, base, records, reference):
    fields = reference["objectives"]
    low, scale = np.array(reference["lower"]), np.array(reference["scale"])
    normalized = (np.array(reference["front"]) - low) / scale
    scores = read_csv(base / "runs.csv")
    groups = records.groupby(["algorithm", "seed"])
    if len(groups) != len(scores) or len(scores) != 60:
        raise ValueError(f"Incomplete runs in {base}")
    for r in scores.itertuples():
        group = groups.get_group((r.algorithm, r.seed))
        if (
            len(group) != r.front_size
            or r.evaluations != r.feasible_evaluations
            or r.evaluations != 10000
        ):
            raise ValueError(f"Evaluation count or front size mismatch for {code}")
        front = (group[fields].to_numpy() - low) / scale
        hv = hypervolume(front, reference["hv_reference_normalized"])
        distance = igd(front, normalized)
        np.testing.assert_allclose([hv, distance], [r.HV, r.IGD], rtol=1e-10)
    for algorithm, group in scores.groupby("algorithm", sort=False):
        if sorted(group.seed) != list(range(20)):
            raise ValueError(f"Seed mismatch for {code} {algorithm}")
        row = dict(instance=code, algorithm=algorithm, runs=len(group))
        for metric in ("HV", "IGD", "search_seconds"):
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_std"] = group[metric].std(ddof=1)
        yield row


def schedule(area, plan, output):
    """Reconstruct arrivals, waiting, task execution and returns for Fig. 9."""
    (path,) = (area / "data/processed/muta/benchmark").glob("B01*.json")
    mission = json.loads(path.read_bytes())
    env = json.loads((path.parent / mission["environment_ref"]).read_bytes())
    tasks, fleet, _ = mc.build_from_dataset_instance(mission)
    city = mc.prepare_city_map(env)
    groups, paths = mc._prepare_solution(plan["solution"])
    routes = {u: iter(legs) for u, legs in paths.items()}
    available = dict.fromkeys(fleet, 0.0)
    finish, events = {}, []

    def event(u, activity, a, b, task="", layer=""):
        if b > a:
            events.append(
                dict(uav=u, activity=activity, task=task, layer=layer, start_s=a, end_s=b)
            )

    def fly(u, target):
        leg = next(routes[u])
        if leg.end != target:
            raise ValueError(f"Unexpected destination for UAV {u}")
        duration = mc._segment_metrics_with_fixed_layer(leg.points, leg.layer, fleet[u], city)[
            "time"
        ]
        arrival = available[u] + duration
        event(u, "Return" if target == "Sp" else "Flight", available[u], arrival, target, leg.layer)
        return arrival

    for task, team in groups.items():
        arrival = {u: fly(u, task) for u in team}
        start = max([*arrival.values(), *(finish[p] for p in tasks[task].parents)])
        finish[task] = start + tasks[task].Et
        for u in team:
            event(u, "Waiting", arrival[u], start, task)
            event(
                u,
                "Single-UAV task" if len(team) == 1 else "Multi-UAV task",
                start,
                finish[task],
                task,
            )
            available[u] = finish[task]
    last = max(fly(u, "Sp") for u in routes if paths[u])
    np.testing.assert_allclose(max(finish.values()), plan["F1_makespan"])
    pd.DataFrame(events).sort_values(["uav", "start_s"]).to_csv(output / "figure9.csv", index=False)
    tasks_out = [
        dict(
            task=i,
            x_m=t.Tp[0],
            y_m=t.Tp[1],
            uavs=" ".join(map(str, groups[i])),
            start_s=finish[i] - t.Et,
            end_s=finish[i],
        )
        for i, t in tasks.items()
    ]
    pd.DataFrame(tasks_out).to_csv(output / "figure9_tasks.csv", index=False)
    routes_out = dict(
        reference_index=plan["reference_index"],
        algorithm=plan["algorithm"],
        seed=plan["seed"],
        point_index=plan["point_index"],
        Sp=mission["Sp"],
        uav_paths=plan["solution"]["uav_paths"],
    )
    (output / "figure9_routes.json").write_text(json.dumps(routes_out, indent=2) + "\n")
    print(
        f"B01 index {plan['reference_index']}, makespan {max(finish.values())/60:.1f} min, last return {last/60:.1f} min"
    )


def segments(legs):
    """Count an undirected segment once per leg, separately for each layer."""
    counts = Counter()
    for leg in legs:
        path = list(map(tuple, np.round(np.asarray(leg["path"], dtype=float), 6)))
        distinct = {(leg["layer"], min(a, b), max(a, b)) for a, b in zip(path, path[1:]) if a != b}
        counts.update(distinct)
    return counts


def layer_shares(area, label, code, front, output, selected, edges):
    n = math.ceil(len(front) / 10)
    groups = [
        set(sorted(range(len(front)), key=lambda i: (front[i, k], front[i, 1], i))[:n])
        for k in range(3)
    ]
    chosen = np.linalg.norm((front - front.min(0)) / np.ptp(front, axis=0), axis=1).argmin()
    wanted = set.union(*groups)
    names = ["makespan", "energy", "ground_risk"]
    edge_counts = [Counter() for _ in names]
    shares = {}
    with (area / "baseline/reference_plans.jsonl").open() as stream:
        for i, line in enumerate(stream):
            if i not in wanted and not (code == "B01" and i == chosen):
                continue
            plan = json.loads(line)
            legs = [leg for route in plan["solution"]["uav_paths"].values() for leg in route]
            shares[i] = sum(leg["layer"] == "high" for leg in legs) / len(legs) * 100
            counts = segments(legs)
            for name, group, frequencies in zip(names, groups, edge_counts):
                if i in group:
                    frequencies.update(counts)
                    selected.writerow([label, name, i, plan["algorithm"], plan["seed"], shares[i]])
            if code == "B01" and i == chosen:
                schedule(area, plan, output)
    for name, indices, frequencies in zip(names, groups, edge_counts):
        for (layer, a, b), count in sorted(frequencies.items()):
            edges.writerow([label, name, layer, *a, *b, count, count / n])
        q1, med, q3 = np.percentile([shares[i] for i in indices], [25, 50, 75])
        yield dict(
            area=label,
            priority=name,
            reference_size=len(front),
            n=n,
            upper_pct_q1=q1,
            upper_pct_median=med,
            upper_pct_q3=q3,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_argument(parser)
    parser.add_argument("--out", type=Path, default=Path("output/analysis"))
    args = parser.parse_args()
    try:
        check_collection(args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {"table5": [], "figure7": [], "figure8": []}
    with (
        (args.out / "figure8_plans.csv").open("w", newline="") as plans,
        (args.out / "figure8_segments.csv").open("w", newline="") as lines,
    ):
        selected, edges = csv.writer(plans), csv.writer(lines)
        selected.writerow(["area", "priority", "reference_index", "algorithm", "seed", "upper_pct"])
        edges.writerow(
            ["area", "priority", "layer", "x1", "y1", "x2", "y2", "legs", "legs_per_plan"]
        )
        for a in read_csv(args.dataset / "study_areas.csv").itertuples():
            area = args.dataset / a.study_area_folder
            base = area / "baseline"
            reference = json.loads((base / "reference_front.json").read_bytes())
            front = np.array(reference["front"])
            records = read_csv(base / "run_fronts.csv")
            pool = records[reference["objectives"]].to_numpy()
            np.testing.assert_array_equal(pool[front_indices(pool)], front)
            tables["table5"].extend(score_runs(a.instance_id, base, records, reference))
            tables["figure7"].append(tradeoffs(a.instance_id, pool, base))
            tables["figure8"].extend(
                layer_shares(area, a.label, a.instance_id, front, args.out, selected, edges)
            )
            print(
                a.label, len(front), "reference plans,", len(records), "final vectors", flush=True
            )
    for name, rows in tables.items():
        table = pd.DataFrame(rows)
        if name != "figure8":
            expected = read_csv(args.dataset / "Cross_city_validation/baseline" / (name + ".csv"))
            pd.testing.assert_frame_equal(
                table, expected, check_exact=False, rtol=1e-10, atol=1e-12
            )
        table.to_csv(args.out / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
