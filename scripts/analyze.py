"""Recompute Table 5 and the data for Figures 1 and 7–9 from Figshare."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from uav_city_data.baselines.io import load_instance
from uav_city_data.baselines.metrics import hypervolume, igd
from uav_city_data.core import muta_core as mc
from uav_city_data.validation.dataset import add_dataset_argument, check_collection, study_recipe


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


def representative(front):
    """Use the unrounded reference front for Figs. 1 and 9, in reference index order."""
    span = np.ptp(front, axis=0)
    if not np.isfinite(front).all() or np.any(span == 0):
        raise ValueError("Expected finite objectives with nonzero ranges")
    scaled = (front - front.min(axis=0)) / span
    distances = np.linalg.norm(scaled, axis=1)
    return scaled, distances, int(distances.argmin())


def figure1_plan(area, front, records, fields):
    """Link each B07 vector to its source run and retain the illustrated plan."""
    scaled, distances, chosen = representative(front)
    source = ["algorithm", "seed", "point_index"]
    links = []
    illustrated = None
    with (area / "baseline/reference_plans.jsonl").open() as stream:
        for i, line in enumerate(stream):
            plan = json.loads(line)
            if i >= len(front) or plan["reference_index"] != i:
                raise ValueError(f"Unexpected B07 reference index at row {i}")
            np.testing.assert_allclose(plan["objectives"], front[i], rtol=1e-10, atol=0)
            links.append(tuple(plan[k] for k in source))
            if i == chosen:
                illustrated = plan
    if len(links) != len(front) or illustrated is None:
        raise ValueError("Incomplete B07 reference plans")
    by_run = records.set_index(source, verify_integrity=True)
    np.testing.assert_array_equal(by_run.loc[links, fields].to_numpy(), front)
    table = pd.DataFrame(links, columns=source)
    table.insert(0, "reference_index", table.index)
    table[["makespan_s", "total_energy_J", "total_ground_risk"]] = front
    table[["scaled_F1", "scaled_F2", "scaled_F3"]] = scaled
    table["distance_to_ideal"] = distances
    table["illustrated"] = (table.index == chosen).astype(int)
    return table, illustrated


def flight_vertices(leg, city):
    """Local x, y and elevation in metres, with vertical takeoff and landing."""
    xy = mc._sample_path(np.asarray(leg["path"], dtype=float), city.integration_step, city.terrain)
    ground = city.terrain.sample(xy)
    cruise = np.column_stack((xy, ground + city.layer_heights[leg["layer"]]))
    return np.vstack(([*xy[0], ground[0]], cruise, [*xy[-1], ground[-1]])).tolist()


def figure1(area, reference, records, output):
    """Export the empirical front and the four routes shown in the workflow."""
    fields = reference["objectives"]
    if fields != ["F1_makespan", "F2_total_energy", "F3_total_risk"]:
        raise ValueError("Unexpected B07 objective order")
    front = np.asarray(reference["front"], dtype=float)
    table, plan = figure1_plan(area, front, records, fields)
    index = plan["reference_index"]
    mission, environment, _ = load_instance(area / study_recipe(area)["instance"])
    tasks, fleet, start = mc.build_from_dataset_instance(mission)
    city = mc.prepare_city_map(environment)
    score = mc.evaluate_solution(plan["solution"], tasks, fleet, city, start)
    if not score["_feasible"]:
        raise ValueError(f"Infeasible B07 reference plan {index}")
    np.testing.assert_allclose([score[f] for f in fields], front[index], rtol=1e-9, atol=0)
    paths = plan["solution"]["uav_paths"]
    shown = {str(u): paths[str(u)] for u in (3, 4, 7, 15)}
    vertices = {}
    for uav, legs in shown.items():
        if not legs or legs[0]["Start"] != "Sp" or legs[-1]["End"] != "Sp":
            raise ValueError(f"Incomplete B07 route for UAV {uav}")
        vertices[uav] = [flight_vertices(leg, city) for leg in legs]

    origin = {k: plan[k] for k in ("reference_index", "algorithm", "seed", "point_index")}
    selection = dict(
        instance="B07",
        **origin,
        reference_size=len(front),
        objectives=fields,
        selection="Minimum Euclidean distance to the ideal point after min-max scaling "
        "within the unrounded B07 front. Ties use the lowest reference index.",
        range_min=front.min(axis=0).tolist(),
        range_max=front.max(axis=0).tolist(),
        values=front[index].tolist(),
        distance_to_ideal=float(table.at[index, "distance_to_ideal"]),
        shown_uavs=list(map(int, shown)),
        shown_legs=sum(map(len, shown.values())),
        returns=sum(leg["End"] == "Sp" for legs in shown.values() for leg in legs),
    )
    routes = dict(
        instance="B07", **origin, Sp=mission["Sp"], uav_paths=shown, vertices_xyz_m=vertices
    )
    table.to_csv(output / "figure1_front.csv", index=False)
    for name, data in (("selection", selection), ("routes", routes)):
        payload = json.dumps(data, allow_nan=False, indent=2 if name == "selection" else None)
        (output / f"figure1_{name}.json").write_text(payload + "\n")
    print(f"B07 index {index}, {len(table)} vectors, {selection['shown_legs']} illustrated legs")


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
    chosen = representative(front)[2] if code == "B01" else None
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
            if a.instance_id == "B07":
                figure1(area, reference, records, args.out)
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
