"""Fixed-altitude, single-objective searches for Fig. 6b, independent of panels c–d."""

import argparse
import json
import math
import platform
from heapq import heappop, heappush
from pathlib import Path
from typing import NamedTuple

import numba
import numpy as np
import pandas as pd
from numba import njit

from uav_city_data.baselines.shortest_paths import _curvature_radius_ok, _turn_angles_ok
from uav_city_data.core.muta_core import _segment_metrics_with_fixed_layer as leg
from uav_city_data.core.muta_core import prepare_city_map

from .design import CITIES, HERE, NAMES, load, obs, sha
from .flight_costs import UAV
from .network import RISK

OBJECTIVES = ("time", "energy", "risk")
KEY = ["city", "pair", "direction", "objective"]
REPEATS = 5


class Layer(NamedTuple):
    xy: np.ndarray
    start: np.ndarray
    end: np.ndarray
    offsets: np.ndarray
    outgoing: np.ndarray
    cost: np.ndarray
    takeoff_landing: np.ndarray
    upper: bool


def fixed_graph(net, upper):
    keep = net["upper" if upper else "lower"]
    i, j = net["i"][keep], net["j"][keep]
    start = np.column_stack([i, j]).ravel()
    end = np.column_stack([j, i]).ravel()
    outgoing = np.argsort(start, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(start, minlength=len(net["xy"])))]
    costs = np.ascontiguousarray(net["costs"][:, keep, :].transpose(1, 0, 2).reshape(-1, 3))
    costs[:, 2] *= RISK[-1] if upper else RISK[0]
    vertical = (70 if upper else 20) * np.array(
        [1 / UAV.climb_speed_m_s + 1 / UAV.descent_speed_m_s, UAV.E_climb + UAV.E_descent, 0.0]
    )
    return Layer(net["xy"], start, end, offsets, outgoing, costs, vertical, upper)


@njit(cache=True)
def potential(g, goal, metric):
    # Relax turn constraints for the upper-layer A* bound. Each reverse
    # traversal pays the original forward edge cost even in a headwind.
    h = np.full(len(g.xy), np.inf)
    h[goal] = 0.0
    heap = [(0.0, goal)]
    while heap:
        value, u = heappop(heap)
        if value != h[u]:
            continue
        for idx in range(g.offsets[u], g.offsets[u + 1]):
            arc = g.outgoing[idx]
            v = g.end[arc]
            candidate = value + g.cost[arc ^ 1, metric]
            if candidate < h[v]:
                h[v] = candidate
                heappush(heap, (candidate, v))
    return h


@njit(cache=True)
def legal_turn(p, i, j, k, upper):
    if i == k:
        return False
    dx, dy = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
    ex, ey = p[k, 0] - p[j, 0], p[k, 1] - p[j, 1]
    prod = math.hypot(dx, dy) * math.hypot(ex, ey)
    if upper and prod > 1e-9 and (dx * ex + dy * ey) / prod < math.sqrt(0.5) - 1e-9:
        return False
    den = prod * math.hypot(dx + ex, dy + ey)
    return den <= 1e-9 or 2 * abs(dx * ey - dy * ex) / den <= 0.1 + 1.0e-9


@njit(cache=True)
def search(g, start, goal, metric, use_bound):
    # A state represents the last directed arc, so arrivals from different
    # directions at the same junction do not overwrite each other's costs.
    h = potential(g, goal, metric) if g.upper and use_bound else np.zeros(len(g.xy))
    dummy = len(g.start)
    dist = np.full(dummy + 1, np.inf)
    parent = np.empty(dummy + 1, np.int64)
    dist[dummy] = g.takeoff_landing[metric]
    heap = [(dist[dummy] + h[start], -dist[dummy], dummy)]
    while heap:
        _, neg, prev = heappop(heap)
        cost = -neg
        if cost != dist[prev]:
            continue
        u = start if prev == dummy else g.end[prev]
        if u == goal:
            path = [u]
            while prev != dummy:
                path.append(g.start[prev])
                prev = parent[prev]
            path.reverse()
            return cost, np.asarray(path, np.int64)
        for idx in range(g.offsets[u], g.offsets[u + 1]):
            arc = g.outgoing[idx]
            v = g.end[arc]
            if prev != dummy and not legal_turn(g.xy, g.start[prev], u, v, g.upper):
                continue
            candidate = cost + g.cost[arc, metric]
            if candidate < dist[arc]:
                dist[arc] = candidate
                parent[arc] = prev
                heappush(heap, (candidate + h[v], -candidate, arc))
    raise ValueError("No admissible fixed-layer path")


def run_city(k, graph_dir, out):
    city = CITIES[k]
    raw, bounds, digest = load(city)
    with np.load(graph_dir / (city + ".npz")) as file:
        net = dict(file)
    assert str(net["env_sha256"]) == digest
    assert str(net["pair_sha256"]) == sha(out / "pairs.csv")
    rows = pd.read_csv(out / "pairs.csv", float_precision="round_trip").query("city==@city")
    assert len(rows) == 20 and list(net["paths"]) == list(rows.pair)
    endpoints = net["term"].reshape(20, 2)
    expected = rows[["a_x", "a_y", "b_x", "b_y"]].to_numpy().reshape(20, 2, 2)
    np.testing.assert_allclose(net["xy"][endpoints], expected, atol=1e-7, rtol=0)
    env = prepare_city_map(raw)
    assert obs(raw, bounds, 0.0, 70.0).free_points(net["xy"][net["term"]]).all()
    cases = [(i, d, m) for i in range(20) for d in range(2) for m in range(3)]
    records, checks, routes = {}, [], []
    for name, h in [("low", 20), ("high", 70)]:
        g = fixed_graph(net, name == "high")
        obstacles = obs(raw, bounds, h, h, corridor=name == "low")
        cache = {}
        for rep in range(REPEATS):
            for i, d, m in cases:
                u, v = endpoints[i, :: 1 if d == 0 else -1]
                score, ids = search(g, u, v, m, True)
                if rep == 0:
                    cache[i, d, m] = (score, ids)
                else:
                    a, b = cache[i, d, m]
                    assert score == a and np.array_equal(ids, b)
        for (i, d, m), (score, ids) in cache.items():
            u, v = endpoints[i, :: 1 if d == 0 else -1]
            xy = g.xy[ids]
            assert ids[0] == u and ids[-1] == v
            assert obstacles.path_free(xy) and _curvature_radius_ok(xy, 10.0)
            if name == "high":
                assert _turn_angles_ok(xy, 45.0)
                reference, _ = search(g, u, v, m, False)
                np.testing.assert_allclose(score, reference, rtol=1e-10, atol=1e-8)
            else:
                # The corridor planner already uses a zero heuristic.
                reference = score
            values = leg(xy, name, UAV, env)
            obj = OBJECTIVES[m]
            value = values[obj]
            np.testing.assert_allclose(value, score, rtol=1e-9, atol=1e-7)
            row = rows.iloc[i]
            key = dict(city=city, pair=row.pair, direction=("AB", "BA")[d], objective=obj)
            checks.append(
                dict(
                    **key,
                    layer=name,
                    search_cost=score,
                    dijkstra_cost=reference,
                    replay_cost=value,
                    relative_error=abs(value - score) / value,
                )
            )
            routes.append(dict(**key, layer=name, cost=value, xy=xy.tolist()))
            if name == "low":
                records[i, d, m] = dict(
                    **key,
                    study_area=NAMES[k],
                    band=row.band,
                    distance_m=row.distance_m,
                    low=value,
                )
            else:
                record = records[i, d, m]
                record["high"] = value
                record["b_change_pct"] = 100 * (value / record["low"] - 1)
                if obj == "risk":
                    record["low_exposure"] = record["low"] / RISK[0]
                    record["high_exposure"] = value / RISK[-1]
                    record["b_exposure_pct"] = 100 * (
                        record["high_exposure"] / record["low_exposure"] - 1
                    )
    (out / "routes" / (city + ".json")).write_text(
        json.dumps(routes, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(city, len(records), "comparisons,", len(checks), "paths checked", flush=True)
    return list(records.values()), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = args.data
    (out / "routes").mkdir(exist_ok=True, parents=True)
    rows, checks = [], []
    for k in range(len(CITIES)):
        r, c = run_city(k, args.cache, out)
        rows.extend(r)
        checks.extend(c)
    q = pd.DataFrame(rows).sort_values(KEY)
    assert len(q) == 840 and len(checks) == 1680 and q.groupby(KEY[:-1]).size().eq(3).all()
    assert q.groupby(["city", "band", "objective"]).size().eq(20).all()
    q.to_csv(out / "queries.csv", index=False, float_format="%.14g")
    audit = pd.DataFrame(checks)
    audit.to_csv(out / "validated_paths.csv", index=False)
    print("Largest relative replay error", audit.relative_error.max())
    stats = []
    for area in NAMES + ["Pooled"]:
        for band in ["medium", "long", "both"]:
            group = q if area == "Pooled" else q[q.study_area == area]
            if band != "both":
                group = group[group.band == band]
            for metric in (*OBJECTIVES, "exposure"):
                vals = (
                    group[group.objective == metric].b_change_pct
                    if metric != "exposure"
                    else group[group.objective == "risk"].b_exposure_pct
                )
                stats.append(
                    dict(
                        study_area=area,
                        band=band,
                        objective=metric,
                        n=len(vals),
                        b_median=vals.median(),
                    )
                )
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
    meta = dict(
        python=platform.python_version(),
        numba=numba.__version__,
        numpy=np.__version__,
        repeats=REPEATS,
        altitudes_m=[20, 70],
        risk_weights=[float(RISK[0]), float(RISK[-1])],
        screening=dict(
            exclude_boundary_buildings=True,
            low_corridor_buffer_m=0.0,
            open_space_buffer_m=1.0,
            vertical_margin_m=2.0,
            endpoint_column_buffer_m=1.0,
        ),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Panel b medians (%)", q.groupby("objective").b_change_pct.median())


if __name__ == "__main__":
    main()
