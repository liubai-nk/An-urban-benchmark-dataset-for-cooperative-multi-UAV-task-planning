"""Build the fixed-altitude graphs for the sampled endpoint pairs."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.strtree import STRtree

from uav_city_data.baselines.shortest_paths import _build_low_layer_graph, _Obstacles
from uav_city_data.core.muta_core import prepare_city_map

from .design import CITIES, HERE, load, obs, sha
from .flight_costs import metrics

HEIGHTS = np.arange(20.0, 71.0, 10.0)
RISK = 1 - 0.6 * (HEIGHTS - 20) / 50


def geometry(data, bounds, rows):
    points = {}
    meta = {}
    for row in rows.itertuples():
        for side in ("a", "b"):
            name = row.pair + side
            points[name] = np.array([getattr(row, side + "_x"), getattr(row, side + "_y")])
            meta[name] = {
                "road_id": getattr(row, side + "_road"),
                "road_fraction": getattr(row, side + "_fraction"),
            }
    g = _build_low_layer_graph(data, points, meta, _Obstacles(STRtree([]), bounds))
    pos = list(g.positions)
    corridors = []
    for i, adj in enumerate(g.adjacency):
        for e in adj:
            if e.target <= i:
                continue
            chain = [i]
            for xy in e.geometry[1:-1]:
                chain.append(len(pos))
                pos.append(xy)
            chain.append(e.target)
            corridors.extend(zip(chain[:-1], chain[1:]))
    term = np.array([g.labels[k] for k in points], int)
    assert len(set(term)) == 40
    np.testing.assert_allclose(
        np.asarray(pos)[term], np.array(list(points.values())), atol=1e-7, rtol=0
    )
    axes = [np.arange(a, b + 1e-9, 10.0) for a, b in zip(*bounds)]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    xy = np.vstack((pos, grid))
    tree = cKDTree(xy)
    # Standard eight-neighbour grid plus the same exact corridor vertices and
    # unobstructed connectors to sampled points within three horizontal grid steps.
    grid_edges = tree.query_pairs(10.0 * np.sqrt(2) + 1e-8, output_type="ndarray")
    access = np.array([(p, q) for p in term for q in tree.query_ball_point(xy[p], 30.0) if p != q])
    original = np.sort(np.array(corridors), axis=1)
    edges, first = np.unique(
        np.vstack((original, grid_edges, np.sort(access, axis=1))), axis=0, return_index=True
    )
    assert np.min(np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)) > 1e-8
    return xy, edges[:, 0], edges[:, 1], first < len(original), term


def build(k, src, cache):
    t0 = time.perf_counter()
    city = CITIES[k]
    raw, bounds, digest = load(city)
    rows = pd.read_csv(src / "pairs.csv", float_precision="round_trip").query("city==@city")
    print(city, len(rows), "pairs", flush=True)
    xy, i, j, corridor, term = geometry(raw, bounds, rows)
    assert obs(raw, bounds, 0.0, 70.0).free_points(xy[term]).all()
    # Only corridor centerlines are eligible at 20 m. At 70 m, test every
    # link against the open-air clearance, including links above corridors.
    low = obs(raw, bounds, 20.0, 20.0, corridor=True)
    eligible = low.free_segments(xy[i[corridor]], xy[j[corridor]])
    assert eligible.all(), (city, int((~eligible).sum()))
    high = obs(raw, bounds, 70.0, 70.0)
    upper = np.empty(len(i), dtype=bool)
    for start in range(0, len(i), 32000):
        sl = slice(start, start + 32000)
        upper[sl] = high.free_segments(xy[i[sl]], xy[j[sl]])
    active = corridor | upper
    i, j = i[active], j[active]
    costs = metrics(xy, i, j, prepare_city_map(raw))
    assert np.isfinite(costs).all() and (costs >= 0.0).all()
    np.savez(
        cache / (city + ".npz"),
        xy=xy,
        i=i,
        j=j,
        lower=corridor[active],
        upper=upper[active],
        term=term,
        paths=rows.pair.to_numpy(str),
        costs=costs,
        pair_sha256=sha(src / "pairs.csv"),
        env_sha256=digest,
        setup_s=time.perf_counter() - t0,
    )
    print(
        city,
        len(xy),
        "vertices",
        len(i),
        "undirected edges",
        round(time.perf_counter() - t0, 3),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "results")
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    for idx in range(7):
        build(idx, args.data, args.cache)
