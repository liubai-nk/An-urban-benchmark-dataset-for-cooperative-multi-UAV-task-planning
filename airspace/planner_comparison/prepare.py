"""Static 18-neighbour voxel graphs and annotated corridor graphs. Run from the project root."""

from pathlib import Path
import sys, os, hashlib, json, time, argparse
import numpy as np
import pandas as pd
import shapely as sh
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

BASE = Path(__file__).resolve().parent
STUDY = BASE.parent / "layer_comparison"
sys.path.insert(0, str(STUDY))
SRC = STUDY / "results"
from design import CITIES, NAMES, load, obs, sha
from network import geometry, UAV, HEIGHTS
from uav_city_data.core.muta_core import prepare_city_map
from uav_city_data.baselines.shortest_paths import _build_obstacles

Z = HEIGHTS.astype(int)
RES = 10.0
MARGIN = 2.0
BUFFER = 1.0
WEIGHTS = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0.5, 0.5, 0],
        [0.5, 0, 0.5],
        [0, 0.5, 0.5],
        [1 / 3, 1 / 3, 1 / 3],
    ]
)


def rows_for(c):
    return pd.read_csv(SRC / "pairs.csv", float_precision="round_trip").query("city==@c")


def scale(env, d):
    return np.array(
        [
            d / 15.0 + 20.0 / 3 + 20.0 / 2,
            1000.0 * d / 15.0 + 745.0 * 20,
            max(1.0e-9, d * env.risk.values.mean()),
        ]
    )


def build(k, dest):
    t = time.perf_counter()
    city = CITIES[k]
    raw, b, digest = load(city)
    env = prepare_city_map(raw)
    meta = json.loads((SRC / "sampling.json").read_bytes())
    rows = rows_for(city)
    # Preserve each exact endpoint as a query-only off-grid connector for open space.
    xy, i, j, corr, term = geometry(raw, b, rows)
    ij = np.stack([i[corr], j[corr]], axis=1)
    nodes, ids = np.unique(np.r_[ij.ravel(), term], return_inverse=True)
    low_term = ids[-len(term) :]
    low_xy = xy[nodes]
    low_edges = ids[: -len(term)].reshape(-1, 2)
    lo = obs(raw, b, 20.0, 20.0, corridor=True)
    low_edges = low_edges[lo.free_segments(low_xy[low_edges[:, 0]], low_xy[low_edges[:, 1]])]
    points = xy[term]
    assert obs(raw, b, 0.0, 70.0).free_points(points).all()
    assert np.allclose(points, rows[["a_x", "a_y", "b_x", "b_y"]].to_numpy().reshape(-1, 2))
    # The last incomplete border cells retain the same pitch. Only centres in bounds are used.
    axes = [np.arange(a + RES / 2, q + 1.0e-9, RES) for a, q in zip(*b)]
    gx, gy = np.meshgrid(*axes)
    plane = np.stack([gx.ravel(), gy.ravel()], axis=1)
    n = len(plane)
    ny, nx = gx.shape
    boxes = sh.box(plane[:, 0] - 5, plane[:, 1] - 5, plane[:, 0] + 5, plane[:, 1] + 5)
    ok = np.ones((len(Z), n), bool)
    cost_field = []
    connectors = []
    grid = cKDTree(plane)
    near = np.array(
        [(u, v) for u, p in enumerate(points) for v in grid.query_ball_point(p, 30.0)], int
    )
    for l, h in enumerate(Z):
        # Occupied if the closed voxel touches a buffered building volume.
        tree = obs(raw, b, h - 5.0, h + 5.0).tree
        hit = tree.query(boxes, predicate="intersects")
        ok[l, hit[0]] = False
        reduced = near[ok[l, near[:, 1]]]
        free = obs(raw, b, h, h)
        valid = free.free_segments(points[reduced[:, 0]], plane[reduced[:, 1]])
        reduced = reduced[valid]
        connectors.extend([(int(u), int(v) + n * l) for u, v in reduced])
        occ = (~ok[l]).reshape(ny, nx)
        cost_field.append(distance_transform_edt(occ))
    # 3 axial + 6 face diagonals in one direction. Add the reverse arcs during graph assembly.
    offsets = [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, -1, 0),
        (1, 0, 1),
        (-1, 0, 1),
        (0, 1, 1),
        (0, -1, 1),
    ]
    ids = np.arange(n * len(Z), dtype=np.int32).reshape(len(Z), ny, nx)
    flat = ok.ravel()
    links = []
    for dx, dy, dz in offsets:
        start = ids[
            : len(Z) - dz, max(0, -dy) : ny - max(dy, 0), max(-dx, 0) : nx - max(dx, 0)
        ].ravel()
        end = start + dx + nx * dy + n * dz
        allowed = flat[start] & flat[end]
        links.append(np.column_stack([start[allowed], end[allowed]]))
    edges = np.concatenate(links).astype(np.int32)
    assert np.bincount(edges.ravel()).max() <= 18
    points3 = np.column_stack([np.tile(plane, (len(Z), 1)), np.repeat(Z, n)])
    conn = np.array(connectors, np.int32)
    assert np.min(np.linalg.norm(points[conn[:, 0]] - points3[conn[:, 1], :2], axis=1)) > 1.0e-8
    # Full segments within adjacent unoccupied cubes are free. Face diagonals
    # cross into the next cube at the common edge. No body diagonals are added.
    summary = dict(
        city=city,
        seed=meta["seed"] + k,
        grid_dims_xyz=[nx, ny, len(Z)],
        free_nodes=ok.sum(1).tolist(),
        arc_counts_by_offset=[2 * len(e) for e in links],
        undirected_voxel_edges=len(edges),
        total_connectors=len(conn),
        terminals_without_open_access=int(40 - len(set(conn[:, 0]))),
        terminals_without_upper_access=int(40 - len(set(conn[conn[:, 1] >= 5 * n, 0]))),
        low_edges=len(low_edges),
        build_s=time.perf_counter() - t,
    )
    np.savez(
        dest / (city + ".npz"),
        b=b,
        low_xy=low_xy,
        low_term=low_term.astype(np.int32),
        low_edges=low_edges.astype(np.int32),
        term_xy=points,
        coords=points3,
        edges=edges,
        conn=conn,
        active=ok,
        field=np.array(cost_field),
        summary=json.dumps(summary),
        env_sha256=digest,
        pair_sha256=sha(SRC / "pairs.csv"),
    )
    print(
        city,
        summary["free_nodes"],
        summary["terminals_without_open_access"],
        summary["terminals_without_upper_access"],
        round(summary["build_s"], 2),
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    a = p.parse_args()
    a.cache.mkdir(exist_ok=True, parents=True)
    result = [build(k, a.cache) for k in range(7)]
    (a.cache / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
