"""Reconstruct every trajectory, check continuous spline clearance and replay its scores.
This pass is deliberately outside the planner timers.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely as sh
from scipy.interpolate import BSpline

from uav_city_data.baselines.shortest_paths import _path_curvatures
from uav_city_data.core.muta_core import _horizontal_flight_times
from uav_city_data.core.muta_core import _segment_metrics_with_fixed_layer as fixed_leg

from ..layer_comparison.design import CITIES, obs
from ..layer_comparison.flight_costs import UAV
from .benchmark import FIELDS, KEY, METHODS
from .engine import City
from .prepare import WEIGHTS, scale
from .refine import certified, horizontal_check, interpolate


def resample(xyz, env):
    # Baseline quadrature points, including all DEM-cell crossings. Carry AGL
    # through the same fractions for a variable-altitude flight.
    delta = np.diff(xyz, axis=0)
    count = np.maximum(
        1, np.ceil(np.linalg.norm(delta[:, :2], axis=1) / env.integration_step).astype(int)
    )
    idx = np.repeat(np.arange(len(count)), count)
    frac = (np.arange(len(idx)) - np.repeat(np.cumsum(count) - count, count)) / count[idx]
    parts = [idx + frac]
    if env.terrain is not None:
        for a in (0, 1):
            origin, step = env.terrain.origin[a], env.terrain.spacing[a]
            start = (xyz[:-1, a] - origin) / step
            end = (xyz[1:, a] - origin) / step
            first = np.ceil(np.minimum(start, end))
            last = np.floor(np.maximum(start, end))
            nlines = np.maximum(0, last - first + 1).astype(int)
            nlines[np.abs(delta[:, a]) <= 1.0e-9] = 0
            indices = np.repeat(np.arange(len(count)), nlines)
            lines = first[indices] + np.arange(len(indices)) - (np.cumsum(nlines) - nlines)[indices]
            t = (origin + lines * step - xyz[indices, a]) / delta[indices, a]
            mask = (t > 0) & (t < 1)
            parts.append(indices[mask] + t[mask])
    loc = np.unique(np.concatenate(parts))
    loc = loc[loc < len(count)]
    idx = loc.astype(int)
    return np.vstack([xyz[idx] + (loc - idx)[:, None] * delta[idx], xyz[-1]])


def replay_free(xyz, env):
    p = resample(xyz, env)
    xy, z = p[:, :2], p[:, 2]
    delta = np.diff(xy, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    mask = lengths > 1.0e-10
    unit = delta[mask] / lengths[mask, None]
    geometry = dict(
        horizontal_piece_lengths_m=lengths[mask],
        wind_parallel_m_s=unit @ env.wind,
        wind_cross_m_s=unit[:, 0] * env.wind[1] - unit[:, 1] * env.wind[0],
    )
    h = float(_horizontal_flight_times(geometry, [UAV.Uv])[0])
    exposure = env.risk.sample(xy) * np.interp(z, [20.0, 70.0], [1.0, 0.4])
    risk = np.dot(0.5 * (exposure[:-1] + exposure[1:]), lengths)
    elev = z.copy()
    mids = (z[1:] + z[:-1]) / 2
    if env.terrain is not None:
        elev += env.terrain.sample(xy)
        mids += env.terrain.sample((xy[1:] + xy[:-1]) / 2)
    # Evaluate the height at an interior stationary point, if one exists.
    a = 2 * (elev[1:] + elev[:-1] - 2 * mids)
    b = np.diff(elev) - a
    t = np.clip(np.divide(-b, 2 * a, out=np.zeros_like(b), where=np.abs(a) > 1.0e-9), 0.0, 1.0)
    first = t * (a * t + b)
    dz = np.r_[first, np.diff(elev) - first]
    up, down = np.maximum(0.0, dz).sum(), np.maximum(0.0, -dz).sum()
    return np.array(
        [
            h + up / UAV.climb_speed_m_s + down / UAV.descent_speed_m_s,
            h * UAV.flight_power_w + up * UAV.E_climb + down * UAV.E_descent,
            risk,
            up,
            down,
            h,
            lengths.sum(),
        ]
    )


def clear_hulls(city, H, depth=0):
    # Each quadratic rational Bezier arc lies in the convex hull of its
    # three dehomogenized control points. Subdivide ambiguous hulls only.
    assert (H[:, :, 3] > 0).all()
    P = H[:, :, :3] / H[:, :, 3, None]
    lo, hi = P.min(axis=1), P.max(axis=1)
    idx, obs_id = city.tree.query(sh.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))
    z = (lo[idx, 2] <= city.top[obs_id] + 1.0e-9) & (hi[idx, 2] >= city.bottom[obs_id] - 1.0e-9)
    idx, obs_id = idx[z], obs_id[z]
    if not len(idx):
        return True
    hulls = sh.convex_hull(sh.multipoints(P[idx, :, :2]))
    keep = np.unique(idx[sh.intersects(city.tree.geometries[obs_id], hulls)])
    if not len(keep):
        return True
    if depth >= 25:
        return False
    a, b, c = H[keep].transpose(1, 0, 2)
    ab, bc = (a + b) / 2, (b + c) / 2
    m = (ab + bc) / 2
    return clear_hulls(
        city, np.concatenate([np.stack([a, ab, m], 1), np.stack([m, bc, c], 1)]), depth + 1
    )


def curve_check(city, ctrl):
    # Convert every span independently and evaluate true rational curvature
    # at the two one-sided limits plus 31 interior points on each span.
    n = len(ctrl)
    weights = np.exp(ctrl[:, 3] / 24)
    H = np.column_stack([ctrl[:, :3] * weights[:, None], weights])
    U = np.r_[0.0, 0.0, np.linspace(0.0, 1.0, n - 1), 1.0, 1.0]
    S = BSpline(U, H, 2)
    values = S(np.linspace(0.0, 1.0, 2 * (n - 2) + 1))
    a, c = values[:-1:2], values[2::2]
    b = 2 * values[1::2] - (a + c) / 2
    assert certified(city, ctrl)
    assert clear_hulls(city, np.stack([a, b, c], 1))
    a, b, c = [x[:, None, [0, 1, 3]] for x in (a, b, c)]
    t = np.linspace(0, 1, 33)[None, :, None]
    r = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
    dr = 2 * ((1 - t) * (b - a) + t * (c - b))
    ddr = 2 * (a - 2 * b + c)
    w = r[:, :, 2:]
    P = r[:, :, :2] / w
    v = (dr[:, :, :2] - P * dr[:, :, 2:]) / w
    acc = (ddr[:, :, :2] - P * ddr[:, :, 2:] - 2 * v * dr[:, :, 2:]) / w
    k = (
        np.abs(v[:, :, 0] * acc[:, :, 1] - v[:, :, 1] * acc[:, :, 0])
        / np.linalg.norm(v, axis=2) ** 3
    )
    assert np.isfinite(k).all() and k.max() <= 0.100000001
    return k.max()


def inspect_graph(city, raw, method, streets):
    if method == "low":
        assert (raw[1:-1, 2] == 20.0).all()
        assert all((tuple(u), tuple(v)) in streets for u, v in zip(raw[1:-2, :2], raw[2:-1, :2]))
        return 0
    inner = raw[2:-2]
    assert (raw[1 :: len(raw) - 3, 2] == inner[[0, -1], 2]).all()
    if method == "high":
        assert (raw[1:-1, 2] == 70.0).all()
    loc = (inner - city.vox[0]) / 10.0
    ind = np.rint(loc).astype(int)
    assert abs(loc - ind).max() < 1.0e-7
    n, ny, nx = city.field.shape
    x, y, z = ind.T
    assert ((ind >= 0) & (ind < [nx, ny, n])).all() and city.active[z, x + y * nx].all()
    move = np.abs(np.diff(ind, axis=0))
    assert (move <= 1).all() and np.isin(move.sum(1), [1, 2]).all()
    return ((move[:, 2] == 1) & (move.sum(1) == 2)).sum()


def verify_city(city, folder):
    name = CITIES[city.k]
    source = pd.read_csv(folder / (name + ".csv"), float_precision="round_trip").set_index(KEY)
    assert len(source) == 280 and source.index.is_unique
    pairs = city.rows.set_index("pair")
    streets = set()
    for x, y in city.low_edges:
        a, b = tuple(city.low_xy[x]), tuple(city.low_xy[y])
        streets.update([(a, b), (b, a)])
    assert obs(city.raw, city.b, 0.0, 70.0).free_points(city.term).all()
    passed = []
    seen = set()
    with gzip.open(folder / (name + ".jsonl.gz"), "rt") as fp:
        for line in fp:
            query = json.loads(line)
            key = tuple(query[x] for x in KEY)
            assert key not in seen
            seen.add(key)
            row = source.loc[key]
            pair = pairs.loc[query["pair"]]
            points = pair[["a_x", "a_y", "b_x", "b_y"]].to_numpy(dtype=float).reshape(2, 2)
            if query["direction"] == "BA":
                points = points[::-1]
            w = WEIGHTS[int(query["preference"][1:]) - 1] / scale(city.env, pair.distance_m)
            valid = {}
            traces = {}
            for m in METHODS:
                obj = query[m]
                raw = np.array(obj["raw"])
                assert row[m + "_status"] == obj["status"]
                if len(raw):
                    diag = inspect_graph(city, raw, m, streets)
                    assert np.isclose(
                        city.eval(raw)[:3] @ w, row[m + "_grid_J"], rtol=1.0e-9, atol=1.0e-10
                    )
                    assert city.free(raw[1:-1], corridor=m == "low")
                if obj["status"] != "valid":
                    assert pd.isna(row[m + "_J"])
                    continue
                try:
                    if m == "low":
                        xyz = raw
                        curved = np.nan
                    else:
                        ctrl = np.array(obj["ctrl"])
                        assert len(ctrl) == row[m + "_n_ctrl"]
                        assert np.allclose(ctrl[[0, -1], :3], raw[[1, -2]])
                        curved = curve_check(city, ctrl)
                        path = interpolate(ctrl, m == "high")
                        assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() <= 2.0 + 1.0e-8
                        xyz = np.vstack([raw[0], path, raw[-1]])
                    assert np.allclose(xyz[[0, -1], :2], points, atol=1.0e-7, rtol=0.0)
                    assert np.allclose(xyz[[1, -2], :2], points, atol=1.0e-7, rtol=0.0)
                    assert (xyz[[0, -1], 2] == 0).all()
                    assert city.free(xyz[1:-1], corridor=m == "low") and horizontal_check(
                        xyz[1:-1], m == "low"
                    )
                    xy = xyz[1:-1, :2]
                    discrete = _path_curvatures(xy).max(initial=0.0)
                    if m == "free3d":
                        y = replay_free(xyz, city.env)
                    else:
                        z = fixed_leg(xy, m, UAV, city.env)
                        y = np.array(
                            [
                                z[x]
                                for x in (
                                    "time",
                                    "energy",
                                    "risk",
                                    "ascent_m",
                                    "descent_m",
                                    "horizontal_time_s",
                                    "distance_m",
                                )
                            ]
                        )
                    final = row[[m + "_" + x for x in FIELDS]].to_numpy(dtype=float)
                    np.testing.assert_allclose(final, y, rtol=1.0e-8, atol=1.0e-6)
                    val = y[:3] @ w
                    np.testing.assert_allclose(val, row[m + "_J"], rtol=1.0e-8, atol=1.0e-9)
                    valid[m] = val
                    traces[m] = xyz
                    same_trace = None
                    if m == "free3d" and row.selected in traces:
                        other = traces[row.selected]
                        same_trace = bool(
                            xyz.shape == other.shape
                            and np.allclose(xyz, other, rtol=0, atol=1.0e-6)
                        )

                    passed.append(
                        dict(
                            zip(KEY, key),
                            method=m,
                            grid_ramps=diag,
                            same_as_dual_trace=same_trace,
                            discrete_peak_inv_m=discrete,
                            curve_sample_peak_inv_m=curved,
                            min_cruise_agl_m=xyz[1:-1, 2].min(),
                            max_cruise_agl_m=xyz[1:-1, 2].max(),
                            abs_J_error=abs(val - row[m + "_J"]),
                            **{
                                "abs_error_" + metric: abs(x)
                                for metric, x in zip(FIELDS, final - y)
                            },
                        )
                    )
                except Exception:
                    print("Failed verification", key, m, flush=True)
                    raise
            dual = [valid[m] for m in ["low", "high"] if m in valid]
            if dual:
                assert np.isclose(min(dual), valid[row.selected]) and np.isclose(
                    row.dual_J, min(dual)
                )
            else:
                assert row.selected == "none"
    assert len(seen) == 280
    return pd.DataFrame(passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cities", nargs="*", type=int, default=list(range(7)))
    a = p.parse_args()
    for k in a.cities:
        city = City(k, a.cache)
        verified = verify_city(city, a.out)
        del city
        print(CITIES[k], len(verified), verified.abs_J_error.max(), flush=True)
        verified.to_csv(a.out / (CITIES[k] + ".audit.csv"), index=False)
