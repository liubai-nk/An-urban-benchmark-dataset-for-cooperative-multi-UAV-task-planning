"""Replay all saved paths using the baseline flight-leg evaluator. Run before plotting."""

from network import *
from dataclasses import replace
from uav_city_data.core.muta_core import _segment_metrics_with_fixed_layer as leg
from uav_city_data.baselines.shortest_paths import (
    _turn_angles_ok,
    _curvature_radius_ok,
    _path_curvatures,
)
from measure import OBJ
from collections import defaultdict

KEYS = ["city", "pair", "direction", "objective"]
METRICS = ["time", "energy", "risk", "ascent_m", "descent_m", "distance_m", "horizontal_time_s"]


def replay(idx, source):
    name = CITIES[idx]
    city, bb, digest = load(name)
    env = prepare_city_map(city)
    flat = replace(env, layer_heights={"low": 0.0, "high": 0.0})
    rows = pd.read_csv(source / "pairs.csv", float_precision="round_trip")
    rows = rows[rows.city == name]
    xy, i, j, corr, term = geometry(city, bb, rows)
    points = dict(zip(rows.pair, xy[term].reshape(-1, 2, 2)))
    assert len(points) == 20
    corridor_mask = obs(city, bb, 20.0, 20.0, corridor=True)
    cols = {}

    def column(lo, hi):
        key = tuple(sorted((lo, hi)))
        if key not in cols:
            cols[key] = obs(city, bb, *key)
        return cols[key]

    nodes = {tuple(pt): v for v, pt in enumerate(xy)}
    assert len(nodes) == len(xy)
    grid = {(int(a), int(b)) for a, b in zip(i, j)}
    streets = {(int(a), int(b)) for a, b in zip(i[corr], j[corr])}
    routes = json.loads((source / "routes" / (name + ".json")).read_text())
    assert len(routes) == 120
    audit = []
    summary = []
    for row in routes:
        record = dict(
            city=name,
            study_area=NAMES[idx],
            pair=row["pair"],
            direction=row["direction"],
            objective=row["objective"],
        )
        expected = points[row["pair"]][:: 1 if row["direction"] == "AB" else -1]
        criterion = OBJ.index(row["objective"])
        for method in ["low", "high", "free3d"]:
            candidate = row[method]
            xyz = np.array(candidate["path"])
            assert len(xyz) >= 4 and np.isfinite(xyz).all()
            np.testing.assert_allclose(xyz[[0, -1], :2], expected, atol=1e-8, rtol=0)
            assert xyz[0, 2] == xyz[-1, 2] == 0 and np.isin(xyz[1:-1, 2], HEIGHTS).all()
            dz = np.diff(xyz[:, 2])
            dh = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
            hz = dz == 0
            assert np.all((dh > 1e-8) == hz)
            assert np.all(np.abs(dz[1:-1][dz[1:-1] != 0.0]) == 10)
            for v in np.where(~hz)[0]:
                assert column(xyz[v, 2], xyz[v + 1, 2]).free_points(xyz[v : v + 1, :2])[0]
            path = xyz[np.r_[True, hz], :2]
            z = xyz[:-1, 2][hz]
            ids = [nodes[tuple(p)] for p in path]
            edges = [(min(a, b), max(a, b)) for a, b in zip(ids, ids[1:])]
            assert all(e in grid for e in edges)
            islow = np.array([e in streets for e in edges]) & (z == 20.0)
            if method == "low":
                assert islow.all()
            if method == "high":
                assert (z == 70.0).all()
            assert _curvature_radius_ok(path, 10.0)
            curvature = _path_curvatures(path)
            intervals = np.diff(path, axis=0)
            cos = (intervals[1:] * intervals[:-1]).sum(axis=1) / (dh[hz][1:] * dh[hz][:-1])
            corner = islow[1:] & islow[:-1]
            assert (cos >= -1 - 1e-9).all() and (cos[~corner] >= np.sqrt(0.5) - 1e-9).all()
            assert not any(a == b for a, b in zip(ids, ids[2:]))
            if not corner.any():
                assert _turn_angles_ok(path, 45.0)
            # Evaluate maximal constant-AGL pieces with the original baseline code.
            # Add each vertical transition once, explicitly accounting for ascent and descent.
            asc = np.maximum(dz, 0).sum()
            desc = np.maximum(-dz, 0).sum()
            np.testing.assert_allclose(asc, desc)
            vec = np.array(
                [
                    asc / UAV.climb_speed_m_s + desc / UAV.descent_speed_m_s,
                    asc * UAV.E_climb + desc * UAV.E_descent,
                    0.0,
                    asc,
                    desc,
                    0.0,
                    0.0,
                ]
            )
            exposure = 0.0
            for x, y in zip(np.where(~hz)[0][:-1], np.where(~hz)[0][1:]):
                if y == x + 1:
                    continue
                pts = xyz[x + 1 : y + 1, :2]
                height = xyz[y, 2]
                if height == 20.0:
                    # Recheck each actual edge; endpoints can join an annotated road.
                    for left, right in zip(pts, pts[1:]):
                        s, t = nodes[tuple(left)], nodes[tuple(right)]
                        mask = (
                            corridor_mask
                            if (min(s, t), max(s, t)) in streets
                            else column(height, height)
                        )
                        assert mask.path_free(np.stack([left, right]))
                else:
                    assert column(height, height).path_free(pts)
                raw = leg(pts, "low", UAV, flat)
                val = np.array([raw[k] for k in METRICS])
                exposure += val[2]
                val[2] *= 0.4 + 0.6 * (70.0 - height) / 50.0
                vec += val
            if method != "free3d":
                direct = leg(path, method, UAV, env)
                np.testing.assert_allclose(vec, [direct[k] for k in METRICS], rtol=1e-10, atol=1e-7)
            np.testing.assert_allclose(vec[0], vec[-1] + vec[3] / 3 + vec[4] / 2, rtol=1e-10)
            np.testing.assert_allclose(
                vec[1], 1000 * vec[-1] + 410 * vec[3] + 335 * vec[4], rtol=1e-10
            )
            value = vec[criterion]
            err = abs(value - candidate["cost"])
            np.testing.assert_allclose(candidate["cost"], value, rtol=1e-9, atol=1e-7)
            record[method] = value
            if method != "free3d" and candidate["selected"]:
                record["selected_layer"] = method
            if criterion == 2 and method != "free3d":
                record[method + "_exposure"] = exposure
            audit.append(
                dict(
                    **{k: record[k] for k in KEYS},
                    method=method,
                    **dict(zip(METRICS, vec)),
                    exposure=exposure,
                    agl_ascent_m=asc,
                    agl_descent_m=desc,
                    terrain_ascent_m=vec[3] - asc,
                    terrain_descent_m=vec[4] - desc,
                    flight_altitudes_m="/".join(str(int(t)) for t in np.unique(z)),
                    changes_in_cruise_level=int(np.count_nonzero(np.diff(z))),
                    expanded=candidate["expanded"],
                    max_curvature_m_inv=curvature.max(initial=0),
                    max_open_turn_deg=np.rad2deg(
                        np.arccos(np.clip(cos[~corner].min(initial=1), -1, 1))
                    ),
                    cost_error_abs=err,
                    relative_error=err / value,
                )
            )
        l, h, f = [record[k] for k in ["low", "high", "free3d"]]
        assert min(l, h, f) > 0
        record["dual"] = min(l, h)
        assert np.isclose(record[record["selected_layer"]], min(l, h))
        record["b_change_pct"] = 100 * (h / l - 1)
        if criterion == 2:
            record["b_exposure_pct"] = 100 * (record["high_exposure"] / record["low_exposure"] - 1)
        record["d_increase_pct"] = 100 * (min(l, h) / f - 1)
        assert record["d_increase_pct"] >= -1e-6
        if abs(record["d_increase_pct"]) < 1e-6:
            record["d_increase_pct"] = 0.0
        summary.append(record)
    print(name, "verified", len(audit), "paths", flush=True)
    return pd.DataFrame(audit), pd.DataFrame(summary)


def summarize(source):
    pairs = pd.read_csv(source / "pairs.csv")
    assert (
        pairs.groupby(["city", "band"]).size().eq(10).all()
        and pairs.pair.is_unique
        and len(pairs) == 140
    )
    for r in pairs.itertuples():
        np.testing.assert_allclose(r.distance_m, np.hypot(r.b_x - r.a_x, r.b_y - r.a_y))
        assert (0.45 <= r.fraction <= 0.55) if r.band == "medium" else (0.85 <= r.fraction <= 1.0)
    rt = pd.read_csv(source / "timings.csv")
    assert (rt.groupby(KEYS).size() == 5).all() and len(rt) == 4200
    assert (rt[["dual_ns", "free3d_ns"]] > 0).all().all()
    timing = rt.groupby(KEYS)[["dual_ns", "free3d_ns"]].median().reset_index()
    timing["time_ratio"] = timing.free3d_ns / timing.dual_ns
    checks = []
    costs = []
    for k, c in enumerate(CITIES):
        a, b = replay(k, source)
        checks.append(a)
        costs.append(b)
    audit = pd.concat(checks, ignore_index=True)
    x = pd.concat(costs, ignore_index=True).merge(timing, on=KEYS, validate="one_to_one")
    x = x.merge(
        pairs[["city", "pair", "band", "distance_m", "fraction"]],
        on=["city", "pair"],
        validate="many_to_one",
    )
    assert len(audit) == 2520 and len(x) == 840
    assert x.groupby(["pair", "direction"]).size().eq(3).all()
    q = x[x.objective == "risk"].sort_values(["pair", "direction"])
    for col in ["low", "high", "free3d"]:
        np.testing.assert_allclose(
            q[col].to_numpy()[::2], q[col].to_numpy()[1::2], rtol=1e-8, atol=1e-7
        )
    stats = []
    for area in NAMES + ["Pooled"]:
        for band in ["medium", "long", "both"]:
            subset = x.copy()
            if area != "Pooled":
                subset = subset[subset.study_area.eq(area)]
            if band != "both":
                subset = subset[subset.band.eq(band)]
            for objective in OBJ + ["exposure"]:
                sub = subset[subset.objective.eq("risk" if objective == "exposure" else objective)]
                diff = sub.b_exposure_pct if objective == "exposure" else sub.b_change_pct
                row = dict(
                    study_area=area,
                    band=band,
                    objective=objective,
                    n=len(sub),
                    lower_wins=(diff > 1e-6).sum(),
                    higher_wins=(diff < -1e-6).sum(),
                    ties=(diff.abs() <= 1e-6).sum(),
                )
                for key, y in [("b", diff), ("d", sub.d_increase_pct), ("ratio", sub.time_ratio)]:
                    if objective == "exposure" and key != "b":
                        continue
                    for field, quant in [
                        ("min", 0),
                        ("q25", 0.25),
                        ("median", 0.5),
                        ("q75", 0.75),
                        ("max", 1.0),
                    ]:
                        row[key + "_" + field] = y.quantile(quant)
                if objective != "exposure":
                    row["d_positive"] = (sub.d_increase_pct > 1e-6).sum()
                stats.append(row)
    for name, df in [("validated_paths", audit), ("queries", x), ("summary", pd.DataFrame(stats))]:
        df.to_csv(source / (name + ".csv"), index=False, float_format="%.14g")
    print(
        "Worst relative error",
        audit.relative_error.max(),
        "curvature",
        audit.max_curvature_m_inv.max(),
    )
    print("Timing", x[["dual_ns", "free3d_ns", "time_ratio"]].describe().to_string())
    print(pd.DataFrame(stats).query("study_area=='Pooled'").round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "results")
    summarize(p.parse_args().data)
