"""Check the released building counts, road coverage and airspace comparisons."""

import argparse
from collections import Counter
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from uav_city_data.baselines.shortest_paths import _boundary_building, _build_obstacles
from uav_city_data.core.muta_core import prepare_city_map
from uav_city_data.validation.check_projection_distances import analyze
from uav_city_data.validation.dataset import add_dataset_argument, check_collection
from uav_city_data.visualization.plot_corridor_osm_coverage import compare


def read(path):
    return json.loads(path.read_bytes())


def check_map(area, row, out, sources, matches, networks):
    name = row.label
    data = area / "data/processed" / name
    path = data / f"{name}_environment.json"
    env = read(path)
    b = env["map_meta"]["bounds_local"]
    bounds = np.array([[b["min_x"], b["min_y"]], [b["max_x"], b["max_y"]]])
    buildings = [
        f
        for f in env["building_features"]
        if "water" not in (f.get("feature_type"), f.get("building_type"))
    ]
    retained = sum(not _boundary_building(f["polygon"], bounds) for f in buildings)
    np.testing.assert_equal(retained, row.building_feature_count)
    source = read(data / f"{name}_reference_map.json")
    corridors = read(data / f"{name}_uav_corridor_map.json")
    saved = read(area / "validation/urban/corridor_coverage.json")
    report, osm, manual, region = compare(
        source, corridors, saved["width_threshold_m"], 20, 10, 0.1
    )
    zone = manual.buffer(10, quad_segs=32).intersection(region)
    lines = [
        ("corridor", manual),
        ("covered", osm.intersection(zone)),
        ("uncovered", osm.difference(zone)),
    ]
    pd.DataFrame(
        [(kind, line.wkt) for kind, line in lines], columns=["network", "geometry_wkt"]
    ).to_csv(out / f"figure5c_{name}.csv", index=False)
    np.testing.assert_equal(
        report["osm"]["building_blocked_road_ids"], saved["osm"]["building_blocked_road_ids"]
    )
    pct = report["osm_coverage_percent"]
    np.testing.assert_allclose(pct, saved["osm_coverage_percent"])
    network = nx.Graph(
        [(r["start_intersection_id"], r["end_intersection_id"]) for r in env["road_segments"]]
    )
    np.testing.assert_equal(
        [network.number_of_nodes(), len(env["road_segments"]), nx.is_connected(network)],
        [row.junction_count, row.road_count, True],
    )
    obstacles = _build_obstacles(env, 20, bounds, 0, 2, exclude_boundary_buildings=True)
    if not all(obstacles.path_free(np.asarray(r["geometry"])) for r in env["road_segments"]):
        raise ValueError(f"Blocked corridor in {name}")
    networks.append(
        dict(
            area=row.study_area.split("/")[-1],
            before=len(buildings),
            excluded=len(buildings) - retained,
            retained=retained,
            junctions=network.number_of_nodes(),
            corridors=len(env["road_segments"]),
        )
    )
    heights = area / "validation/height_supplement/report.json"
    updates = read(heights)["updates"] if heights.exists() else []
    methods = {f["id"]: f["method"] for f in buildings}
    by_id = {f["id"]: f for f in buildings}
    after = Counter(methods.values())
    np.testing.assert_equal(after["External"], len(updates))
    for u in updates:
        key = u["id"]
        if methods[key] != "External" or by_id[key]["height"] != u["height"]:
            raise ValueError(f"Height mismatch in {name} for {key}")
        if u["iou"] < 0.5 or u["osm_coverage"] < 0.7:
            raise ValueError(f"Insufficient overlap in {name} for {key}")
        methods[key] = u["old_method"]
        matches.append(dict(city=name, id=key, iou=u["iou"], cov=u["osm_coverage"]))
    stages = (
        {"Before": Counter(methods.values()), "After": after} if updates else {"Unchanged": after}
    )
    for stage, counts in stages.items():
        for method in ("osm explicit height", "level", "External", "default"):
            sources.append(
                dict(
                    city=name,
                    stage=stage,
                    method=method,
                    count=counts[method],
                    total=len(buildings),
                    percentage=100 * counts[method] / len(buildings),
                )
            )
    return path, pct, prepare_city_map(env).risk.values.mean()


def check_costs(base, legs, risk_mean):
    """Verify weighted costs directly from the physical components and endpoint distances."""
    config = read(base / "voxel/experiment_config.json")
    samples = pd.DataFrame(read(base / "voxel/sampled_endpoint_pairs.json")["samples"])
    pd.testing.assert_frame_equal(
        samples[legs.columns.intersection(samples.columns)].sort_index(axis=1),
        legs[samples.columns.intersection(legs.columns)].sort_index(axis=1),
        check_dtype=False,
    )
    np.testing.assert_equal(len(legs), 40)
    np.testing.assert_allclose(
        np.hypot(legs.end_x - legs.start_x, legs.end_y - legs.start_y), legs.straight_distance_m
    )
    q = pd.read_csv(base / "voxel/queries.csv", float_precision="round_trip")
    index = ["city", "pair_id", "preference", "method"]
    expected = pd.MultiIndex.from_product(
        [config["cities"], legs.pair_id, config["weights"].keys(), config["methods"]], names=index
    )
    pd.testing.assert_index_equal(q.set_index(index).index.sort_values(), expected.sort_values())
    valid = q[q.status == "valid"]
    d = valid.pair_id.map(legs.set_index("pair_id").straight_distance_m).to_numpy()
    u = config["uav"]
    scale = np.column_stack(
        [
            d / u["airspeed"] + 20 / u["climb_speed"] + 20 / u["descent_speed"],
            d / u["airspeed"] * u["power"] + 20 * (u["climb_J_m"] + u["descent_J_m"]),
            np.maximum(1e-9, d * risk_mean),
        ]
    )
    weights = np.array([config["weights"][pref] for pref in valid.preference])
    values = valid[["time", "energy", "risk"]].to_numpy()
    np.testing.assert_allclose(
        (values * weights / scale).sum(axis=1), valid.weighted_cost, rtol=1e-9
    )
    return q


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
    networks, sources, matches, occupancy = [], [], [], []
    cross = args.dataset / "Cross_city_validation"
    paths, coverage, legs, queries, timings = [], [], [], [], []
    for a in pd.read_csv(args.dataset / "study_areas.csv").itertuples():
        area = args.dataset / a.study_area_folder
        source, pct, risk_mean = check_map(area, a, args.out, sources, matches, networks)
        paths.append(source)
        coverage.append(pct)
        base = area / "validation/airspace"
        legs.append(pd.read_csv(base / "endpoint_pairs.tsv", sep="\t"))
        queries.append(check_costs(base, legs[-1], risk_mean))
        occupancy.append(pd.read_csv(base / "occupancy.tsv", sep="\t"))
        timings.append(pd.read_csv(base / "voxel/timings.csv"))
    pd.DataFrame(networks).to_csv(args.out / "figure3.csv", index=False)
    sources, matches = pd.DataFrame(sources), pd.DataFrame(matches)
    pd.testing.assert_frame_equal(sources, pd.read_csv(cross / "urban/height_source_ratios.csv"))
    sources.to_csv(args.out / "figure5b.csv", index=False)
    matches.to_csv(args.out / "figure5a.csv", index=False)
    by_city = matches.groupby("city").iou.agg(["size", "median"])
    saved = pd.read_csv(cross / "urban/height_matches.csv").set_index("city").sort_index()
    pd.testing.assert_index_equal(by_city.index, saved.index)
    np.testing.assert_allclose(by_city, saved[["external", "median_iou"]])
    print(by_city)
    projection = analyze(paths)
    original = read(cross / "urban/projection.json")
    for field in (
        "segment_count",
        "max_absolute_relative_length_difference_percent",
        "max_absolute_segment_length_difference_m",
    ):
        np.testing.assert_allclose(projection[field], original[field])
    np.testing.assert_allclose(coverage, pd.read_csv(cross / "urban/coverage.csv").coverage_pct)
    pd.DataFrame({"city": [p.parent.name for p in paths], "coverage_pct": coverage}).to_csv(
        args.out / "figure5d.csv", index=False
    )
    print(projection["segment_count"], "corridors, mean coverage (%)", np.mean(coverage))
    occ = pd.read_csv(cross / "airspace/occupancy.tsv", sep="\t")
    pd.testing.assert_frame_equal(pd.concat(occupancy, ignore_index=True), occ)
    np.testing.assert_allclose(occ.occupied_area_m2 / occ.study_area_m2, occ.occupancy_fraction)
    occ.to_csv(args.out / "figure6a.csv", index=False)
    profile = occ.groupby("altitude_AGL_m").occupancy_fraction.mean() * 100
    print("Mean occupancy (%) at 20 m and 70 m", profile.loc[[20, 70]].tolist())
    legs = pd.concat(legs, ignore_index=True)
    for k in ("time", "energy", "risk"):
        change = 100 * (legs["high_" + k] / legs["low_" + k] - 1)
        np.testing.assert_allclose(change, legs[f"delta_{k}_pct"], atol=1e-8)
        print(k, "median change (%)", change.median())
    legs.to_csv(args.out / "figure6b.csv", index=False)
    key = ["city", "pair_id", "preference"]
    t = pd.concat(timings).groupby(key)
    np.testing.assert_equal(t.size().to_numpy(), np.full(1960, 5))
    np.testing.assert_equal(t.repeat.nunique().to_numpy(), np.full(1960, 5))
    q = pd.concat(queries)
    summary = read(cross / "airspace/voxel/summary.json")
    np.testing.assert_equal(
        q[q.status == "valid"].groupby("method").size().to_dict(), summary["valid_counts"]
    )
    for method, field in [("Dual-layer", "dual_ns"), ("3D-10m", "free3d_ns")]:
        saved = q[q.method == method].set_index(key).total_query_runtime_s.sort_index()
        measured = t[field].median().sort_index() / 1e9
        pd.testing.assert_index_equal(saved.index, measured.index)
        np.testing.assert_allclose(saved, measured, rtol=1e-10, atol=1e-14)
    paired = (
        q[q.status == "valid"]
        .pivot(index=key, columns="method", values=["weighted_cost", "total_query_runtime_s"])
        .dropna()
    )
    cost, duration = paired.weighted_cost, paired.total_query_runtime_s
    speedup = duration["3D-10m"] / duration["Dual-layer"]
    (duration * 1000).rename(columns={"3D-10m": "Free 3D"}).to_csv(args.out / "figure6c_ms.csv")
    np.testing.assert_equal(len(paired), summary["paired"])
    np.testing.assert_allclose(speedup.median(), summary["median_speedup"])
    print(len(paired), "paired queries, median speedup", speedup.median())
    change = 100 * (cost["Dual-layer"] / cost["3D-10m"] - 1)
    np.testing.assert_allclose(
        change.median(), summary["median_weighted_cost_difference_pct"], atol=1e-9
    )
    overall = change.groupby(level="preference").median()
    cities = change.groupby(level=["city", "preference"]).median().unstack()
    saved = pd.read_csv(cross / "airspace/voxel/city_preference_medians.csv")
    saved = saved.pivot(index="city", columns="preference", values="weighted_cost_dual_gap_pct")
    pd.testing.assert_frame_equal(cities, saved, atol=1e-9)
    cities.loc["All legs"] = overall
    cities.to_csv(args.out / "figure6d.csv")
    expected = pd.read_csv(cross / "airspace/voxel/quality_all_cities.csv")
    np.testing.assert_allclose(overall, expected.weighted_cost_gap_pct_median, atol=1e-9)
    print("Median cost change (%)", overall.round(3).to_dict())


if __name__ == "__main__":
    main()
