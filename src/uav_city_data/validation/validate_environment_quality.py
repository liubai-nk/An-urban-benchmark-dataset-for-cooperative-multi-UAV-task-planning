#!/usr/bin/env python3
"""Audit converted reference maps or complete UAV environments.

Run with uav-city validate-environment --reference-maps
to audit data/*/*_reference_map.json. Omit the flag for the environment audit.
Outputs JSON records, a readable log, and PNG/PDF figures; inputs are read-only.
"""
import argparse
import contextlib
from collections import Counter
import io
import json
import random
from pathlib import Path

from uav_city_data.paths import ROOT, RAW, INTERIM, PROCESSED, resolve_recorded, city_raw_file

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uav_city_data.preprocessing.convert_osm_city as osm
import uav_city_data.preprocessing.convert_osm_worldpop_city as pop
from uav_city_data.preprocessing.merge_ecmwf_wind_grib import add_wind_to_city


HEIGHT_METHODS = (osm.OSM_EXPLICIT_HEIGHT_METHOD, "level", "default", "External")


def audit_external(path, city, osm_diagnostics, selected_report=None, selected_ids=None):
    """Check imported heights and footprint matches against the supplement report."""
    features = {
        f["id"]: f
        for f in city["building_features"]
        if f.get("method") == "External" and (selected_ids is None or f["id"] in selected_ids)
    }
    if not features:
        return None, {}
    stem = path.name.removesuffix("_environment.json").removesuffix("_reference_map.json")
    report_paths = [
        path.with_name(stem + suffix)
        for suffix in (
            "_citygml_height_report.json",
            "_csv_height_report.json",
            "_bdtopo_height_report.json",
            "_barcelona_height_report.json",
            "_shenzhen_height_report.json",
            "_guangdong_height_report.json",
        )
    ]
    available = [p for p in report_paths if p.is_file()]
    interim_report = INTERIM / stem / "report.json"
    if not available and interim_report.is_file():
        available.append(interim_report)
    if selected_report is None and len(available) > 1:
        parts, combined_updates = [], {}
        overlaps = []
        for report_file in available:
            ids = {u["id"] for u in json.loads(report_file.read_text())["updates"]}
            overlaps.extend(sorted(ids & combined_updates.keys()))
            item, updates = audit_external(path, city, osm_diagnostics, report_file, ids)
            parts.append(item)
            combined_updates.update(updates)
        all_external_ids = {
            f["id"] for f in city["building_features"] if f.get("method") == "External"
        }
        unreported = sorted(all_external_ids - combined_updates.keys())
        pairs = [pair for item in parts for pair in item.get("estimate_vs_external_pairs", [])]
        status = (
            "passed"
            if all(item["status"] == "passed" for item in parts) and not overlaps and not unreported
            else "failed"
        )
        return (
            dict(
                status=status,
                reports=parts,
                buildings=len(all_external_ids),
                report_updates=len(combined_updates),
                duplicate_report_ids=overlaps,
                unreported_external_ids=unreported,
                source_checked=all(item.get("source_checked") for item in parts),
                estimate_vs_external_metrics={
                    method: metrics([p for p in pairs if p["old_method"] == method])
                    for method in ("default", "level")
                },
                estimate_vs_external_pairs=pairs,
            ),
            combined_updates,
        )
    report_path = selected_report or (available[0] if available else report_paths[0])
    if not report_path.is_file():
        return (
            dict(
                status="missing_report",
                reports=[str(p) for p in report_paths],
                buildings=len(features),
            ),
            {},
        )
    report = json.loads(report_path.read_text())
    updates = {u["id"]: u for u in report["updates"]}
    source_path = Path(
        report.get(
            "external_database",
            report.get(
                "citygml", report.get("gpkg", report.get("shapefiles", report.get("csv", "")))
            ),
        )
    )
    try:
        source_path = resolve_recorded(source_path, report_path)
    except FileNotFoundError:
        pass
    source_files = [u.get("source_file", u.get("file")) or "" for u in report["updates"]]
    source_kind = (
        "CityGML"
        if "citygml" in report
        or any(f.endswith(".gml") for f in source_files)
        or source_path.is_dir()
        and any(source_path.glob("*.gml"))
        else ("BDTOPO" if "gpkg" in report or source_path.suffix.lower() == ".gpkg" else "CSV")
    )
    if (
        "shapefiles" in report
        or any(f.endswith(".shp") for f in source_files)
        or source_path.is_dir()
        and any(source_path.glob("*.shp"))
    ):
        source_kind = "Shenzhen"
    if not source_path.exists():
        root = ROOT
        candidates = [path.parent / source_path, root / source_path]
        # Some source directories were renamed after the supplement report was written.
        if len(source_path.parts) > 1:
            candidates.extend(root.glob("*/" + "/".join(source_path.parts[1:])))
        if source_kind == "CSV":
            candidates.extend(path.parent.glob("*.csv"))
        source_path = next(
            (candidate for candidate in candidates if candidate.exists()), source_path
        )
    sources = None
    from uav_city_data.preprocessing.supplement_citygml_heights import polygonal
    from shapely.geometry import Polygon

    if source_kind == "CityGML" and source_path.is_dir():
        from uav_city_data.preprocessing.supplement_citygml_heights import read_sources

        raw_sources, _ = read_sources(source_path, city["map_meta"])
        sources = {(item["file"], item["source_id"]): item for item in raw_sources}
    elif source_kind == "CSV" and source_path.is_file():
        from uav_city_data.preprocessing.supplement_sf_csv_heights import read_sources

        raw_sources, _ = read_sources(source_path, city["map_meta"])
        sources = {item["source_id"]: item for item in raw_sources}
    elif source_kind == "BDTOPO" and source_path.is_file():
        from uav_city_data.preprocessing.supplement_bdtopo_heights import read_sources

        raw_sources, _ = read_sources(source_path, city["map_meta"])
        sources = {item["source_id"]: item for item in raw_sources}
    elif source_kind == "Shenzhen" and source_path.is_dir():
        from uav_city_data.preprocessing.supplement_shenzhen_heights import (
            read_sources,
            MAX_TRANSLATION_M,
        )

        search_radius = (
            MAX_TRANSLATION_M if any("match_translation_m" in u for u in report["updates"]) else 0
        )
        raw_sources, _ = read_sources(source_path, city["map_meta"], search_radius_m=search_radius)
        sources = {item["source_id"]: item for item in raw_sources}
    errors, pairs = [], []
    for fid, feature in features.items():
        update = updates.get(fid)
        if update is None:
            errors.append(dict(id=fid, fields=["missing_report_update"]))
            continue
        fields = []
        if feature["height"] != update["height"]:
            fields.append("report_height")
        if update["iou"] < 0.5 or update["osm_coverage"] < 0.7:
            fields.append("reported_overlap_threshold")
        original = osm_diagnostics.get(fid)
        if original is None or original.get("method") not in {"default", "level"}:
            fields.append("original_method_not_default_or_level")
        else:
            if original["height"] != update["old_height"]:
                fields.append("old_height")
            if original["method"] != update.get("old_method", "default"):
                fields.append("old_method")
        if sources is not None:
            source = sources.get(
                (update.get("source_file", update.get("file")), update["source_id"])
                if source_kind == "CityGML"
                else update["source_id"]
            )
            if source is None:
                fields.append("missing_external_building")
            else:
                if abs(feature["height"] - source["height"]) > 1e-6:
                    fields.append("source_height")
                footprint = polygonal(Polygon(feature["polygon"], feature.get("holes", [])))
                geometry = source["geometry"]
                if source_kind == "Shenzhen" and "match_translation_m" in update:
                    from shapely.affinity import translate

                    dx, dy = update["match_translation_m"]
                    geometry = translate(geometry, xoff=dx, yoff=dy)
                overlap = footprint.intersection(geometry).area
                coverage = overlap / footprint.area if footprint.area else 0
                union_area = footprint.area + geometry.area - overlap
                iou = overlap / union_area if union_area else 0
                if abs(iou - update["iou"]) > 1e-6 or abs(coverage - update["osm_coverage"]) > 1e-6:
                    fields.append("recomputed_overlap")
                if iou < 0.5 or coverage < 0.7:
                    fields.append("recomputed_overlap_threshold")
        if fields:
            errors.append(dict(id=fid, fields=fields))
        pairs.append(
            dict(
                id=fid,
                old_method=update.get("old_method", "default"),
                reference_m=update["height"],
                prediction_m=update["old_height"],
            )
        )
    missing = sorted(set(updates) - set(features))
    duplicates = sorted(
        fid for fid, count in Counter(u["id"] for u in report["updates"]).items() if count > 1
    )
    passed = (
        not errors
        and not missing
        and not duplicates
        and not report.get("dry_run", False)
        and not report_path.stem.endswith("_dry_run")
        and report["updated_count"] == len(updates)
    )
    return (
        dict(
            status=(
                "failed"
                if not passed
                else ("passed" if sources is not None else "source_unavailable")
            ),
            report_checks_passed=passed,
            report=str(report_path),
            source_kind=source_kind,
            source_path=str(source_path),
            source_checked=sources is not None,
            buildings=len(features),
            report_updates=len(updates),
            mismatches=errors,
            missing_environment_ids=missing,
            duplicate_report_ids=duplicates,
            estimate_vs_external_metrics={
                method: metrics([p for p in pairs if p["old_method"] == method])
                for method in ("default", "level")
            },
            estimate_vs_external_pairs=pairs,
        ),
        updates,
    )


def metrics(pairs):
    if not pairs:
        return {"n": 0, "mae_m": None, "bias_m": None, "rmse_m": None}
    error = np.array([p["prediction_m"] - p["reference_m"] for p in pairs])
    return dict(
        n=len(pairs),
        mae_m=float(np.mean(abs(error))),
        bias_m=float(error.mean()),
        rmse_m=float(np.sqrt(np.mean(error**2))),
    )


def audit_city(path, seed, sample_per_method, wind):
    city = json.loads(path.read_text())
    source = city_raw_file(path.parent.name, "*.osm", path.parent)
    reference_path = path.with_name(path.name.replace("_environment.json", "_reference_map.json"))
    reference = json.loads(reference_path.read_text())
    expected = {f["id"]: f for f in reference["building_features"]}
    actual = {f["id"]: f for f in city["building_features"]}
    buildings = [f for f in city["building_features"] if f.get("feature_type") != "water"]
    # OSM reconstruction is diagnostic only; the converted JSON is the source contract.
    osm_rebuilt = osm.convert_osm(
        source,
        include_reference_roads=False,
        min_water_area_m2=reference["map_meta"].get("minimum_water_area_m2", 1000),
    )
    osm_diagnostics = {f["id"]: f for f in osm_rebuilt["building_features"]}
    diagnostics = {
        fid: {**osm_diagnostics.get(fid, {}), **feature} for fid, feature in expected.items()
    }
    mismatches = []
    for fid, feature in actual.items():
        if fid not in expected:
            mismatches.append(dict(id=fid, fields=["unexpected_id"]))
            continue
        fields = sorted(
            k
            for k in set(feature) | set(expected[fid])
            if (k in feature) != (k in expected[fid]) or feature.get(k) != expected[fid].get(k)
        )
        if fields:
            mismatches.append(dict(id=fid, fields=fields))
    external, external_updates = audit_external(path, city, osm_diagnostics)
    methods = list(HEIGHT_METHODS) + sorted(
        {f.get("method") for f in buildings} - set(HEIGHT_METHODS), key=str
    )
    rng = random.Random(f"{seed}:{path.parent.name}")
    samples = []
    for method in methods:
        candidates = sorted(
            (f for f in buildings if f.get("method") == method), key=lambda f: f["id"]
        )
        for f in rng.sample(candidates, min(len(candidates), sample_per_method)):
            diag = diagnostics.get(f["id"], {})
            samples.append(
                dict(
                    id=f["id"],
                    method=method,
                    height=f["height"],
                    min_height=f["min_height"],
                    source_osm_type=diag.get("source_osm_type"),
                    source_osm_id=diag.get("source_osm_id"),
                    matches_source_json=f == expected.get(f["id"]),
                )
            )
            if method == "External":
                samples[-1]["external_source"] = external_updates.get(f["id"])

    # Restrict masking to retained standalone ways: no ambiguous relation tag inheritance.
    _, ways, _, _ = osm.parse_osm(source)
    ways = {w["id"]: w for w in ways}
    for sample in samples:
        if sample["source_osm_type"] == "way" and sample["source_osm_id"] in ways:
            sample["raw_osm_tags"] = ways[sample["source_osm_id"]]["tags"]
        if sample["source_osm_type"] and sample["source_osm_id"] is not None:
            sample["osm_url"] = (
                f"https://www.openstreetmap.org/{sample['source_osm_type']}/{sample['source_osm_id']}"
            )
    pairs = {"level": [], "default": []}
    for f in buildings:
        diag = diagnostics.get(f["id"], {})
        if (
            f.get("method") == "External"
            or diag.get("source_osm_type") != "way"
            or diag.get("source_osm_id") not in ways
        ):
            continue
        tags = ways[diag["source_osm_id"]]["tags"]
        height = osm._parse_length_m(tags.get("height"))
        if height is None or height <= 0:
            continue
        masked = {k: v for k, v in tags.items() if k != "height"}
        pred, method = osm._height_from_tags(masked, 18.0)
        if method == "level":
            pairs["level"].append(
                dict(
                    id=f["id"],
                    source_osm_id=diag["source_osm_id"],
                    reference_m=height,
                    prediction_m=pred,
                    is_building_part=f.get("is_building_part", False),
                )
            )
        default_tags = {
            k: v for k, v in masked.items() if k not in ("building:levels", "roof:levels")
        }
        pred, _ = osm._height_from_tags(default_tags, 18.0)
        pairs["default"].append(
            dict(
                id=f["id"],
                source_osm_id=diag["source_osm_id"],
                reference_m=height,
                prediction_m=pred,
                is_building_part=f.get("is_building_part", False),
            )
        )

    # Replay population processing while recording actual input/output of NoData filling.
    fill = pop.fill_nodata_population_cells
    fill_audit = {}

    def observed_fill(values, mask):
        before = values.copy()
        result, count = fill(values, mask)
        fill_audit.update(
            valid_cells_changed=int(np.count_nonzero(result[~mask] != before[~mask])),
            valid_zero_cells=int(np.count_nonzero((before == 0) & ~mask)),
            valid_negative_cells=int(np.count_nonzero((before < 0) & ~mask)),
            filled_cells=int(count),
        )
        return result, count

    pop.fill_nodata_population_cells = observed_fill
    try:
        raster = city_raw_file(path.parent.name, "*_pop_*.tif", path.parent)
        counts, meta = pop.read_population_counts(
            raster, city["map_meta"]["bounds_wgs84"], city["map_meta"]["origin_wgs84"]
        )
    finally:
        pop.fill_nodata_population_cells = fill
    saved = np.asarray(city["risk_field"]["population_grid"]["values"])
    population = dict(
        fill_audit,
        source_nodata=meta["source_nodata_value"],
        source_nodata_cells=meta["source_nodata_cell_count"],
        shape_matches=saved.shape == counts.shape,
        max_abs_replay_error=(
            float(np.max(abs(saved - counts))) if saved.shape == counts.shape else None
        ),
        bounds_match=meta["bounds_local"] == city["risk_field"]["population_grid"]["bounds_local"],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        fresh_wind = add_wind_to_city({"map_meta": city["map_meta"]}, wind)["wind_field"]
    wind_check = dict(
        time_matches=fresh_wind["valid_time_utc"] == city["wind_field"]["valid_time_utc"],
        max_abs_replay_error=max(
            abs(fresh_wind["base"][k] - city["wind_field"]["base"][k]) for k in ("wx", "wy")
        ),
    )
    terrain = None
    if "terrain_field" in city:
        # Separate scalar interpolation implementation using source GeoTIFF tags.
        from PIL import Image
        from pyproj import Transformer

        t = city["terrain_field"]
        grid = t["grid"]
        z = np.asarray(t["elevation_m"])
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(city_raw_file(path.parent.name, t["source_file"], path.parent)) as im:
            scale, tie = im.tag_v2[33550], im.tag_v2[33922]
            nodata = float(im.tag_v2[42113])
            transformer = Transformer.from_crs(4326, 26910, always_xy=True)
            errors = []
            for index in rng.sample(range(z.size), min(200, z.size)):
                row, col = divmod(index, z.shape[1])
                x = grid["x_min_m"] + col * (grid["x_max_m"] - grid["x_min_m"]) / (z.shape[1] - 1)
                y = grid["y_min_m"] + row * (grid["y_max_m"] - grid["y_min_m"]) / (z.shape[0] - 1)
                origin = city["map_meta"]["origin_wgs84"]
                lat = origin["lat"] + np.degrees(y / 6378137)
                lon = origin["lon"] + np.degrees(x / (6378137 * np.cos(np.radians(origin["lat"]))))
                east, north = transformer.transform(lon, lat)
                c = (east - tie[3]) / scale[0] - 0.5
                r = (tie[4] - north) / scale[1] - 0.5
                ci, ri = int(np.floor(c)), int(np.floor(r))
                dc, dr = c - ci, r - ri
                a = np.asarray(im.crop((ci, ri, ci + 2, ri + 2)), dtype=float)
                if np.any(a == nodata):
                    raise ValueError("Terrain validation encountered NoData")
                value = (1 - dr) * ((1 - dc) * a[0, 0] + dc * a[0, 1]) + dr * (
                    (1 - dc) * a[1, 0] + dc * a[1, 1]
                )
                errors.append(float(z[row, col] - value))
        terrain = dict(
            n=len(errors),
            max_abs_error_m=max(abs(v) for v in errors),
            tolerance_m=0.000501,
            passed=max(abs(v) for v in errors) <= 0.000501,
        )
    return dict(
        city=path.parent.name,
        environment=str(path),
        reference_map=str(reference_path),
        building_comparison_source="converted_city_json",
        external=external,
        buildings=len(buildings),
        method_counts={str(m): sum(f.get("method") == m for f in buildings) for m in methods},
        conversion_mismatches=mismatches,
        missing_ids=sorted(expected.keys() - actual.keys()),
        invalid_vertical_count=sum(
            f["min_height"] < 0 or f["min_height"] >= f["height"] for f in buildings
        ),
        audit_samples=samples,
        height_metrics={k: metrics(v) for k, v in pairs.items()},
        height_pairs=pairs,
        population=population,
        wind=wind_check,
        terrain=terrain,
    )


def audit_reference_map(path):
    """Compare a supplemented reference map with its source OSM conversion."""
    city = json.loads(path.read_text())
    source = RAW / path.parent.name / (path.name.removesuffix("_reference_map.json") + ".osm")
    if not source.is_file():
        source = path.with_name(path.name.removesuffix("_reference_map.json") + ".osm")
    features = city["building_features"]
    buildings = [f for f in features if f.get("feature_type") != "water"]
    method_counts = dict(Counter(str(f.get("method")) for f in buildings))
    invalid = [
        f["id"]
        for f in buildings
        if not isinstance(f.get("height"), (int, float))
        or not isinstance(f.get("min_height"), (int, float))
        or not 0 <= f["min_height"] < f["height"]
    ]
    duplicate_ids = sorted(
        fid for fid, count in Counter(f["id"] for f in features).items() if count > 1
    )
    result = dict(
        city=path.parent.name,
        reference_map=str(path),
        osm=str(source),
        buildings=len(buildings),
        water_features=len(features) - len(buildings),
        method_counts=method_counts,
        invalid_vertical_ids=invalid,
        unknown_method_counts={k: v for k, v in method_counts.items() if k not in HEIGHT_METHODS},
        duplicate_ids=duplicate_ids,
    )
    if not source.is_file():
        result.update(status="missing_osm", osm_comparison=None, external=None)
        return result
    rebuilt = osm.convert_osm(
        source,
        include_reference_roads=False,
        min_water_area_m2=city["map_meta"].get("minimum_water_area_m2", 1000),
    )
    original = {f["id"]: f for f in rebuilt["building_features"]}
    current = {f["id"]: f for f in features}
    mismatches = []
    for fid in sorted(original.keys() & current.keys()):
        before, after = original[fid], current[fid]
        # Supplements are allowed to change only height and method.
        allowed = {"height", "method"} if after.get("method") == "External" else set()
        fields = sorted(
            k
            for k in set(before) | set(after)
            if k not in allowed and ((k in before) != (k in after) or before.get(k) != after.get(k))
        )
        if fields:
            mismatches.append(dict(id=fid, fields=fields))
    comparison = dict(
        missing_ids=sorted(original.keys() - current.keys()),
        unexpected_ids=sorted(current.keys() - original.keys()),
        attribute_mismatches=mismatches,
    )
    external, _ = audit_external(path, city, original)
    result.update(osm_comparison=comparison, external=external)
    result["status"] = (
        "passed"
        if not invalid
        and not duplicate_ids
        and not result["unknown_method_counts"]
        and not comparison["missing_ids"]
        and not comparison["unexpected_ids"]
        and not mismatches
        and (external is None or external["status"] == "passed")
        else "needs_review"
    )
    return result


def audit_reference_maps(data, output):
    paths = sorted(data.glob("*/*_reference_map.json"))
    if not paths:
        raise SystemExit(f"No reference maps found under {data}")
    results = []
    for path in paths:
        result = audit_reference_map(path)
        results.append(result)
        print(result["city"], result["status"], result["method_counts"], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        scope="reference_maps",
        limitations=[
            "OSM reconstruction checks source consistency, not independently surveyed height accuracy.",
            "External source checks require a current supplement report and the original source dataset.",
            "Feature counts include building parts; water features are reported separately.",
        ],
        cities=results,
    )
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    )
    lines = ["Reference map quality validation", ""]
    for r in results:
        comparison = r["osm_comparison"]
        lines.extend(
            [
                f"{r['city']}: {r['status']}",
                f"  Reference map: {r['reference_map']}",
                f"  Buildings={r['buildings']}; water={r['water_features']}; methods={r['method_counts']}",
                f"  Invalid heights={len(r['invalid_vertical_ids'])}; duplicate IDs={len(r['duplicate_ids'])}; unknown methods={r['unknown_method_counts']}",
                f"  OSM comparison: {None if comparison is None else {k:len(v) for k,v in comparison.items() if isinstance(v,list)}}",
                f"  External: {None if r['external'] is None else {k:v for k,v in r['external'].items() if k in ('status','report','source_kind','source_checked','buildings','report_updates')}}",
                "",
            ]
        )
    (output / "validation.log").write_text("\n".join(lines))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    pos = np.arange(len(results))
    names = [
        ("Tokyo/Shibuya" if r["city"] == "Japan" else r["city"].replace("_", " ")) for r in results
    ]
    methods = (
        [m for m in HEIGHT_METHODS if m != "default"]
        + sorted({m for r in results for m in r["method_counts"]} - set(HEIGHT_METHODS))
        + ["default"]
    )
    colors = {
        osm.OSM_EXPLICIT_HEIGHT_METHOD: "#4daf4a",
        "level": "#377eb8",
        "External": "#984ea3",
        "default": "#e68632",
    }
    bottom = np.zeros(len(results))
    for method in methods:
        values = np.array(
            [
                100 * r["method_counts"].get(method, 0) / r["buildings"] if r["buildings"] else 0
                for r in results
            ]
        )
        ax.bar(pos, values, bottom=bottom, label=method, color=colors.get(method, "#888888"))
        bottom += values
    ax.set(
        xticks=pos,
        xticklabels=names,
        ylabel="Building features (%)",
        ylim=(0, 100),
        title="Reference map building height provenance",
    )
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"reference_height_provenance.{ext}", dpi=220)
    plt.close(fig)
    print("Outputs:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROCESSED)
    parser.add_argument(
        "--output", type=Path, help="Output directory (default depends on audit mode)"
    )
    parser.add_argument(
        "--reference-maps", action="store_true", help="Audit data/*/*_reference_map.json"
    )
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--sample-per-method", type=int, default=20)
    args = parser.parse_args()
    if args.reference_maps:
        audit_reference_maps(
            args.data, args.output or ROOT / "reports/validation/reference_quality"
        )
        return
    args.output = args.output or ROOT / "reports/validation/environment_quality"
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for path in sorted(args.data.glob("*/*_environment.json")):
        result = audit_city(
            path, args.seed, args.sample_per_method, RAW / "wind/2024_April_05_1100.grib"
        )
        results.append(result)
        print(result["city"], result["height_metrics"], flush=True)
    limitations = [
        "OSM explicit heights are reference labels, not independently measured ground truth.",
        "Buildings are compared with the converted reference JSON, including External heights and all attributes. Population/wind replay proves reproducibility, not independent accuracy.",
        "External checks verify supplement-report provenance, source heights and footprint overlap when source GML/CSV is available; this is not independent surveyed accuracy or an ambiguity-policy replay.",
        "External features are excluded from OSM height masking. Their original default and level estimates are evaluated separately against external reference heights.",
        "Height masking includes only retained standalone ways with explicit positive heights; relation features are excluded.",
        "Height errors are feature-weighted; building parts may be correlated. Samples with explicit heights may not represent missing-height buildings.",
        "Default-height rules were previously informed by these extracts; no training manifest exists. Default masking is exploratory in-sample assessment, NOT held-out validation.",
        "Population grid replay assumes the production default resolution of 100 m; wind replay verifies the stored snapshot, not local wind realism.",
        "Terrain is checked against source DEM, not independent surveyed elevations. No manual imagery review has been performed.",
    ]
    # Actual AOIs contain no valid negative population cells; test that branch explicitly.
    sentinel_test = np.array([[0.0, -2.0, 5.0], [3.0, -99999.0, 7.0]], dtype=np.float32)
    mask = sentinel_test == -99999.0
    filled, count = pop.fill_nodata_population_cells(sentinel_test, mask)
    synthetic_check = dict(
        valid_zero_preserved=bool(filled[0, 0] == 0),
        valid_negative_preserved=bool(filled[0, 1] == -2),
        all_valid_cells_preserved=bool(np.array_equal(filled[~mask], sentinel_test[~mask])),
        filled_nodata_cells=int(count),
    )
    report = dict(
        seed=args.seed,
        sample_per_method=args.sample_per_method,
        limitations=limitations,
        synthetic_nodata_check=synthetic_check,
        cities=results,
    )
    (args.output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    )
    lines = [
        "Environment quality validation",
        f"Seed: {args.seed}",
        *limitations,
        f"Synthetic NoData test (not observed AOI data): {synthetic_check}",
        "",
    ]
    for r in results:
        lines.extend(
            [
                r["city"],
                f"  Buildings={r['buildings']}; methods={r['method_counts']}",
                f"  Reference JSON mismatches={len(r['conversion_mismatches'])}; missing={len(r['missing_ids'])}; invalid vertical={r['invalid_vertical_count']}",
                f"  External: {None if r['external'] is None else {k:v for k,v in r['external'].items() if k not in ('estimate_vs_external_pairs', 'mismatches')}}",
                f"  Stratified audit n={len(r['audit_samples'])}",
                f"  Height masking: {r['height_metrics']}",
                f"  Population: {r['population']}",
                f"  Wind: {r['wind']}",
                f"  Terrain: {r['terrain']}",
                "",
            ]
        )
    (args.output / "validation.log").write_text("\n".join(lines))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    names = [
        ("Tokyo/Shibuya" if r["city"] == "Japan" else r["city"].replace("_", " ")) for r in results
    ]
    pos = np.arange(len(results))
    for ax, method, title in zip(
        axes[0],
        ("level", "default"),
        ("Floor-based height estimate", "Default height estimate (exploratory)"),
    ):
        for i, r in enumerate(results):
            pairs = r["height_pairs"][method]
            if pairs:
                ref = [p["reference_m"] for p in pairs]
                pred = [p["prediction_m"] for p in pairs]
                ax.scatter(ref, pred, s=9, alpha=0.35, label=f"{names[i]} (n={len(pairs)})")
        upper = (
            max(
                [
                    p[k]
                    for r in results
                    for p in r["height_pairs"][method]
                    for k in ("reference_m", "prediction_m")
                ],
                default=1,
            )
            * 1.05
        )
        ax.plot([0, upper], [0, upper], "k--", lw=1)
        ax.set(
            xlim=(0, upper),
            ylim=(0, upper),
            xlabel="OSM explicit height (m)",
            ylabel="Predicted height (m)",
            title=title,
        )
        ax.legend(fontsize=7)
    for offset, method, color in [(-0.18, "level", "#377eb8"), (0.18, "default", "#e68632")]:
        values = [r["height_metrics"][method]["mae_m"] for r in results]
        axes[1, 0].bar(
            pos + offset,
            [np.nan if v is None else v for v in values],
            width=0.36,
            label=method,
            color=color,
        )
    axes[1, 0].set(
        xticks=pos, xticklabels=names, ylabel="MAE (m)", title="Error against OSM reference labels"
    )
    axes[1, 0].legend()
    bottom = np.zeros(len(results))
    plot_methods = list(HEIGHT_METHODS) + sorted(
        {m for r in results for m in r["method_counts"]} - set(HEIGHT_METHODS)
    )
    # Draw default last so it always forms the top of each stacked bar.
    plot_methods = [method for method in plot_methods if method != "default"] + ["default"]
    colors = {
        osm.OSM_EXPLICIT_HEIGHT_METHOD: "#4daf4a",
        "level": "#377eb8",
        "default": "#e68632",
        "External": "#984ea3",
    }
    for method in plot_methods:
        color = colors.get(method, "#888888")
        vals = np.array(
            [
                100 * r["method_counts"].get(method, 0) / r["buildings"] if r["buildings"] else 0
                for r in results
            ]
        )
        axes[1, 1].bar(pos, vals, bottom=bottom, label=method, color=color)
        bottom += vals
    axes[1, 1].set(
        xticks=pos, xticklabels=names, ylabel="Building features (%)", title="Height provenance"
    )
    axes[1, 1].legend()
    for ax in axes[1]:
        ax.tick_params(axis="x", rotation=30)
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"height_validation.{ext}", dpi=220)
    plt.close(fig)
    print("Outputs:", args.output)


if __name__ == "__main__":
    main()
