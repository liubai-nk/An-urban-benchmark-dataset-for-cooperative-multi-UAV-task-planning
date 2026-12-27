"""Shared footprint matching and report contract for external building heights."""

import json
import math
from collections import Counter

from pyproj import CRS
from shapely import make_valid
from shapely.geometry import Polygon
from shapely.affinity import translate
from shapely.ops import unary_union
from shapely.strtree import STRtree

RADIUS = 6_378_137.0
POLICY = (
    "Only default/level; exclude water; finite height > 0 m; "
    "IoU >= 0.5; OSM coverage >= 0.7; "
    "reject second IoU >= best IoU * 0.8; height > min_height; method=External"
)
UPDATE_FIELDS = (
    "id",
    "old_method",
    "old_height",
    "height",
    "source_id",
    "source_file",
    "iou",
    "osm_coverage",
)


def method_counts(features):
    """Label water explicitly in report statistics, preserving building methods."""
    return Counter(
        (
            "water"
            if feature.get("building_type") == "water" or feature.get("feature_type") == "water"
            else feature.get("method")
        )
        for feature in features
    )


def polygonal(geometry):
    geometry = make_valid(geometry)
    if geometry.geom_type in {"Polygon", "MultiPolygon"}:
        return geometry
    return unary_union(
        [
            part
            for part in getattr(geometry, "geoms", [])
            if part.geom_type in {"Polygon", "MultiPolygon"}
        ]
    )


def supplement(data, sources, translations=None):
    """Optionally optimize a source's position before comparing distinct sources.

    Translations move external footprints, never the map footprints. Querying
    inversely shifted map footprints gives the same overlap without duplicating
    every external building 33 times in memory.
    """
    search_translations = tuple(translations) if translations is not None else ((0.0, 0.0),)
    sources = [s for s in sources if math.isfinite(s["height"]) and s["height"] > 0]
    tree = STRtree([source["geometry"] for source in sources])
    updates, rejected = [], []
    for feature in data["building_features"]:
        if (
            feature.get("method") not in {"default", "level"}
            or feature.get("feature_type") == "water"
            or feature.get("building_type") == "water"
        ):
            continue
        footprint = polygonal(Polygon(feature["polygon"], feature.get("holes", [])))
        if footprint.is_empty or footprint.area <= 0:
            rejected.append({"id": feature["id"], "reason": "invalid_footprint"})
            continue
        best_by_source = {}
        for dx, dy in search_translations:
            query = translate(footprint, xoff=-dx, yoff=-dy) if dx or dy else footprint
            for index in tree.query(query, predicate="intersects"):
                index = int(index)
                source = sources[index]
                overlap = query.intersection(source["geometry"]).area
                if overlap <= 0:
                    continue
                iou = overlap / (footprint.area + source["geometry"].area - overlap)
                coverage = overlap / footprint.area
                candidate = (iou, coverage, index, dx, dy)
                previous = best_by_source.get(index)
                # Exact score ties prefer the smallest correction, then the
                # first listed direction. Each real source competes only once.
                score = (iou, coverage, -math.hypot(dx, dy))
                if previous is None or score > (
                    previous[0],
                    previous[1],
                    -math.hypot(*previous[3:]),
                ):
                    best_by_source[index] = candidate
        candidates = sorted(best_by_source.values(), key=lambda c: c[:3], reverse=True)
        if not candidates or candidates[0][0] < 0.5 or candidates[0][1] < 0.7:
            rejected.append(
                {
                    "id": feature["id"],
                    "reason": "insufficient_overlap",
                    "best_iou": candidates[0][0] if candidates else 0,
                }
            )
            continue
        iou, coverage, index, dx, dy = candidates[0]
        if len(candidates) > 1 and candidates[1][0] >= iou * 0.8:
            rejected.append({"id": feature["id"], "reason": "ambiguous_match"})
            continue
        source = sources[index]
        if source["height"] <= feature.get("min_height", 0):
            rejected.append({"id": feature["id"], "reason": "invalid_vertical_range"})
            continue
        updates.append(
            {
                "id": feature["id"],
                "old_method": feature["method"],
                "old_height": feature["height"],
                "height": source["height"],
                "source_id": source["source_id"],
                "source_file": source.get("file"),
                "iou": iou,
                "osm_coverage": coverage,
            }
        )
        if translations is not None:
            updates[-1]["match_translation_m"] = [dx, dy]
            updates[-1]["match_translation_distance_m"] = math.hypot(dx, dy)
        feature["height"] = source["height"]
        feature["method"] = "External"
    return updates, rejected


def report_paths(map_path, requested, label, dry_run):
    name = map_path.stem.removesuffix("_reference_map") + f"_{label}_height_report.json"
    default = map_path.with_name(name)
    canonical = requested or default
    # Explicit --report also denotes the formal report path; dry runs stay separate.
    if canonical.stem.endswith("_dry_run"):
        if not dry_run:
            raise ValueError("Formal report must not use a _dry_run filename")
        canonical = canonical.with_name(canonical.stem.removesuffix("_dry_run") + ".json")
    if canonical.resolve() == map_path.resolve():
        raise ValueError("Report path must differ from map path")
    output = canonical.with_name(canonical.stem + "_dry_run.json") if dry_run else canonical
    if output.resolve() == map_path.resolve():
        raise ValueError("Report path must differ from map path")
    return canonical, output, default


def load_report(path):
    if path.stem.endswith("_dry_run") or not path.is_file():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    return {} if report.get("dry_run") else report


def database_crs(systems, alignment=None):
    """systems contains (CRS, on-disk axis order) pairs, including custom WKT CRS."""
    coordinates = []
    seen = set()
    for identifier, axes in systems:
        key = (identifier, tuple(axes))
        if key in seen:
            continue
        seen.add(key)
        crs = CRS.from_user_input(identifier)
        item = {
            "crs": crs.to_string(),
            "axis_order": list(axes),
            "axis_units": [axis.unit_name for axis in crs.axis_info],
        }
        if item not in coordinates:
            coordinates.append(item)
    result = {"coordinate_systems": sorted(coordinates, key=lambda item: item["crs"])}
    if alignment:
        result["alignment"] = alignment
    return result


def normalize_update(update):
    result = {key: update.get(key) for key in UPDATE_FIELDS}
    result["source_file"] = update.get("source_file", update.get("file"))
    result["old_method"] = update.get("old_method", "default")
    for key in ("match_translation_m", "match_translation_distance_m"):
        if key in update:
            result[key] = update[key]
    return result


def finish(
    args,
    original,
    data,
    external_database,
    external_crs,
    before,
    updates,
    rejected,
    previous,
    backup_path,
    known_reports=(),
    policy=POLICY,
):
    """Write the same minimal report, with cumulative records owned by this source."""
    original_data = json.loads(original)
    # Only accept provenance already present in the actual input map.
    input_features = {f["id"]: f for f in original_data["building_features"]}
    prior = {}
    for update in previous.get("updates", []):
        feature = input_features.get(update["id"])
        if (
            feature
            and feature.get("method") in {"External", "CityGML", "SF_CSV"}
            and feature["height"] == update["height"]
        ):
            prior[update["id"]] = normalize_update(update)
    prior.update({u["id"]: normalize_update(u) for u in updates})
    external_ids = {f["id"] for f in data["building_features"] if f.get("method") == "External"}
    known_ids = set(prior)
    for path in known_reports:
        known_ids.update(
            u["id"]
            for u in load_report(path).get("updates", [])
            if u["id"] in input_features
            and input_features[u["id"]].get("method") == "External"
            and input_features[u["id"]]["height"] == u["height"]
        )
    if external_ids - known_ids:
        raise ValueError("Existing External features lack supplement-report provenance")
    cumulative = [u for fid, u in prior.items() if fid in external_ids]
    origin = data["map_meta"]["origin_wgs84"]
    report = {
        "map": str(args.map),
        "external_database": str(external_database),
        "map_crs": {
            "crs": "local_equirectangular",
            "base_crs": "EPSG:4326",
            "axis_order": ["x_east", "y_north"],
            "axis_units": ["metre", "metre"],
            "origin_wgs84": origin,
            "earth_radius_m": RADIUS,
            "projection": "x=R*radians(lon-lon0)*cos(radians(lat0)); y=R*radians(lat-lat0)",
        },
        "external_database_crs": external_crs,
        "policy": policy,
        "methods_before": dict(before),
        "methods_after": dict(method_counts(data["building_features"])),
        "new_update_count": len(updates),
        "updated_count": len(cumulative),
        "updates": cumulative,
        "rejected": rejected,
        "backup": previous.get("backup") if not args.dry_run else None,
    }
    if not args.dry_run and data != original_data:
        if backup_path.resolve() in {args.map.resolve(), args.report.resolve()}:
            raise ValueError("Backup path must differ from map and report paths")
        serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        with backup_path.open("xb") as handle:
            handle.write(original)
        report["backup"] = str(backup_path)
        temporary = args.map.with_suffix(".json.tmp")
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(args.map)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary = {
        k: report[k]
        for k in ("methods_before", "methods_after", "new_update_count", "updated_count", "backup")
    }
    print(
        json.dumps(
            dict(dry_run=args.dry_run, report=str(args.report), **summary),
            ensure_ascii=False,
            indent=2,
        )
    )
    return report
