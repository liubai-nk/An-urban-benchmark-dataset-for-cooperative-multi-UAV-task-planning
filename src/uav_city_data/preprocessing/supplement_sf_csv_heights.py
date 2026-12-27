"""Supplement default/level building heights from SanFrancisco.csv footprints.

Uses the IoU, coverage, ambiguity and vertical-range rules of
supplement_citygml_heights.py. Height source: hgt_median_m (metres).
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from uav_city_data.paths import RAW, INTERIM

import numpy as np
from shapely import from_wkt
from shapely.geometry import box
from shapely.ops import transform

from uav_city_data.preprocessing.supplement_heights_common import (
    polygonal,
    RADIUS,
    supplement,
    report_paths,
    load_report,
    database_crs,
    finish,
    method_counts,
)


def read_sources(path, meta):
    bounds = meta["bounds_wgs84"]
    region = box(bounds["minlon"], bounds["minlat"], bounds["maxlon"], bounds["maxlat"])
    origin = meta["origin_wgs84"]
    cos_lat = math.cos(math.radians(origin["lat"]))

    def project(lon, lat, z=None):
        return (
            RADIUS * np.radians(np.asarray(lon) - origin["lon"]) * cos_lat,
            RADIUS * np.radians(np.asarray(lat) - origin["lat"]),
        )

    sources, stats = [], Counter()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"sf16_bldgid", "shape", "hgt_median_m"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(
                f"CSV is missing required columns: {sorted(required - set(reader.fieldnames or []))}"
            )
        for line, row in enumerate(reader, 2):
            stats["rows_scanned"] += 1
            try:
                height = float(row["hgt_median_m"])
            except (ValueError, TypeError):
                stats["invalid_height_rows"] += 1
                continue
            if not math.isfinite(height) or height <= 0:
                stats["invalid_height_rows"] += 1
                continue
            if not row["shape"].strip():
                stats["missing_geometry_rows"] += 1
                continue
            geometry = polygonal(from_wkt(row["shape"]))
            if geometry.is_empty or geometry.area <= 0:
                stats["invalid_geometry_rows"] += 1
                continue
            if not geometry.intersects(region):
                stats["outside_bounds_rows"] += 1
                continue
            if not row["sf16_bldgid"].strip():
                raise ValueError(f"Missing source building ID at CSV line {line}")
            sources.append(
                {
                    "geometry": polygonal(transform(project, geometry)),
                    "height": height,
                    "source_id": row["sf16_bldgid"],
                    "globalid": row.get("globalid"),
                    "csv_line": line,
                    "data_as_of": row.get("data_as_of"),
                    "data_loaded_at": row.get("data_loaded_at"),
                }
            )
    stats["source_buildings_in_bounds"] = len(sources)
    duplicates = [
        key for key, count in Counter(s["source_id"] for s in sources).items() if count > 1
    ]
    if duplicates:
        raise ValueError(f"Duplicate source building IDs within map bounds: {duplicates[:10]}")
    return sources, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=INTERIM / "San_Francisco/San_Francisco.json")
    parser.add_argument(
        "--csv", type=Path, default=RAW / "building_heights/san_francisco/buildings.csv"
    )
    parser.add_argument("--report", type=Path, help="Report path; dry runs use a separate report.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    canonical, args.report, default = report_paths(args.map, args.report, "csv", args.dry_run)
    original = args.map.read_bytes()
    data = json.loads(original)
    before = method_counts(data["building_features"])
    sources, _ = read_sources(args.csv, data["map_meta"])
    if not sources:
        raise ValueError("No valid CSV buildings found in the map bounds")
    previous = load_report(canonical) or load_report(default)
    for feature in data["building_features"]:
        if feature.get("method") == "SF_CSV":
            feature["method"] = "External"
    updates, rejected = supplement(data, sources)
    finish(
        args,
        original,
        data,
        args.csv,
        database_crs([("EPSG:4326", ["longitude", "latitude"])]),
        before,
        updates,
        rejected,
        previous,
        args.map.with_name(args.map.stem + "_before_csv_heights.json"),
    )


if __name__ == "__main__":
    main()
