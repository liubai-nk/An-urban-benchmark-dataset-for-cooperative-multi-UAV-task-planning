#!/usr/bin/env python3
"""Report default-height proportions in buildings extracted from OSM XML.

Use the same extraction and height rules as convert_osm_city.py. Count building
features (including parts), exclude water, and do not apply CityGML supplements.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from uav_city_data.preprocessing.convert_osm_city import convert_osm, OSM_EXPLICIT_HEIGHT_METHOD


METHODS = (OSM_EXPLICIT_HEIGHT_METHOD, "level", "default")


def summarize(features: list[dict]) -> dict:
    buildings = [f for f in features if f.get("feature_type") != "water"]
    counts = Counter(f["method"] for f in buildings)
    total = len(buildings)
    return {
        "building_features": total,
        "building_parts": sum(bool(f.get("is_building_part")) for f in buildings),
        "method_counts": {method: counts[method] for method in METHODS},
        "method_percentages": {
            method: 100.0 * counts[method] / total if total else None for method in METHODS
        },
        "default_ratio": counts["default"] / total if total else None,
    }


def analyze_osm(path: Path, default_height: float = 18.0) -> dict:
    city = convert_osm(path, default_height=default_height, include_reference_roads=False)
    return {"osm_file": str(path), **summarize(city["building_features"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="OSM XML files or directories to search recursively."
    )
    parser.add_argument("--output", type=Path, help="Optional JSON statistics file.")
    parser.add_argument("--default-building-height", type=float, default=18.0)
    args = parser.parse_args()
    files = set()
    for path in args.inputs:
        if path.is_dir():
            files.update(p.resolve() for p in path.rglob("*.osm") if p.is_file())
        elif path.is_file():
            files.add(path.resolve())
        else:
            parser.error(f"Input does not exist: {path}")
    if not files:
        parser.error("No .osm files found")

    results = [analyze_osm(path, args.default_building_height) for path in sorted(files)]
    counts = {method: sum(r["method_counts"][method] for r in results) for method in METHODS}
    total = sum(r["building_features"] for r in results)
    combined = {
        "building_features": total,
        "building_parts": sum(r["building_parts"] for r in results),
        "method_counts": counts,
        "method_percentages": {
            method: 100.0 * count / total if total else None for method, count in counts.items()
        },
        "default_ratio": counts["default"] / total if total else None,
    }
    print(
        "OSM height sources: osm explicit height=OSM height tag; level=floor estimate; default=fallback height"
    )
    print(
        "Counted building features include parts, exclude water, and precede CityGML supplementation."
    )
    print(
        f"{'OSM file':<40} {'Buildings':>10} {OSM_EXPLICIT_HEIGHT_METHOD:>19} {'level':>8} {'default':>8} {'default %':>10}"
    )
    for result in results + [{"osm_file": "TOTAL", **combined}]:
        count = result["method_counts"]
        percentage = result["method_percentages"]["default"]
        label = f"{percentage:.2f}%" if percentage is not None else "N/A"
        print(
            f"{Path(result['osm_file']).name:<40} {result['building_features']:>10} "
            f"{count[OSM_EXPLICIT_HEIGHT_METHOD]:>19} {count['level']:>8} {count['default']:>8} {label:>10}"
        )
    if args.output:
        report = {
            "counting_unit": "converted_building_feature_including_parts",
            "height_rules": "convert_osm_city.py; no CityGML supplementation",
            "default_building_height_m": args.default_building_height,
            "files": results,
            "total": combined,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
