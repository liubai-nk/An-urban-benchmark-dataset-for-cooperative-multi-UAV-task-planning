"""Rebuild the four height supplements and the eight footprint examples in Fig. 2."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from shapely import Polygon, STRtree
from shapely.affinity import translate

from uav_city_data.preprocessing.supplement_heights_common import polygonal, supplement
from uav_city_data.preprocessing.supplement_shenzhen_heights import MATCH_TRANSLATIONS
from uav_city_data.validation.dataset import add_dataset_argument
from uav_city_data.visualization.plot_height_footprint_matches import read_external

# The two illustrated OSM features in each row, in panel order (b, c).
EXAMPLES = {
    "Paris": ("BR5677699_0", "B54970516"),
    "Japan": ("B136995283", "B138567268"),
    "Shenzhen": ("B351751629", "B945000358"),
    "San_Francisco": ("B262235104", "B260967546"),
}


def best_overlap(feature, sources, tree, shifts):
    """Recover the best outline, including the candidate rejected in panel c."""
    p = polygonal(Polygon(feature["polygon"], feature.get("holes", [])))
    candidates = []
    for dx, dy in shifts:
        query = translate(p, -dx, -dy)
        for i in tree.query(query, predicate="intersects"):
            q = sources[i]["geometry"]
            area = query.intersection(q).area
            if area:
                candidates.append(
                    (area / (p.area + q.area - area), area / p.area, i, -math.hypot(dx, dy), dx, dy)
                )
    iou, cov, i, _, dx, dy = max(candidates, key=lambda item: item[:4])
    source = sources[i]
    return dict(
        source_id=source["source_id"],
        iou=iou,
        cov=cov,
        dx=dx,
        dy=dy,
        osm_wkt=p.wkt,
        external_aligned_wkt=translate(source["geometry"], dx, dy).wkt,
    )


def check(area, label, path):
    data = json.loads(
        (area / "data/processed" / label / f"{label}_reference_map.json").read_bytes()
    )
    report = json.loads((area / "validation/height_supplement/report.json").read_bytes())
    expected = {r["id"]: r for r in report["updates"]}
    buildings = {b["id"]: b for b in data["building_features"]}
    for key, row in expected.items():
        buildings[key].update(method=row["old_method"], height=row["old_height"])
    report["external_database"] = str(path.resolve())
    sources = [
        s
        for s in read_external(label, area, data["map_meta"], report)
        if math.isfinite(s["height"]) and s["height"] > 0
    ]
    shifts = MATCH_TRANSLATIONS if label == "Shenzhen" else None
    updates, rejected = supplement(data, sources, shifts)
    if {r["id"] for r in updates} != expected.keys():
        raise ValueError(f"Check the source edition for {label}. The accepted matches differ.")
    for row in updates:
        ref = expected[row["id"]]
        np.testing.assert_equal(str(row["source_id"]), str(ref["source_id"]))
        for field in ("iou", "osm_coverage", "height", "match_translation_m"):
            if field in ref:
                np.testing.assert_allclose(row[field], ref[field], atol=1e-8)
    print(label, len(updates), "accepted matches", flush=True)
    tree = STRtree([s["geometry"] for s in sources])
    for panel, key in zip("bc", EXAMPLES[label]):
        feature = buildings[key]
        overlap = best_overlap(feature, sources, tree, shifts or [(0, 0)])
        if panel == "b":
            ref = expected[key]
            np.testing.assert_allclose(
                [overlap["iou"], overlap["cov"]], [ref["iou"], ref["osm_coverage"]]
            )
            old = ref["old_height"]
        else:
            ref = next(r for r in rejected if r["id"] == key)
            np.testing.assert_allclose(overlap["iou"], ref["best_iou"])
            old = feature["height"]
        yield dict(
            city=label,
            panel=panel,
            id=key,
            old_height=old,
            height=feature["height"],
            accepted=key in expected,
            **overlap,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_argument(parser)
    parser.add_argument("--paris", type=Path, help="BD TOPO GeoPackage")
    parser.add_argument("--japan", type=Path, help="PLATEAU building GML folder")
    parser.add_argument("--shenzhen", type=Path, help="CMAB shapefile folder")
    parser.add_argument("--san-francisco", type=Path, help="Building Footprints CSV")
    parser.add_argument("--out", type=Path, default=Path("output/analysis"))
    args = parser.parse_args()
    index = args.dataset / "study_areas.csv"
    if not index.is_file():
        parser.error(f"Missing {index}. Pass the directory containing study_areas.csv.")
    with index.open(encoding="utf-8-sig") as f:
        areas = {r["label"]: args.dataset / r["study_area_folder"] for r in csv.DictReader(f)}
    results = []
    for label in EXAMPLES:
        path = getattr(args, label.lower())
        if path:
            results.extend(check(areas[label], label, path))
    if not results:
        parser.error("Supply at least one external height source.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "figure2.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
