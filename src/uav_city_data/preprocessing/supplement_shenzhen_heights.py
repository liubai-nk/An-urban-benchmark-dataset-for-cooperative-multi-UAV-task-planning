"""Supplement Shenzhen default/level heights from building Shapefiles.

Compare original footprints and eight directions at distances 1, 2, 3, 4 m.
Use the best position per source building, then apply the shared match rules.
Only default/level heights change; map footprints stay unchanged.
Run --self-test for the embedded regression tests (temporary data only).
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from uav_city_data.paths import RAW, INTERIM

import numpy as np
import pyogrio
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform

from uav_city_data.preprocessing.supplement_heights_common import (
    polygonal,
    RADIUS,
    POLICY,
    supplement,
    report_paths,
    load_report,
    database_crs,
    finish,
    method_counts,
)


MAX_TRANSLATION_M = 4
MATCH_TRANSLATIONS = ((0.0, 0.0),) + tuple(
    (distance * x / math.hypot(x, y), distance * y / math.hypot(x, y))
    for distance in range(1, MAX_TRANSLATION_M + 1)
    for x, y in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
)
SHENZHEN_POLICY = (
    POLICY + "; per-source best of original and 8 directions at distances 1,2,3,4 m"
    "; diagonal dx=dy=distance/sqrt(2) with direction signs"
    "; ambiguity compares distinct source buildings after position optimization"
    "; score ties prefer smaller translation; map geometry unchanged"
)


def read_sources(directory, meta, *, search_radius_m=0):
    bounds = dict(meta["bounds_wgs84"])
    origin = meta["origin_wgs84"]
    cos_lat = math.cos(math.radians(origin["lat"]))
    if not math.isfinite(search_radius_m) or search_radius_m < 0:
        raise ValueError("Search radius must be finite and nonnegative")
    # Include sources outside the AOI that can move into it during matching.
    for key in ("minlon", "maxlon"):
        bounds[key] += (-1 if key == "minlon" else 1) * math.degrees(
            search_radius_m / (RADIUS * cos_lat)
        )
    for key in ("minlat", "maxlat"):
        bounds[key] += (-1 if key == "minlat" else 1) * math.degrees(search_radius_m / RADIUS)
    region = box(bounds["minlon"], bounds["minlat"], bounds["maxlon"], bounds["maxlat"])
    sources, selected = [], []
    stats = Counter()
    for path in sorted(directory.glob("*.shp")):
        stats["shapefiles_scanned"] += 1
        info = pyogrio.read_info(path)
        if not info["crs"]:
            raise ValueError(f"Missing CRS: {path}")
        to_source = Transformer.from_crs(4326, info["crs"], always_xy=True)
        to_wgs84 = Transformer.from_crs(info["crs"], 4326, always_xy=True)
        x0, y0, x1, y1 = to_source.transform_bounds(
            bounds["minlon"], bounds["minlat"], bounds["maxlon"], bounds["maxlat"]
        )
        a, b, c, d = info["total_bounds"]
        if a > x1 or c < x0 or b > y1 or d < y0:
            continue
        selected.append(path.name)
        height_field = "Height" if "Height" in info["fields"] else "height"
        if height_field not in info["fields"]:
            raise ValueError(f"Missing height field: {path}")
        columns = [height_field] + (["merged_id"] if "merged_id" in info["fields"] else [])
        frame = pyogrio.read_dataframe(
            path, bbox=(x0, y0, x1, y1), columns=columns, fid_as_index=True
        )

        def project(x, y, z=None):
            lon, lat = to_wgs84.transform(x, y)
            return (
                RADIUS * np.radians(np.asarray(lon) - origin["lon"]) * cos_lat,
                RADIUS * np.radians(np.asarray(lat) - origin["lat"]),
            )

        for fid, row in frame.iterrows():
            stats["bbox_candidates"] += 1
            height = float(row[height_field])
            if not math.isfinite(height) or height <= 0:
                stats["invalid_height"] += 1
                continue
            if row.geometry is None or row.geometry.is_empty:
                stats["invalid_geometry"] += 1
                continue
            geometry = polygonal(row.geometry)
            if geometry.is_empty or geometry.area <= 0:
                stats["invalid_geometry"] += 1
                continue
            if not transform(to_wgs84.transform, geometry).intersects(region):
                stats["outside_bounds"] += 1
                continue
            sources.append(
                {
                    "source_id": f"{path.name}:{int(fid)}",
                    "file": path.name,
                    "fid": int(fid),
                    "height": height,
                    "geometry": polygonal(transform(project, geometry)),
                    "source_crs": info["crs"],
                }
            )
            if "merged_id" in columns:
                sources[-1]["merged_id"] = int(row["merged_id"])
    stats["source_buildings_in_bounds"] = len(sources)
    return sources, dict(stats, selected_files=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=INTERIM / "Shenzhen/Shenzhen.json")
    parser.add_argument("--shapefiles", type=Path, default=RAW / "building_heights/shenzhen")
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run embedded regression tests and exit without changing city data",
    )
    parser.add_argument(
        "--baseline-map", type=Path, help="Reapply this source from a preserved pre-supplement map"
    )
    parser.add_argument(
        "--backup", type=Path, help="Backup path for the current map before replacement"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(0 if run_self_tests() else 1)
    canonical, args.report, default = report_paths(args.map, args.report, "shenzhen", args.dry_run)
    original = args.map.read_bytes()
    data = json.loads(args.baseline_map.read_bytes() if args.baseline_map else original)
    before = method_counts(json.loads(original)["building_features"])
    existing = load_report(canonical) or load_report(default)
    sources, _ = read_sources(args.shapefiles, data["map_meta"], search_radius_m=MAX_TRANSLATION_M)
    if not sources:
        raise ValueError("No valid Shenzhen buildings intersect the map bounds")
    updates, rejected = supplement(data, sources, translations=MATCH_TRANSLATIONS)
    source_label = "guangdong" if args.shapefiles.name.startswith("Guangdong_") else "shenzhen"
    finish(
        args,
        original,
        data,
        args.shapefiles,
        database_crs([(s["source_crs"], ["x", "y"]) for s in sources]),
        before,
        updates,
        rejected,
        existing if not args.baseline_map else {},
        args.backup or args.map.with_name(args.map.stem + f"_before_{source_label}_heights.json"),
        known_reports=(default,),
        policy=SHENZHEN_POLICY,
    )


def run_self_tests():
    """Exercise matching, source loading and report writes using temporary data."""
    import contextlib
    import copy
    import io
    import sys
    import tempfile
    import unittest
    from unittest.mock import patch

    import geopandas as gpd
    from shapely.affinity import translate
    from uav_city_data.preprocessing.supplement_heights_common import normalize_update

    shenzhen = sys.modules[__name__]

    def building(fid="osm-1", polygon=None, method="default", **extra):
        geometry = polygon if polygon is not None else box(0, 0, 2, 2)
        return dict(
            id=fid,
            polygon=list(geometry.exterior.coords),
            holes=[],
            height=18,
            min_height=0,
            method=method,
            **extra,
        )

    def source(geometry=None, sid="source-1", height=30):
        return dict(
            source_id=sid,
            geometry=geometry if geometry is not None else box(0, 0, 2, 2),
            height=height,
            file="tile.shp",
            source_crs="EPSG:4326",
        )

    def match(features, sources):
        data = {"building_features": features}
        updates, rejected = supplement(data, sources, translations=shenzhen.MATCH_TRANSLATIONS)
        return data, updates, rejected

    class TranslationTests(unittest.TestCase):
        def test_all_33_positions_and_actual_distances(self):
            offsets = shenzhen.MATCH_TRANSLATIONS
            self.assertEqual(len(set(offsets)), 33)
            self.assertEqual(offsets[0], (0.0, 0.0))
            for dx, dy in offsets:
                with self.subTest(dx=dx, dy=dy):
                    self.assertAlmostEqual(math.hypot(dx, dy), round(math.hypot(dx, dy)))
                    geometry = translate(box(0, 0, 2, 2), xoff=-dx, yoff=-dy)
                    _, updates, rejected = match([building()], [source(geometry)])
                    self.assertFalse(rejected)
                    self.assertAlmostEqual(updates[0]["iou"], 1.0)
                    self.assertAlmostEqual(updates[0]["match_translation_m"][0], dx)
                    self.assertAlmostEqual(updates[0]["match_translation_m"][1], dy)

        def test_shift_beats_an_already_acceptable_original_position(self):
            geometry = translate(box(0, 0, 10, 10), xoff=1)
            feature = building(polygon=box(0, 0, 10, 10))
            original, _ = supplement(
                {"building_features": [copy.deepcopy(feature)]}, [source(geometry)]
            )
            self.assertGreaterEqual(original[0]["iou"], 0.5)
            _, updates, rejected = match([feature], [source(geometry)])
            self.assertFalse(rejected)
            self.assertEqual(updates[0]["match_translation_m"], [-1.0, 0.0])
            self.assertAlmostEqual(updates[0]["iou"], 1.0)

        def test_same_source_positions_do_not_create_ambiguity(self):
            _, updates, rejected = match(
                [building(polygon=box(0, 0, 10, 10))], [source(box(0, 0, 10, 10))]
            )
            self.assertFalse(rejected)
            self.assertEqual(updates[0]["match_translation_m"], [0.0, 0.0])

        def test_distinct_sources_remain_ambiguous(self):
            _, updates, rejected = match([building()], [source(), source(sid="source-2")])
            self.assertFalse(updates)
            self.assertEqual(rejected[0]["reason"], "ambiguous_match")

        def test_per_building_corrections_leave_map_geometry_unchanged(self):
            first, second = building(), building("osm-2", box(20, 0, 22, 2), method="level")
            original = copy.deepcopy([first, second])
            sources = [
                source(box(3, 0, 5, 2)),
                source(box(20, -2, 22, 0), sid="source-2", height=40),
            ]
            data, updates, rejected = match([first, second], sources)
            self.assertFalse(rejected)
            self.assertEqual([u["match_translation_m"] for u in updates], [[-3.0, 0.0], [0.0, 2.0]])
            for before, after in zip(original, data["building_features"]):
                self.assertEqual(
                    {k: v for k, v in before.items() if k not in ("height", "method")},
                    {k: v for k, v in after.items() if k not in ("height", "method")},
                )
            self.assertEqual(sources[0]["geometry"].bounds, (3.0, 0.0, 5.0, 2.0))

        def test_range_eligibility_and_vertical_limits(self):
            _, updates, rejected = match([building()], [source(box(7, 0, 9, 2))])
            self.assertFalse(updates)
            self.assertEqual(rejected[0]["reason"], "insufficient_overlap")
            for feature in [
                building(method="External"),
                building(method="osm explicit height"),
                building(building_type="water"),
            ]:
                before = copy.deepcopy(feature)
                _, updates, rejected = match([feature], [source()])
                self.assertEqual(feature, before)
                self.assertFalse(updates or rejected)
            feature = building()
            feature["min_height"] = 30
            _, updates, rejected = match([feature], [source()])
            self.assertFalse(updates)
            self.assertEqual(rejected[0]["reason"], "invalid_vertical_range")

        def test_shared_default_keeps_unshifted_behavior(self):
            data = {"building_features": [building()]}
            updates, rejected = supplement(data, [source(box(3, 0, 5, 2))])
            self.assertFalse(updates)
            self.assertEqual(rejected[0]["reason"], "insufficient_overlap")
            updates, _ = supplement(data, [source()])
            self.assertNotIn("match_translation_m", updates[0])

        def test_boundary_sources_are_loaded_for_translation(self):
            # A source entirely west of the map enters it after a 3 m east shift.
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                degrees_per_m = math.degrees(1 / RADIUS)
                geometry = box(-3 * degrees_per_m, degrees_per_m, -degrees_per_m, 3 * degrees_per_m)
                pyogrio.write_dataframe(
                    gpd.GeoDataFrame({"Height": [30]}, geometry=[geometry], crs="EPSG:4326"),
                    root / "tile.shp",
                )
                meta = {
                    "origin_wgs84": {"lon": 0, "lat": 0},
                    "bounds_wgs84": {
                        "minlon": 0,
                        "minlat": 0,
                        "maxlon": 10 * degrees_per_m,
                        "maxlat": 10 * degrees_per_m,
                    },
                }
                unexpanded, _ = shenzhen.read_sources(root, meta)
                expanded, _ = shenzhen.read_sources(root, meta, search_radius_m=4)
                self.assertFalse(unexpanded)
                self.assertEqual(len(expanded), 1)
                _, updates, rejected = match([building(polygon=box(0, 1, 2, 3))], expanded)
                self.assertFalse(rejected)
                self.assertAlmostEqual(updates[0]["iou"], 1.0)

        def test_report_round_trip_ignores_old_global_alignment(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                target, database = root / "Demo_reference_map.json", root / "external"
                data = {
                    "map_meta": {"origin_wgs84": {"lon": 0, "lat": 0}},
                    "building_features": [building()],
                }
                original = json.dumps(data).encode()
                target.write_bytes(original)
                report_path = root / "Demo_shenzhen_height_report.json"
                report_path.write_text(
                    json.dumps(
                        {
                            "external_database": str(database),
                            "updates": [],
                            "external_database_crs": {
                                "alignment": {
                                    "source_directory": str(database),
                                    "local_translation_m": [100, 100],
                                }
                            },
                        }
                    )
                )

                def run(dry_run=False):
                    arguments = ["script", "--map", str(target), "--shapefiles", str(database)]
                    if dry_run:
                        arguments.append("--dry-run")
                    with (
                        patch.object(
                            shenzhen, "read_sources", return_value=([source(box(3, 0, 5, 2))], {})
                        ) as reader,
                        patch("sys.argv", arguments),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        shenzhen.main()
                    self.assertEqual(len(reader.call_args.args), 2)
                    self.assertEqual(reader.call_args.kwargs["search_radius_m"], 4)

                run(True)
                self.assertEqual(target.read_bytes(), original)
                dry = json.loads((root / "Demo_shenzhen_height_report_dry_run.json").read_text())
                self.assertEqual(dry["updates"][0]["match_translation_m"], [-3.0, 0.0])
                run()
                applied = json.loads(report_path.read_text())
                self.assertIn("8 directions", applied["policy"])
                self.assertEqual(applied["new_update_count"], 1)
                self.assertEqual(Path(applied["backup"]).read_bytes(), original)
                self.assertEqual(normalize_update(applied["updates"][0]), applied["updates"][0])
                self.assertNotIn("alignment", applied["external_database_crs"])
                # Even an already supplemented input must ignore legacy calibration.
                legacy = copy.deepcopy(applied)
                legacy["external_database_crs"]["alignment"] = {
                    "source_directory": str(database),
                    "local_translation_m": [100, 100],
                }
                report_path.write_text(json.dumps(legacy))
                run()
                repeated = json.loads(report_path.read_text())
                self.assertNotIn("alignment", repeated["external_database_crs"])
                self.assertEqual(repeated["new_update_count"], 0)
                self.assertEqual(repeated["updates"], applied["updates"])

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TranslationTests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    main()
