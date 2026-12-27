"""Supplement default/level OSM heights from the BD TOPO batiment layer.

Uses the same footprint matching rules as the Japan and San Francisco scripts.
Only height and method change in the reference JSON; method is External.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from uav_city_data.paths import RAW, INTERIM
import sqlite3

import numpy as np
from pyproj import Transformer
from shapely import force_2d, from_wkb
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


def decode_geometry(blob):
    """Decode standard GeoPackage binary header followed by WKB."""
    if blob[:2] != b"GP":
        raise ValueError("Not a GeoPackage geometry")
    envelope = (blob[3] >> 1) & 7
    sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    if envelope not in sizes:
        raise ValueError(f"Unsupported GeoPackage envelope: {envelope}")
    return force_2d(from_wkb(blob[8 + sizes[envelope] :]))


def read_sources(path, meta):
    bounds = meta["bounds_wgs84"]
    origin = meta["origin_wgs84"]
    region = box(bounds["minlon"], bounds["minlat"], bounds["maxlon"], bounds["maxlat"])
    cos_lat = math.cos(math.radians(origin["lat"]))
    stats = Counter()
    sources = []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        row = connection.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name='batiment'"
        ).fetchone()
        if row is None:
            raise ValueError("GeoPackage has no batiment layer")
        if row[0] != 2154:
            raise ValueError(f"Expected Lambert-93 EPSG:2154; found {row[0]}")
        to_source = Transformer.from_crs(4326, 2154, always_xy=True)
        to_wgs84 = Transformer.from_crs(2154, 4326, always_xy=True)
        min_x, min_y, max_x, max_y = to_source.transform_bounds(
            bounds["minlon"], bounds["minlat"], bounds["maxlon"], bounds["maxlat"]
        )

        def project(x, y, z=None):
            lon, lat = to_wgs84.transform(x, y)
            return (
                RADIUS * np.radians(np.asarray(lon) - origin["lon"]) * cos_lat,
                RADIUS * np.radians(np.asarray(lat) - origin["lat"]),
            )

        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT b.fid, b.cleabs, b.geometrie, b.hauteur, b.nature, b.usage_1,
                   b.methode_d_acquisition_altimetrique, b.precision_altimetrique,
                   b.etat_de_l_objet
            FROM batiment b JOIN rtree_batiment_geometrie r ON b.fid=r.id
            WHERE r.minx<=? AND r.maxx>=? AND r.miny<=? AND r.maxy>=?
            ORDER BY b.fid
        """,
            (max_x, min_x, max_y, min_y),
        )
        for row in rows:
            stats["bbox_candidates"] += 1
            height = row["hauteur"]
            if height is None or not math.isfinite(height) or height <= 0:
                stats["invalid_height"] += 1
                continue
            geometry = polygonal(decode_geometry(row["geometrie"]))
            if geometry.is_empty or geometry.area <= 0:
                stats["invalid_geometry"] += 1
                continue
            wgs84 = transform(to_wgs84.transform, geometry)
            if not wgs84.intersects(region):
                stats["outside_bounds"] += 1
                continue
            if not row["cleabs"]:
                raise ValueError(f"Missing BD TOPO building ID for fid={row['fid']}")
            sources.append(
                {
                    "source_id": row["cleabs"],
                    "fid": row["fid"],
                    "height": float(height),
                    "geometry": polygonal(transform(project, geometry)),
                    "nature": row["nature"],
                    "usage_1": row["usage_1"],
                    "altitude_acquisition_method": row["methode_d_acquisition_altimetrique"],
                    "altitude_precision": row["precision_altimetrique"],
                    "object_state": row["etat_de_l_objet"],
                }
            )
    if len({s["source_id"] for s in sources}) != len(sources):
        raise ValueError("Duplicate BD TOPO building IDs")
    stats["source_buildings_in_bounds"] = len(sources)
    return sources, dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=INTERIM / "Paris/Paris.json")
    parser.add_argument(
        "--gpkg",
        type=Path,
        help="BD TOPO GeoPackage; otherwise find the only .gpkg under data/raw/building_heights/paris.",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpkg is None:
        files = sorted((RAW / "building_heights/paris").rglob("*.gpkg"))
        if len(files) != 1:
            parser.error(
                "Specify --gpkg: expected exactly one .gpkg under data/raw/building_heights/paris"
            )
        args.gpkg = files[0]
    canonical, args.report, default = report_paths(args.map, args.report, "bdtopo", args.dry_run)
    original = args.map.read_bytes()
    data = json.loads(original)
    before = method_counts(data["building_features"])
    sources, _ = read_sources(args.gpkg, data["map_meta"])
    if not sources:
        raise ValueError("No valid BD TOPO buildings intersect the map bounds")
    updates, rejected = supplement(data, sources)
    finish(
        args,
        original,
        data,
        args.gpkg,
        database_crs([("EPSG:2154", ["easting", "northing"])]),
        before,
        updates,
        rejected,
        load_report(canonical) or load_report(default),
        args.map.with_name(args.map.stem + "_before_bdtopo_heights.json"),
    )


if __name__ == "__main__":
    main()
