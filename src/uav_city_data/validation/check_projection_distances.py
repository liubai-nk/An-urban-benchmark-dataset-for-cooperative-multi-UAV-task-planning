"""Compare local corridor polyline lengths with WGS84 geodesic lengths.

Run from the repository root:
    PYTHONPATH=src python -m uav_city_data check-projection-distances

Requires pyproj (included in the project's geo extra). No raw OSM inputs,
network access, or stored road-length attributes are needed.
"""

import argparse
import json
import math
from pathlib import Path
import platform

import pyproj
from pyproj import Geod

from uav_city_data.paths import ROOT

# Same spherical radius as preprocessing/convert_osm_city.py.
RADIUS_M = 6_378_137.0
GEOD = Geod(ellps="WGS84")


def finite_number(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be finite")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def measure_segment(road, origin):
    """Recompute both lengths from every vertex; relative error uses geodesic L."""
    label = f"Corridor {road['id']}"
    lat0 = finite_number(origin["lat"], "Origin latitude")
    lon0 = finite_number(origin["lon"], "Origin longitude")
    if not -90 < lat0 < 90 or not -180 <= lon0 <= 180:
        raise ValueError("Origin must be valid nonpolar WGS84 coordinates")
    coordinates = road["geometry"]
    if len(coordinates) < 2:
        raise ValueError(f"{label} needs at least two vertices")
    points, longitudes, latitudes = [], [], []
    for vertex in coordinates:
        if len(vertex) != 2:
            raise ValueError(f"{label} requires 2D local metre coordinates")
        x, y = (finite_number(v, label) for v in vertex)
        lon = lon0 + math.degrees(x / (RADIUS_M * math.cos(math.radians(lat0))))
        lat = lat0 + math.degrees(y / RADIUS_M)
        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError(f"{label} inverse projection leaves WGS84 coordinate range")
        points.append((x, y))
        longitudes.append(lon)
        latitudes.append(lat)
    planar = math.fsum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
    geodesic = GEOD.line_length(longitudes, latitudes)
    if not math.isfinite(geodesic) or geodesic <= 0 or not math.isfinite(planar):
        raise ValueError(f"{label} must have finite positive length")
    difference = planar - geodesic
    return dict(
        corridor_id=road["id"],
        vertex_count=len(points),
        planar_length_m=planar,
        geodesic_length_m=geodesic,
        signed_length_difference_m=difference,
        absolute_length_difference_m=abs(difference),
        absolute_relative_length_difference_percent=100 * abs(difference) / geodesic,
    )


def summarize(segments):
    if not segments:
        raise ValueError("No corridor segments to measure")
    relative = max(segments, key=lambda r: r["absolute_relative_length_difference_percent"])
    absolute = max(segments, key=lambda r: r["absolute_length_difference_m"])
    planar = math.fsum(r["planar_length_m"] for r in segments)
    geodesic = math.fsum(r["geodesic_length_m"] for r in segments)
    return dict(
        segment_count=len(segments),
        max_absolute_relative_length_difference_percent=relative[
            "absolute_relative_length_difference_percent"
        ],
        max_absolute_segment_length_difference_m=absolute["absolute_length_difference_m"],
        max_relative_error_segment=relative,
        max_absolute_error_segment=absolute,
        total_planar_length_m=planar,
        total_geodesic_length_m=geodesic,
        total_length_difference_percent=100 * (planar - geodesic) / geodesic,
    )


def analyze(paths):
    areas, all_segments = [], []
    for path in sorted(paths):
        raw = path.read_bytes()
        data = json.loads(raw)
        city = path.stem.removesuffix("_environment")
        segments = [
            dict(study_area=city, **measure_segment(road, data["map_meta"]["origin_wgs84"]))
            for road in data["road_segments"]
        ]
        try:
            source = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            source = str(path.resolve())
        areas.append(
            dict(
                study_area=city,
                source=source,
                origin_wgs84=data["map_meta"]["origin_wgs84"],
                **summarize(segments),
            )
        )
        all_segments.extend(segments)
    return dict(
        method="Inverse local equirectangular coordinates to WGS84 longitude/latitude using recorded origin and R=6378137 m. Compare each corridor polyline Euclidean length with the sum of WGS84 ellipsoidal geodesic distances between consecutive vertices (pyproj.Geod.line_length).",
        scope="Checks horizontal length distortion of mapped corridor polylines, not absolute positioning accuracy, source-data accuracy, obstacle clearance or optimization sensitivity.",
        earth_radius_m=RADIUS_M,
        ellipsoid="WGS84",
        inverse_projection="lon=lon0+degrees(x/(R*cos(radians(lat0)))); lat=lat0+degrees(y/R)",
        relative_error_definition="100 * abs(L_planar - L_geodesic) / L_geodesic",
        planar_length_source="Recomputed from every geometry vertex; stored length is not used",
        versions=dict(
            python=platform.python_version(),
            pyproj=pyproj.__version__,
            proj=pyproj.proj_version_str,
        ),
        **summarize(all_segments),
        study_areas=areas,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data/processed",
        help="Directory containing <city>/<city>_environment.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output/projection.json",
        help="JSON report path (default: output/projection.json)",
    )
    args = parser.parse_args()
    try:
        result = analyze(list(args.data_dir.glob("*/*_environment.json")))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Study area       Segments   Max relative error (%)   Max distance error (m)")
    for area in result["study_areas"]:
        print(
            f"{area['study_area']:<17}{area['segment_count']:>8}"
            f"{area['max_absolute_relative_length_difference_percent']:>25.9f}"
            f"{area['max_absolute_segment_length_difference_m']:>25.9f}"
        )
    print(f"Total segments: {result['segment_count']}")
    print(
        f"Maximum absolute relative error: {result['max_absolute_relative_length_difference_percent']:.12f}%"
    )
    print(
        f"Maximum absolute distance error: {result['max_absolute_segment_length_difference_m']:.12f} m"
    )
    for label, key in [
        ("Relative maximum", "max_relative_error_segment"),
        ("Distance maximum", "max_absolute_error_segment"),
    ]:
        record = result[key]
        print(f"{label}: {record['study_area']} / {record['corridor_id']}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
