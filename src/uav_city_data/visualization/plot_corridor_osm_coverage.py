#!/usr/bin/env python3
"""Measure coverage of width-filtered OSM roads by buffered manual UAV corridors.

Example:
    uav-city plot-corridor-coverage \
        --reference-map data/processed/Shenzhen/Shenzhen_reference_map.json \
        --uav-corridor-map data/processed/Shenzhen/Shenzhen_uav_corridor_map.json \
        --width 5 --height 20 --manual-buffer 10 --osm-buffer 0.1

Both centerline networks and their buffers are clipped to reference bounds_local.
Width is read directly from reference road_segments (including default values).
Omit clipped boundary buildings. Keep OSM width > width, remove whole roads intersecting buildings whose
[min_height, height] intersects [H - 2, H + 2] (including boundary contact),
then select the largest component
using the editor rule: node count, road count, total length, then input order.
Manual and OSM buffer radii are independently specified in metres.
Coverage = intersection / OSM buffer area. Buildings come from reference_map.
The plot shows centerlines only: green OSM below red manual corridors.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from shapely.geometry import LineString, GeometryCollection, box
from shapely.strtree import STRtree
from shapely.ops import unary_union

from uav_city_data.paths import ROOT
from uav_city_data.baselines.shortest_paths import _build_obstacles

BUILDING_HEIGHT_MARGIN_M = 2.0


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def line_parts(geometry):
    if geometry.geom_type in {"LineString", "LinearRing"}:
        if geometry.length > 0:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from line_parts(part)


def road_coordinates(road):
    coords = road.get("geometry")
    if coords is None:
        coords = [[road[end]["x"], road[end]["y"]] for end in ["start", "end"]]
    return coords


def largest_connected_roads(roads):
    """Match Corridor Studio: endpoint IDs, then nodes/roads/length/input order.

    Select before clipping or geometric union; crossing lines alone do not join
    components, and direction is ignored.
    """
    by_node = {}
    for index, road in enumerate(roads):
        for key in ("start_intersection_id", "end_intersection_id"):
            by_node.setdefault(road[key], []).append(index)
    visited, best, best_score, component_count = set(), [], (-1, -1, -1), 0
    for start in range(len(roads)):
        if start in visited:
            continue
        component_count += 1
        stack, indexes, nodes, length = [start], [], set(), 0.0
        visited.add(start)
        while stack:
            index = stack.pop()
            road = roads[index]
            indexes.append(index)
            stored_length = float(road.get("length") or 0)
            if not stored_length or math.isnan(stored_length):
                coords = road_coordinates(road)
                stored_length = sum(
                    math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(coords, coords[1:])
                )
            length += stored_length
            for key in ("start_intersection_id", "end_intersection_id"):
                node = road[key]
                nodes.add(node)
                for neighbor in by_node[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
        score = (len(nodes), len(indexes), length)
        if score > best_score:
            best, best_score = indexes, score
    return [roads[index] for index in best], component_count


def road_line(road):
    label = f"Road {road.get('id', '<unknown>')}"
    coords = road_coordinates(road)
    if len(coords) < 2:
        raise ValueError(f"{label} needs at least two coordinates")
    points = []
    for point in coords:
        if len(point) != 2:
            raise ValueError(f"{label} requires 2D local coordinates")
        points.append(
            [finite_number(point[0], label + " x"), finite_number(point[1], label + " y")]
        )
    return LineString(points)


def obstacle_buildings(reference, region, height):
    """Use the planner's closed AGL interval, boundary exclusion and footprint repair.

    Coverage retains its original unbuffered building footprints. The manual
    and OSM network buffers below measure coverage, not collision clearance.
    """
    x0, y0, x1, y1 = region.bounds
    obstacles = _build_obstacles(
        reference,
        height,
        [[x0, y0], [x1, y1]],
        buffer_m=0.0,
        height_margin_m=BUILDING_HEIGHT_MARGIN_M,
    ).tree
    indexes = obstacles.query(region, predicate="intersects")
    return STRtree(obstacles.geometries[indexes]), len(indexes)


def read_network(data, region, minimum_width=None, obstacles=None):
    lines = []
    roads = data["road_segments"]
    stats = dict(
        input_segments=len(roads),
        at_or_below_width_segments=0,
        retained_segments=0,
        outside_or_zero_length_segments=0,
    )
    if minimum_width is not None:
        filtered = []
        for road in roads:
            label = f"Road {road.get('id', '<unknown>')}"
            if road.get("width") is None:
                raise ValueError(
                    f"{label} has no width; supply a reference map with default widths filled"
                )
            width = finite_number(road["width"], label + " width")
            if width <= 0:
                raise ValueError(f"{label} width must be positive")
            if width <= minimum_width:
                stats["at_or_below_width_segments"] += 1
            else:
                filtered.append(road)
        stats["width_filtered_segments"] = len(filtered)
        clear_roads, blocked_ids = [], []
        for road in filtered:
            # Only compare within the study area, but remove the whole segment.
            centerline = road_line(road).intersection(region)
            if obstacles is not None and len(obstacles.query(centerline, predicate="intersects")):
                blocked_ids.append(road["id"])
            else:
                clear_roads.append(road)
        roads, components = largest_connected_roads(clear_roads)
        stats.update(
            building_blocked_segments=len(blocked_ids),
            building_blocked_road_ids=blocked_ids,
            building_filtered_segments=len(clear_roads),
            building_filtered_component_count=components,
            largest_component_segments=len(roads),
            discarded_other_component_segments=len(clear_roads) - len(roads),
        )
    for road in roads:
        clipped = list(line_parts(road_line(road).intersection(region)))
        if not clipped:
            stats["outside_or_zero_length_segments"] += 1
            continue
        stats["retained_segments"] += 1
        lines.extend(clipped)
    network = unary_union(lines) if lines else GeometryCollection()
    stats["unique_centerline_length_m"] = network.length
    return network, stats


def compare(reference, corridors, width, height, manual_buffer, osm_buffer):
    width = finite_number(width, "width")
    if width <= 0:
        raise ValueError("width must be positive (metres)")
    height = finite_number(height, "height")
    manual_buffer = finite_number(manual_buffer, "manual-buffer")
    osm_buffer = finite_number(osm_buffer, "osm-buffer")
    if height < 0 or manual_buffer <= 0 or osm_buffer <= 0:
        raise ValueError("height must be nonnegative; both buffer radii must be positive (metres)")
    meta = reference["map_meta"]
    manual_origin = corridors.get("map_meta", {}).get("origin_wgs84")
    if manual_origin != meta["origin_wgs84"]:
        raise ValueError(
            "Maps must have the same origin_wgs84 and use the same local metre coordinates"
        )
    bounds = meta["bounds_local"]
    x0, y0, x1, y1 = [
        finite_number(bounds[key], key) for key in ["min_x", "min_y", "max_x", "max_y"]
    ]
    if x0 >= x1 or y0 >= y1:
        raise ValueError("bounds_local must describe a nonempty rectangle")
    region = box(x0, y0, x1, y1)
    obstacles, obstacle_count = obstacle_buildings(reference, region, height)
    osm, osm_stats = read_network(reference, region, minimum_width=width, obstacles=obstacles)
    manual, manual_stats = read_network(corridors, region)
    # Union first to avoid counting overlaps within either network more than once.
    # Fixed 32 segments per quarter-circle approximate round caps and joins.
    osm_area = osm.buffer(
        osm_buffer, quad_segs=32, cap_style="round", join_style="round"
    ).intersection(region)
    manual_area = manual.buffer(
        manual_buffer, quad_segs=32, cap_style="round", join_style="round"
    ).intersection(region)
    intersection = osm_area.intersection(manual_area).area
    score = intersection / osm_area.area if osm_area.area > 0 else None
    result = dict(
        width_threshold_m=width,
        height_threshold_m=height,
        building_height_margin_m=BUILDING_HEIGHT_MARGIN_M,
        building_height_tolerance_m=0.0,
        exclude_boundary_buildings=True,
        building_horizontal_buffer_m=0.0,
        building_height_rule="[min_height, height] intersects [H - 2, H + 2]; boundary contact included; missing min_height defaults to 0; AGL",
        obstacle_building_count=obstacle_count,
        manual_buffer_radius_m=manual_buffer,
        osm_buffer_radius_m=osm_buffer,
        bounds_local=bounds,
        metric="OSM coverage = intersection area / OSM buffer area",
        osm_filter="width > threshold; remove whole segments whose centerlines intersect buildings with min_height <= H + 2 and height >= H - 2, including footprint contact and excluding clipped boundary buildings; then largest connected component by endpoint IDs, ranked by node count, road count, total length, input order",
        buffering="Independent manual/OSM radii; round caps/joins; quad_segs=32; centerlines and buffers clipped to bounds_local",
        osm=osm_stats,
        manual=manual_stats,
        osm_buffer_area_m2=osm_area.area,
        manual_buffer_area_m2=manual_area.area,
        intersection_area_m2=intersection,
        osm_coverage=score,
        osm_coverage_percent=100 * score if score is not None else None,
        status="ok" if score is not None else "undefined_osm_network_empty",
    )
    return result, osm, manual, region


def plot(result, osm, manual, region, stem, dpi, formats=("png", "pdf")):
    fig, ax = plt.subplots(figsize=(10, 8))
    for network, color, order, thickness in [(osm, "#159447", 1, 1.3), (manual, "#dc3545", 2, 1.1)]:
        lines = [list(part.coords) for part in line_parts(network)]
        ax.add_collection(LineCollection(lines, colors=color, linewidths=thickness, zorder=order))
    x0, y0, x1, y1 = region.bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("Local easting (m)")
    ax.set_ylabel("Local northing (m)")
    score = (
        f"{result['osm_coverage']:.2%}"
        if result["osm_coverage"] is not None
        else "undefined (OSM empty)"
    )
    ax.set_title(
        f"OSM roads and manual UAV corridors\nwidth > {result['width_threshold_m']:g} m | manual radius = {result['manual_buffer_radius_m']:g} m | OSM radius = {result['osm_buffer_radius_m']:g} m\nH = {result['height_threshold_m']:g} m | obstacles: min_height \u2264 H + 2, height \u2265 H \u2212 2 | OSM coverage = {score}"
    )
    ax.legend(
        handles=[
            Line2D([], [], color="#159447", label="Filtered OSM largest component"),
            Line2D([], [], color="#dc3545", label="Manual UAV corridors"),
        ],
        loc="upper right",
    )
    fig.tight_layout()
    for extension in formats:
        path = stem.with_suffix("." + extension)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-map", type=Path, required=True)
    parser.add_argument("--uav-corridor-map", type=Path, required=True)
    parser.add_argument(
        "--width",
        type=float,
        required=True,
        help="Strict OSM width threshold in metres (keep > width)",
    )
    parser.add_argument(
        "--height",
        type=float,
        required=True,
        help="H in metres AGL: buildings whose [min_height, height] overlaps [H - 2, H + 2] block intersecting OSM segments, including boundary contact",
    )
    parser.add_argument(
        "--manual-buffer",
        type=float,
        required=True,
        help="Manual UAV corridor buffer radius in metres",
    )
    parser.add_argument(
        "--osm-buffer", type=float, required=True, help="OSM road buffer radius in metres"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/corridor_osm_coverage")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=("png", "pdf"))
    args = parser.parse_args()
    try:
        result, osm, manual, region = compare(
            load_json(args.reference_map),
            load_json(args.uav_corridor_map),
            args.width,
            args.height,
            args.manual_buffer,
            args.osm_buffer,
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    result["reference_map"] = str(args.reference_map.resolve())
    result["uav_corridor_map"] = str(args.uav_corridor_map.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    city = args.reference_map.stem.removesuffix("_reference_map")
    stem = args.output_dir / city
    report_path = stem.with_suffix(".json")
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot(result, osm, manual, region, stem, args.dpi, args.formats)
    print(report_path)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
