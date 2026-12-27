#!/usr/bin/env python3
"""Build a UAV environment from a converted city JSON, manual corridors, population, and wind.

The city JSON produced by convert_osm_city.py supplies buildings unchanged,
bounds, and map context. Corridor Studio JSON supplies the corridor topology;
WorldPop supplies population counts and GRIB supplies real 10 m wind.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from uav_city_data.preprocessing.convert_osm_worldpop_city import read_population_counts
from uav_city_data.preprocessing.merge_ecmwf_wind_grib import add_wind_to_city


def _polyline_length(points: list[list[float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def load_manual_corridors(path: Path) -> tuple[list[dict], list[dict]]:
    """Load and validate the local-metric JSON exported by Corridor Studio."""
    corridor_map = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(corridor_map, dict):
        raise ValueError(f"Manual corridor file must be a JSON object: {path}")

    raw_nodes = corridor_map.get("intersection_nodes")
    raw_roads = corridor_map.get("road_segments")
    if not isinstance(raw_nodes, list) or not isinstance(raw_roads, list):
        raise ValueError(
            "Manual corridor JSON must contain intersection_nodes and road_segments arrays"
        )

    nodes: dict[str, dict] = {}
    for node in raw_nodes:
        if not isinstance(node, dict):
            raise ValueError("Every manual junction must be a JSON object")
        node_id = str(node.get("id", ""))
        if not node_id or "x" not in node or "y" not in node:
            raise ValueError("Every manual junction needs id, x, and y")
        if node_id in nodes:
            raise ValueError(f"Duplicate manual junction ID: {node_id}")
        nodes[node_id] = {
            "id": node_id,
            "x": float(node["x"]),
            "y": float(node["y"]),
        }

    roads: list[dict] = []
    seen_ids: set[str] = set()
    for index, road in enumerate(raw_roads, 1):
        if not isinstance(road, dict):
            raise ValueError("Every manual road must be a JSON object")
        road_id = str(road.get("id") or f"R{index}")
        start_id = str(road.get("start_intersection_id", ""))
        end_id = str(road.get("end_intersection_id", ""))
        if road_id in seen_ids:
            raise ValueError(f"Duplicate manual road ID: {road_id}")
        if start_id not in nodes or end_id not in nodes:
            raise ValueError(f"{road_id}: start/end junction is missing")
        if start_id == end_id:
            raise ValueError(f"{road_id}: self-loops are not allowed")
        raw_geometry = road.get("geometry") or []
        geometry = [[float(point[0]), float(point[1])] for point in raw_geometry]
        if len(geometry) < 2 or _polyline_length(geometry) <= 0.0:
            raise ValueError(f"{road_id}: geometry must be a non-zero LineString")
        # Topology owns the endpoints.  This also removes tiny serialization
        # discrepancies between Point and LineString coordinates.
        geometry[0] = [nodes[start_id]["x"], nodes[start_id]["y"]]
        geometry[-1] = [nodes[end_id]["x"], nodes[end_id]["y"]]
        length = _polyline_length(geometry)
        roads.append(
            {
                "id": road_id,
                "start_intersection_id": start_id,
                "end_intersection_id": end_id,
                "start": {"x": geometry[0][0], "y": geometry[0][1]},
                "end": {"x": geometry[-1][0], "y": geometry[-1][1]},
                "geometry": geometry,
                "length": length,
            }
        )
        seen_ids.add(road_id)
    if not nodes or not roads:
        raise ValueError("Manual corridor JSON must contain both junctions and roads")
    return list(nodes.values()), roads


def load_city_map(path: Path) -> dict:
    """Read an already converted city without reprocessing its buildings."""
    city = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(city, dict):
        raise ValueError(f"City map must be a JSON object: {path}")
    for field in ("width", "height", "building_features", "map_meta", "risk_field", "air_layers"):
        if field not in city:
            raise ValueError(f"City map is missing {field}: {path}")
    if not isinstance(city["building_features"], list):
        raise ValueError(f"City map building_features must be an array: {path}")
    metadata = city["map_meta"]
    if not isinstance(metadata, dict):
        raise ValueError(f"City map map_meta must be a JSON object: {path}")
    required_coordinates = {
        "bounds_local": ("min_x", "min_y", "max_x", "max_y"),
        "bounds_wgs84": ("minlat", "minlon", "maxlat", "maxlon"),
        "origin_wgs84": ("lat", "lon"),
    }
    for field, coordinates in required_coordinates.items():
        value = metadata.get(field)
        if not isinstance(value, dict) or any(key not in value for key in coordinates):
            raise ValueError(f"City map map_meta.{field} is missing required coordinates: {path}")
    if not isinstance(city["risk_field"], dict):
        raise ValueError(f"City map risk_field must be a JSON object: {path}")
    layers = city["air_layers"]
    if not isinstance(layers, dict) or any(
        not isinstance(layers.get(layer), dict) or "z" not in layers[layer]
        for layer in ("low", "high")
    ):
        raise ValueError(f"City map air_layers must contain low.z and high.z: {path}")
    return city


def validate_manual_corridor_bounds(nodes: list[dict], roads: list[dict], bounds: dict) -> None:
    """Reject manual topology or geometry outside the converted city bounds."""

    def inside(x: float, y: float) -> bool:
        return float(bounds["min_x"]) <= float(x) <= float(bounds["max_x"]) and float(
            bounds["min_y"]
        ) <= float(y) <= float(bounds["max_y"])

    outside_nodes = [node["id"] for node in nodes if not inside(node["x"], node["y"])]
    if outside_nodes:
        raise ValueError(f"Manual junctions outside city bounds: {', '.join(outside_nodes)}")
    outside_roads = [
        road["id"]
        for road in roads
        if any(not inside(point[0], point[1]) for point in road.get("geometry", []))
    ]
    if outside_roads:
        raise ValueError(f"Manual road geometry outside city bounds: {', '.join(outside_roads)}")


def build_environment(args: argparse.Namespace) -> dict:
    manual_nodes, manual_roads = load_manual_corridors(args.manual_corridors)
    city = load_city_map(args.city_map)
    validate_manual_corridor_bounds(manual_nodes, manual_roads, city["map_meta"]["bounds_local"])
    city["intersection_nodes"] = manual_nodes
    city["road_segments"] = manual_roads
    if args.low_altitude is not None:
        city["air_layers"]["low"]["z"] = args.low_altitude
    if args.high_altitude is not None:
        city["air_layers"]["high"]["z"] = args.high_altitude

    counts, population_meta = read_population_counts(
        args.population_raster,
        city["map_meta"]["bounds_wgs84"],
        city["map_meta"]["origin_wgs84"],
        args.grid_resolution_m,
    )
    city["risk_field"]["population_grid"] = {
        **population_meta,
        "values": counts.tolist(),
    }
    city = add_wind_to_city(city, args.wind_grib)
    if args.output_population:
        args.output_population.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output_population,
            population_count=counts,
        )
    return city


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--city-map",
        type=Path,
        required=True,
        help="City JSON produced by convert_osm_city.py; buildings are copied unchanged.",
    )
    parser.add_argument("--population-raster", type=Path, required=True)
    parser.add_argument("--wind-grib", type=Path, required=True)
    parser.add_argument(
        "--manual-corridors",
        type=Path,
        required=True,
        help="Corridor Studio JSON used as the sole source of junctions and roads.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-population", type=Path)
    parser.add_argument("--preview", type=Path, help="Optional integrated 2-D PNG")
    parser.add_argument("--preview-3d", type=Path, help="Optional population/building 3-D PNG")
    parser.add_argument("--grid-resolution-m", type=float, default=100.0)
    parser.add_argument(
        "--low-altitude",
        type=float,
        help="Override low-layer altitude; otherwise keep city JSON value.",
    )
    parser.add_argument(
        "--high-altitude",
        type=float,
        help="Override high-layer altitude; otherwise keep city JSON value.",
    )
    args = parser.parse_args()
    required_inputs = [
        (args.city_map, "converted city JSON"),
        (args.manual_corridors, "manual corridor JSON"),
        (args.population_raster, "population raster"),
        (args.wind_grib, "wind GRIB"),
    ]
    for path, label in required_inputs:
        if not path.is_file():
            parser.error(f"{label} does not exist: {path}")
    if args.grid_resolution_m <= 0.0:
        parser.error("grid resolution must be positive")

    city = build_environment(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(city, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(args.output)

    if args.preview or args.preview_3d:
        from uav_city_data.visualization.plot_integrated_city_layers import render_integrated_2d
        from uav_city_data.visualization.plot_city_population_3d import render_city_3d

        if args.preview:
            render_integrated_2d(args.output, args.preview)
        if args.preview_3d:
            render_city_3d(args.output, args.preview_3d)

    population = city["risk_field"]["population_grid"]
    print(f"Saved: {args.output}")
    print(f"Roads: {len(city['road_segments'])}; " f"nodes: {len(city['intersection_nodes'])}")
    water_count = sum(
        feature.get("feature_type") == "water" for feature in city["building_features"]
    )
    print(
        f"Buildings: {len(city['building_features']) - water_count}; "
        f"water areas: {water_count}; population grid: {population['shape']}; "
        f"source NoData cells: {population.get('source_nodata_cell_count', 0)}; "
        f"filled NoData cells: {population.get('filled_cell_count', 0)}; "
        f"preserved zero/negative cells: "
        f"{population.get('valid_zero_cell_count', 0)}/"
        f"{population.get('valid_negative_cell_count', 0)}"
    )


if __name__ == "__main__":
    main()
