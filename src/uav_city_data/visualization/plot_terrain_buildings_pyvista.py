#!/usr/bin/env python3
"""Render an embedded terrain grid and terrain-anchored buildings with PyVista."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import triangulate


def terrain_arrays(city: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    terrain = city.get("terrain_field")
    if not isinstance(terrain, dict):
        raise ValueError("Environment JSON has no terrain_field; run add_usgs_terrain.py first")
    grid = terrain["grid"]
    elevation = np.asarray(terrain["elevation_m"], dtype=np.float64)
    expected = tuple(int(value) for value in grid["shape"])
    if elevation.shape != expected:
        raise ValueError(
            f"Terrain array shape {elevation.shape} does not match metadata {expected}"
        )
    x = np.linspace(float(grid["x_min_m"]), float(grid["x_max_m"]), elevation.shape[1])
    y = np.linspace(float(grid["y_min_m"]), float(grid["y_max_m"]), elevation.shape[0])
    return x, y, elevation, terrain


def sample_grid(x: np.ndarray, y: np.ndarray, values: np.ndarray, px: float, py: float) -> float:
    column = np.clip((px - x[0]) / (x[1] - x[0]), 0.0, len(x) - 1.0)
    row = np.clip((py - y[0]) / (y[1] - y[0]), 0.0, len(y) - 1.0)
    c0 = min(int(np.floor(column)), len(x) - 2)
    r0 = min(int(np.floor(row)), len(y) - 2)
    dc, dr = column - c0, row - r0
    return float(
        values[r0, c0] * (1.0 - dc) * (1.0 - dr)
        + values[r0, c0 + 1] * dc * (1.0 - dr)
        + values[r0 + 1, c0] * (1.0 - dc) * dr
        + values[r0 + 1, c0 + 1] * dc * dr
    )


def polygon_parts(geometry) -> list[Polygon]:
    geometry = make_valid(geometry)
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    if isinstance(geometry, GeometryCollection):
        return [item for item in geometry.geoms if isinstance(item, Polygon)]
    return []


def add_vertex(points: list[list[float]], x: float, y: float, z: float) -> int:
    points.append([float(x), float(y), float(z)])
    return len(points) - 1


def building_mesh(
    city: dict,
    x: np.ndarray,
    y: np.ndarray,
    elevation: np.ndarray,
    z_reference: float,
    vertical_exaggeration: float,
) -> tuple[pv.PolyData, int]:
    points: list[list[float]] = []
    faces: list[list[int]] = []
    rendered = 0
    for feature in city.get("building_features", []):
        if feature.get("feature_type") == "water" or feature.get("building_type") == "water":
            continue
        outer = feature.get("polygon", [])
        if len(outer) < 4:
            continue
        holes = [ring for ring in feature.get("holes", []) if len(ring) >= 4]
        geometry = Polygon(outer, holes)
        feature_rendered = False
        for polygon in polygon_parts(geometry):
            if polygon.is_empty or polygon.area <= 0.0:
                continue
            anchor = polygon.representative_point()
            ground = sample_grid(x, y, elevation, anchor.x, anchor.y)
            lower = ground + max(float(feature.get("min_height", 0.0)), 0.0)
            upper = ground + float(feature.get("height", 0.0))
            if upper <= lower:
                continue
            z_lower = (lower - z_reference) * vertical_exaggeration
            z_upper = (upper - z_reference) * vertical_exaggeration

            for triangle in triangulate(polygon):
                if not polygon.covers(triangle.representative_point()):
                    continue
                coords = list(triangle.exterior.coords)[:3]
                indices = [add_vertex(points, px, py, z_upper) for px, py in coords]
                faces.append([3, *indices])

            for ring in [polygon.exterior, *polygon.interiors]:
                coords = list(ring.coords)
                for first, second in zip(coords, coords[1:]):
                    indices = [
                        add_vertex(points, first[0], first[1], z_lower),
                        add_vertex(points, second[0], second[1], z_lower),
                        add_vertex(points, second[0], second[1], z_upper),
                        add_vertex(points, first[0], first[1], z_upper),
                    ]
                    faces.append([4, *indices])
            feature_rendered = True
        rendered += int(feature_rendered)
    if not points:
        return pv.PolyData(), 0
    face_array = np.asarray([value for face in faces for value in face], dtype=np.int64)
    return pv.PolyData(np.asarray(points), face_array), rendered


def inclusive_indices(length: int, step: int) -> np.ndarray:
    indices = np.arange(0, length, step, dtype=np.int64)
    if indices[-1] != length - 1:
        indices = np.append(indices, length - 1)
    return indices


def render(
    city: dict,
    output: Path,
    mesh_step: int,
    vertical_exaggeration: float,
    show: bool,
    window_size: tuple[int, int],
) -> None:
    x, y, elevation, terrain = terrain_arrays(city)
    z_reference = float(elevation.min())
    row_indices = inclusive_indices(len(y), mesh_step)
    column_indices = inclusive_indices(len(x), mesh_step)
    plot_x = x[column_indices]
    plot_y = y[row_indices]
    plot_elevation = elevation[np.ix_(row_indices, column_indices)]
    xx, yy = np.meshgrid(plot_x, plot_y, indexing="xy")
    zz = (plot_elevation - z_reference) * vertical_exaggeration
    surface = pv.StructuredGrid(xx, yy, zz)
    surface["elevation_m"] = plot_elevation.ravel(order="F")

    buildings, building_count = building_mesh(
        city,
        x,
        y,
        elevation,
        z_reference,
        vertical_exaggeration,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=not show, window_size=window_size)
    plotter.set_background("white")
    plotter.add_mesh(
        surface,
        scalars="elevation_m",
        cmap="terrain",
        smooth_shading=True,
        show_edges=False,
        scalar_bar_args={"title": "Ground elevation (m, NAVD88)"},
    )
    if buildings.n_points:
        plotter.add_mesh(
            buildings,
            color="#d8d3cb",
            smooth_shading=False,
            show_edges=True,
            edge_color="#77736d",
            line_width=0.25,
        )
    name = city.get("map_meta", {}).get("study_area", "San Francisco")
    plotter.add_title(
        f"{name}: USGS 3DEP bare-earth terrain and OSM buildings",
        font_size=12,
        color="black",
    )
    plotter.show_axes()
    plotter.view_isometric()
    plotter.reset_camera()
    plotter.camera.zoom(1.12)
    plotter.show(screenshot=str(output), auto_close=True)
    stats = terrain["statistics"]
    print(f"Saved: {output}")
    print(f"Terrain mesh: {len(plot_y)} x {len(plot_x)}; buildings rendered: {building_count}")
    print(
        f"Ground elevation: {stats['minimum_m']:.3f} to {stats['maximum_m']:.3f} m; "
        f"vertical exaggeration: {vertical_exaggeration:g}x"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(
            "figures/environments/San_Francisco/San_Francisco_terrain_buildings_pyvista.png"
        ),
    )
    parser.add_argument(
        "--mesh-step",
        type=int,
        default=4,
        help="Use every Nth terrain sample for rendering (JSON remains full resolution)",
    )
    parser.add_argument("--vertical-exaggeration", type=float, default=1.0)
    parser.add_argument("--window-width", type=int, default=2000)
    parser.add_argument("--window-height", type=int, default=1500)
    parser.add_argument("--show", action="store_true", help="Open an interactive PyVista window")
    args = parser.parse_args()
    if args.mesh_step < 1 or args.vertical_exaggeration <= 0:
        parser.error("mesh step and vertical exaggeration must be positive")
    city = json.loads(args.environment.read_text(encoding="utf-8"))
    render(
        city,
        args.output,
        args.mesh_step,
        args.vertical_exaggeration,
        args.show,
        (args.window_width, args.window_height),
    )


if __name__ == "__main__":
    main()
