#!/usr/bin/env python3
"""Render OSM building heights, water, and UAV corridors with interactive Matplotlib 3-D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MatplotlibPath
from matplotlib.patches import PathPatch
from mpl_toolkits.mplot3d import art3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection


def render_city_3d(
    input_path: Path,
    output_path: Path,
    elevation: float = 38.0,
    azimuth: float = -58.0,
    vertical_exaggeration: float = 3.0,
    dpi: int = 220,
) -> None:
    city = json.loads(input_path.read_text(encoding="utf-8"))
    figure = plt.figure(figsize=(9, 6.5), dpi=100, facecolor="white")
    axis = figure.add_subplot(111, projection="3d", facecolor="white")

    roof_paths = []
    water_paths = []
    wall_faces = []
    heights = []

    def signed_area(ring: list[tuple[float, float]]) -> float:
        return 0.5 * sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(ring, ring[1:] + ring[:1])
        )

    def compound_path(rings: list[list[tuple[float, float]]]) -> MatplotlibPath:
        vertices = []
        codes = []
        for ring_index, raw_ring in enumerate(rings):
            ring = list(raw_ring)
            if (signed_area(ring) > 0.0) != (ring_index == 0):
                ring.reverse()
            ring.append(ring[0])
            vertices.extend(ring)
            codes.extend(
                [
                    MatplotlibPath.MOVETO,
                    *([MatplotlibPath.LINETO] * (len(ring) - 2)),
                    MatplotlibPath.CLOSEPOLY,
                ]
            )
        return MatplotlibPath(vertices, codes)

    for building in city.get("building_features", []):
        polygon = building.get("polygon", [])
        if len(polygon) < 4:
            continue
        points = [(float(point[0]), float(point[1])) for point in polygon]
        if points[0] == points[-1]:
            points = points[:-1]
        if len(points) < 3:
            continue
        rings = [points]
        for raw_hole in building.get("holes", []):
            hole = [(float(point[0]), float(point[1])) for point in raw_hole]
            if len(hole) > 1 and hole[0] == hole[-1]:
                hole.pop()
            if len(hole) >= 3:
                rings.append(hole)
        if building.get("feature_type") == "water":
            water_paths.append(compound_path(rings))
            continue

        height = max(float(building.get("height", 0.0)), 0.0)
        min_height = max(float(building.get("min_height", 0.0)), 0.0)
        if height <= min_height:
            continue
        heights.append(height)
        roof_paths.append((compound_path(rings), height))
        for ring in rings:
            for first, second in zip(ring, ring[1:] + ring[:1]):
                wall_faces.append(
                    [
                        (first[0], first[1], min_height),
                        (second[0], second[1], min_height),
                        (second[0], second[1], height),
                        (first[0], first[1], height),
                    ]
                )

    for water_path in water_paths:
        patch = PathPatch(
            water_path,
            facecolor="#4ea8de",
            edgecolor="#277da1",
            linewidth=0.18,
            alpha=1.0,
        )
        axis.add_patch(patch)
        art3d.pathpatch_2d_to_3d(patch, z=0.0, zdir="z")

    if wall_faces:
        walls = Poly3DCollection(
            wall_faces,
            facecolor="#82909c",
            edgecolor="#5d6872",
            linewidth=0.05,
            alpha=1.0,
            zsort="average",
        )
        walls.set_alpha(1.0)
        axis.add_collection3d(walls)

    for roof_path, height in roof_paths:
        patch = PathPatch(
            roof_path,
            facecolor="#d9dee3",
            edgecolor="#59636d",
            linewidth=0.08,
            alpha=1.0,
        )
        axis.add_patch(patch)
        art3d.pathpatch_2d_to_3d(patch, z=height, zdir="z")

    road_lines = []
    for road in city.get("road_segments", []):
        geometry = road.get("geometry", [])
        for first, second in zip(geometry, geometry[1:]):
            road_lines.append(
                [
                    (float(first[0]), float(first[1]), 0.8),
                    (float(second[0]), float(second[1]), 0.8),
                ]
            )
    if road_lines:
        roads = Line3DCollection(
            road_lines,
            colors="#155e75",
            linewidths=0.45,
            alpha=1.0,
        )
        roads.set_alpha(1.0)
        axis.add_collection3d(roads)

    nodes = city.get("intersection_nodes", [])
    if nodes:
        axis.scatter(
            [float(node["x"]) for node in nodes],
            [float(node["y"]) for node in nodes],
            [1.2] * len(nodes),
            s=9.0,
            color="#d62828",
            alpha=1.0,
            depthshade=False,
            zorder=8,
        )

    map_bounds = city["map_meta"]["bounds_local"]
    min_x, max_x = float(map_bounds["min_x"]), float(map_bounds["max_x"])
    min_y, max_y = float(map_bounds["min_y"]), float(map_bounds["max_y"])
    max_height = max(heights, default=1.0)
    axis.set_xlim(min_x, max_x)
    axis.set_ylim(min_y, max_y)
    axis.set_zlim(0.0, max_height * 1.04)
    axis.set_zticks(np.linspace(0.0, max_height, 5))
    axis.set_box_aspect((max_x - min_x, max_y - min_y, max_height * vertical_exaggeration))
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_xlabel("Local x (m)", labelpad=10)
    axis.set_ylabel("Local y (m)", labelpad=10)
    axis.set_zlabel("Building height (m)", labelpad=8)
    axis.tick_params(axis="z", labelsize=8, pad=1)
    axis.set_title(
        f"Building heights, water, and UAV corridors\n"
        f"vertical exaggeration ×{vertical_exaggeration:g}",
        pad=18,
    )
    axis.grid(False)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor("white")
        pane.set_edgecolor("#c7cdd3")
        pane.set_alpha(1.0)

    figure.tight_layout()
    figure.patch.set_alpha(1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )
    plt.show()
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--elevation", type=float, default=38.0)
    parser.add_argument("--azimuth", type=float, default=-58.0)
    parser.add_argument("--vertical-exaggeration", type=float, default=3.0)
    parser.add_argument("--dpi", type=int, default=220)
    arguments = parser.parse_args()
    render_city_3d(
        arguments.input,
        arguments.output,
        arguments.elevation,
        arguments.azimuth,
        arguments.vertical_exaggeration,
        arguments.dpi,
    )
    print(f"Saved: {arguments.output}")


if __name__ == "__main__":
    main()
