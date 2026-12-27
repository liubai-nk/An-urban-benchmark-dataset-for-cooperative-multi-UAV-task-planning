#!/usr/bin/env python3
"""Plot roads, buildings, the planner's combined ground-risk grid, and wind.

Source reconstructed from the surviving Python 3.12 bytecode cache.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.path import Path as MatplotlibPath
from matplotlib.patches import Patch, PathPatch

from uav_city_data.core.muta_core import prepare_city_map
from uav_city_data.visualization.plot_city_population_3d import render_city_3d


def render_integrated_2d(input_path: Path, output_path: Path, dpi: int = 240) -> None:
    city = json.loads(input_path.read_text(encoding="utf-8"))
    # Reuse the evaluator: normalize population and amenity Gaussian fields
    # separately on the population grid, then add them without renormalizing.
    # Altitude exposure factors belong to path evaluation, not this ground map.
    risk_grid = prepare_city_map(city).risk
    if risk_grid is None:
        raise ValueError("The planner's ground-risk map requires a population reference grid")
    values = risk_grid.values
    rows, columns = values.shape
    building_source = str(city.get("map_meta", {}).get("building_source", "osm"))
    building_label = (
        "Guangdong building footprint"
        if building_source == "guangdong_building_dataset"
        else "OSM building footprint"
    )

    figure, axis = plt.subplots(figsize=(12.5, 9.0), dpi=160, constrained_layout=True)
    image = axis.imshow(
        values,
        extent=(
            risk_grid.bounds[0, 0],
            risk_grid.bounds[1, 0],
            risk_grid.bounds[0, 1],
            risk_grid.bounds[1, 1],
        ),
        origin="upper",
        cmap="YlOrRd",
        norm=Normalize(vmin=0.0, vmax=2.0),
        interpolation="nearest",
        zorder=0,
    )

    def signed_area(ring: list[list[float]]) -> float:
        points = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
        return 0.5 * sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(points, points[1:] + points[:1])
        )

    def compound_patch(building: dict) -> PathPatch:
        vertices, codes = [], []
        for ring_index, raw_ring in enumerate([building["polygon"], *building.get("holes", [])]):
            ring = [[float(point[0]), float(point[1])] for point in raw_ring]
            if ring[0] == ring[-1]:
                ring.pop()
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
        return PathPatch(MatplotlibPath(vertices, codes))

    water_areas = [
        compound_patch(item)
        for item in city.get("building_features", [])
        if item.get("feature_type") == "water" and len(item.get("polygon", [])) >= 3
    ]
    buildings = [
        compound_patch(item)
        for item in city.get("building_features", [])
        if item.get("feature_type") != "water" and len(item.get("polygon", [])) >= 3
    ]
    if water_areas:
        axis.add_collection(
            PatchCollection(
                water_areas,
                facecolor="#4ea8de",
                edgecolor="#277da1",
                linewidth=0.25,
                alpha=0.86,
                zorder=1,
            )
        )
    if buildings:
        axis.add_collection(
            PatchCollection(
                buildings,
                facecolor="#d8d3c8",
                edgecolor="#393b3d",
                linewidth=0.22,
                alpha=0.82,
                zorder=2,
            )
        )
    roads = city.get("road_segments", [])
    if roads:
        axis.add_collection(
            LineCollection(
                [road["geometry"] for road in roads],
                colors="#087f8c",
                linewidths=[
                    max(0.35, min(2.2, float(road.get("width", 6.0)) / 7.0)) for road in roads
                ],
                alpha=0.94,
                zorder=3,
            )
        )
    nodes = city.get("intersection_nodes", [])
    if nodes:
        axis.scatter(
            [float(node["x"]) for node in nodes],
            [float(node["y"]) for node in nodes],
            s=9.0,
            color="#d62828",
            edgecolors="white",
            linewidths=0.22,
            alpha=0.96,
            zorder=4,
        )

    base = city.get("wind_field", {}).get("base", {})
    wx, wy = float(base.get("wx", 0.0)), float(base.get("wy", 0.0))
    map_bounds = city["map_meta"]["bounds_local"]
    center_x = 0.5 * (float(map_bounds["min_x"]) + float(map_bounds["max_x"]))
    center_y = 0.5 * (float(map_bounds["min_y"]) + float(map_bounds["max_y"]))
    span = min(
        float(map_bounds["max_x"]) - float(map_bounds["min_x"]),
        float(map_bounds["max_y"]) - float(map_bounds["min_y"]),
    )
    speed = math.hypot(wx, wy)
    if speed > 0.0:
        arrow_length = 0.13 * span
        axis.quiver(
            center_x,
            center_y,
            wx / speed * arrow_length,
            wy / speed * arrow_length,
            angles="xy",
            scale_units="xy",
            scale=1,
            color="#12263a",
            width=0.008,
            headwidth=4.5,
            headlength=5.5,
            zorder=5,
        )
    axis.annotate(
        f"10 m wind  {speed:.2f} m/s\nu={wx:.2f}, v={wy:.2f} m/s",
        (center_x, center_y),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=9,
        color="#12263a",
        bbox={"boxstyle": "round,pad=.35", "fc": (1, 1, 1, 0.88), "ec": "#12263a"},
        zorder=6,
    )
    axis.set_xlim(float(map_bounds["min_x"]), float(map_bounds["max_x"]))
    axis.set_ylim(float(map_bounds["min_y"]), float(map_bounds["max_y"]))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Local x (m)")
    axis.set_ylabel("Local y (m)")
    axis.set_title(
        "Integrated city map: UAV road centerlines + buildings + ground risk + wind\n"
        f"{len(roads):,} road segments · {len(buildings):,} building polygons · "
        f"{len(water_areas):,} water polygons · combined ground-risk grid {rows}×{columns}",
        fontsize=13,
    )
    legend = [
        Line2D([0], [0], color="#087f8c", lw=2.0, label="OSM road topology"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#d62828",
            markeredgecolor="white",
            markersize=5,
            label="Road junction",
        ),
        Patch(facecolor="#d8d3c8", edgecolor="#393b3d", label=building_label),
    ]
    if water_areas:
        legend.append(Patch(facecolor="#4ea8de", edgecolor="#277da1", label="OSM water area"))
    axis.legend(handles=legend, loc="lower right", framealpha=0.92)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Combined ground risk (normalized population + Gaussian risk)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-2d", type=Path, required=True)
    parser.add_argument(
        "--output-3d", type=Path, help="Optional existing 3-D building/corridor rendering"
    )
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()
    render_integrated_2d(args.input, args.output_2d, args.dpi)
    print(f"Saved: {args.output_2d}")
    if args.output_3d:
        render_city_3d(args.input, args.output_3d, dpi=args.dpi)
        print(f"Saved: {args.output_3d}")


if __name__ == "__main__":
    main()
