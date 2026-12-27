#!/usr/bin/env python3
"""Render a generated UAV instance as a city map and a task DAG."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.path import Path as MatplotlibPath
from matplotlib.patches import Patch, PathPatch
import networkx as nx
import numpy as np


BACKGROUND_CHOICES = ("none", "population", "risk")


def load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_environment(
    instance: dict, instance_path: Path, override: Path | None
) -> tuple[dict, Path | None]:
    if override is not None:
        path = override.expanduser().resolve()
        return load_json(path), path
    reference = instance.get("environment_ref")
    if isinstance(reference, str) and reference:
        path = Path(reference).expanduser()
        if not path.is_absolute():
            path = instance_path.parent / path
        path = path.resolve()
        if not path.is_file():
            raise ValueError(
                f"Referenced environment does not exist: {path}; use --environment to override it"
            )
        return load_json(path), path
    embedded = instance.get("city_map")
    if isinstance(embedded, dict):
        return embedded, None
    raise ValueError(
        "Instance has neither environment_ref nor an embedded city_map; use --environment"
    )


def validate(instance: dict, environment: dict) -> None:
    try:
        bounds = environment["map_meta"]["bounds_local"]
        for key in ("min_x", "min_y", "max_x", "max_y"):
            float(bounds[key])
        roads = environment["road_segments"]
        buildings = environment["building_features"]
        tasks = instance["tasks"]
        sp = instance["Sp"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid instance/environment structure near {exc}") from exc
    if (
        not isinstance(roads, list)
        or not isinstance(buildings, list)
        or not isinstance(tasks, list)
    ):
        raise ValueError("road_segments, building_features, and tasks must be arrays")
    if not isinstance(sp, list) or len(sp) != 2:
        raise ValueError("Sp must be [x, y]")
    task_ids = []
    for task in tasks:
        if not isinstance(task, dict) or not isinstance(task.get("Tid"), int):
            raise ValueError("Every task needs an integer Tid")
        point = task.get("Tp")
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"Task {task.get('Tid')} needs Tp=[x, y]")
        float(point[0])
        float(point[1])
        if not isinstance(task.get("parents", []), list):
            raise ValueError(f"Task {task['Tid']} parents must be an array")
        task_ids.append(task["Tid"])
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Duplicate task IDs")
    known = set(task_ids)
    for task in tasks:
        if any(
            not isinstance(parent, int) or parent not in known or parent == task["Tid"]
            for parent in task.get("parents", [])
        ):
            raise ValueError(f"Task {task['Tid']} has an invalid parent")


def signed_area(ring: list[list[float]]) -> float:
    values = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
    return 0.5 * sum(
        first[0] * second[1] - second[0] * first[1]
        for first, second in zip(values, values[1:] + values[:1])
    )


def compound_patch(feature: dict) -> PathPatch:
    vertices, codes = [], []
    for ring_index, raw_ring in enumerate([feature["polygon"], *feature.get("holes", [])]):
        ring = [[float(point[0]), float(point[1])] for point in raw_ring]
        if len(ring) < 3:
            continue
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


def draw_population(axis, figure, environment):
    population = environment["risk_field"]["population_grid"]
    values = np.asarray(population["values"], dtype=float)
    shape = tuple(map(int, population["shape"]))
    if values.shape != shape or not np.all(np.isfinite(values)):
        raise ValueError("Invalid population grid values or shape")
    bounds = population["bounds_local"]
    positive = values[values > 0]
    norm = None
    if positive.size:
        low = max(float(np.percentile(positive, 2)), 1e-9)
        high = max(float(np.percentile(positive, 98)), low * 1.01)
        norm = LogNorm(vmin=low, vmax=high)
    image = axis.imshow(
        values,
        extent=(bounds["min_x"], bounds["max_x"], bounds["min_y"], bounds["max_y"]),
        origin="upper",
        cmap="YlOrRd",
        norm=norm,
        interpolation="nearest",
        alpha=0.78,
        zorder=0,
    )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Population count (persons/cell)")


def draw_risk(axis, figure, environment, grid_size: int):
    centers = environment.get("risk_field", {}).get("centers", [])
    if not centers:
        raise ValueError("Risk background requested, but risk_field.centers is empty")
    bounds = environment["map_meta"]["bounds_local"]
    width = float(bounds["max_x"]) - float(bounds["min_x"])
    height = float(bounds["max_y"]) - float(bounds["min_y"])
    if width >= height:
        columns = grid_size
        rows = max(2, round(grid_size * height / width))
    else:
        rows = grid_size
        columns = max(2, round(grid_size * width / height))
    x = np.linspace(bounds["min_x"], bounds["max_x"], columns)
    y = np.linspace(bounds["min_y"], bounds["max_y"], rows)
    xx, yy = np.meshgrid(x, y)
    values = np.zeros_like(xx, dtype=float)
    for center in centers:
        amplitude = float(center["amplitude"])
        sigma = float(center["sigma"])
        if not math.isfinite(amplitude) or not math.isfinite(sigma) or amplitude < 0 or sigma <= 0:
            raise ValueError("Risk centers require nonnegative amplitude and positive sigma")
        values += amplitude * np.exp(
            -((xx - float(center["x"])) ** 2 + (yy - float(center["y"])) ** 2) / (2 * sigma**2)
        )
    high = float(np.percentile(values, 99))
    norm = Normalize(vmin=0.0, vmax=high if high > 0 else 1.0)
    image = axis.imshow(
        values,
        extent=(bounds["min_x"], bounds["max_x"], bounds["min_y"], bounds["max_y"]),
        origin="lower",
        cmap="magma",
        norm=norm,
        interpolation="bilinear",
        alpha=0.80,
        zorder=0,
    )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Gaussian risk field")


def render_map(
    instance: dict,
    environment: dict,
    output: Path,
    background: str,
    dpi: int,
    risk_grid_size: int,
    task_labels: str,
) -> None:
    figure, axis = plt.subplots(figsize=(12.5, 9.5), dpi=160, constrained_layout=True)
    axis.set_facecolor("white")
    if background == "population":
        draw_population(axis, figure, environment)
    elif background == "risk":
        draw_risk(axis, figure, environment, risk_grid_size)

    features = environment.get("building_features", [])
    water = [
        compound_patch(item)
        for item in features
        if (item.get("feature_type") == "water" or item.get("building_type") == "water")
        and len(item.get("polygon", [])) >= 3
    ]
    buildings = [
        compound_patch(item)
        for item in features
        if item.get("feature_type") != "water"
        and item.get("building_type") != "water"
        and len(item.get("polygon", [])) >= 3
    ]
    if water:
        axis.add_collection(
            PatchCollection(
                water,
                facecolor="#55b5df",
                edgecolor="#277da1",
                linewidth=0.25,
                alpha=0.68,
                zorder=1,
            )
        )
    if buildings:
        face_alpha = 0.70 if background == "none" else 0.48
        axis.add_collection(
            PatchCollection(
                buildings,
                facecolor="#cbc8c1",
                edgecolor="#484848",
                linewidth=0.20,
                alpha=face_alpha,
                zorder=2,
            )
        )

    roads = environment.get("road_segments", [])
    if roads:
        axis.add_collection(
            LineCollection(
                [road["geometry"] for road in roads],
                colors="#087f8c",
                linewidths=1.05,
                alpha=0.86,
                zorder=3,
            )
        )

    tasks = instance["tasks"]
    task_x = [float(task["Tp"][0]) for task in tasks]
    task_y = [float(task["Tp"][1]) for task in tasks]
    task_size = max(24, min(72, 900 / max(1, math.sqrt(len(tasks)))))
    axis.scatter(
        task_x,
        task_y,
        s=task_size,
        marker="o",
        facecolor="#f77f00",
        edgecolor="white",
        linewidth=0.9,
        zorder=5,
    )
    show_labels = task_labels == "all" or (task_labels == "auto" and len(tasks) <= 50)
    if show_labels:
        for task in tasks:
            axis.annotate(
                str(task["Tid"]),
                task["Tp"],
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
                weight="bold",
                color="#542400",
                zorder=6,
                bbox={"boxstyle": "round,pad=.10", "fc": (1, 1, 1, 0.68), "ec": "none"},
            )

    sp = [float(value) for value in instance["Sp"]]
    axis.scatter(
        [sp[0]],
        [sp[1]],
        s=190,
        marker="*",
        facecolor="#2a9d55",
        edgecolor="white",
        linewidth=1.2,
        zorder=7,
    )

    bounds = environment["map_meta"]["bounds_local"]
    axis.set_xlim(float(bounds["min_x"]), float(bounds["max_x"]))
    axis.set_ylim(float(bounds["min_y"]), float(bounds["max_y"]))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Local x (m)")
    axis.set_ylabel("Local y (m)")
    instance_id = instance.get("_plot_name", "UAV instance")
    uavs = instance.get("UAV", [])
    type_count = len(uavs[0].get("Uc", [])) if uavs else 0
    axis.set_title(
        f"{instance_id}: task and start positions\n"
        f"background={background} · tasks={len(tasks)} · UAVs={len(uavs)} · types={type_count}"
    )
    legend = [
        Line2D([0], [0], color="#087f8c", lw=2, label="Low-altitude corridor"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#f77f00",
            markeredgecolor="white",
            markersize=7,
            label="Task",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#2a9d55",
            markeredgecolor="white",
            markersize=11,
            label="Sp",
        ),
        Patch(facecolor="#cbc8c1", edgecolor="#484848", label="Building"),
    ]
    if water:
        legend.append(Patch(facecolor="#55b5df", edgecolor="#277da1", label="Water"))
    axis.legend(handles=legend, loc="lower right", framealpha=0.92)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def task_graph(instance: dict) -> nx.DiGraph:
    graph = nx.DiGraph()
    tasks = instance["tasks"]
    graph.add_nodes_from(task["Tid"] for task in tasks)
    graph.add_edges_from(
        (parent, task["Tid"]) for task in tasks for parent in task.get("parents", [])
    )
    if not nx.is_directed_acyclic_graph(graph):
        cycle = nx.find_cycle(graph)
        raise ValueError(f"Task precedence graph contains a cycle: {cycle}")
    return graph


def layered_positions(graph: nx.DiGraph) -> tuple[dict, list[list[int]]]:
    generations = [sorted(generation) for generation in nx.topological_generations(graph)]
    if len(generations) == 1 and graph.number_of_edges() == 0:
        nodes = generations[0]
        columns = max(1, math.ceil(math.sqrt(len(nodes))))
        positions = {
            node: (index % columns, -(index // columns)) for index, node in enumerate(nodes)
        }
        return positions, generations
    positions = {}
    for layer, nodes in enumerate(generations):
        if len(nodes) == 1:
            positions[nodes[0]] = (layer, 0.0)
        else:
            for index, node in enumerate(nodes):
                positions[node] = (layer, 1.0 - 2.0 * index / (len(nodes) - 1))
    return positions, generations


def render_dag(instance: dict, output: Path, dpi: int, show_labels: bool) -> None:
    graph = task_graph(instance)
    positions, generations = layered_positions(graph)
    task_count = graph.number_of_nodes()
    figure_width = max(10.0, min(22.0, 2.2 * len(generations) + 4.0))
    figure_height = max(7.0, min(18.0, 0.34 * max((len(g) for g in generations), default=1) + 6.0))
    figure, axis = plt.subplots(
        figsize=(figure_width, figure_height), dpi=160, constrained_layout=True
    )
    sources = {node for node in graph if graph.in_degree(node) == 0}
    sinks = {node for node in graph if graph.out_degree(node) == 0}
    isolated = {node for node in graph if graph.degree(node) == 0}
    source_only, sink_only = sources - isolated, sinks - isolated
    intermediate = set(graph) - sources - sinks
    colors = [
        (
            "#7b8794"
            if node in isolated
            else "#2a9d55" if node in sources else "#e76f51" if node in sinks else "#457b9d"
        )
        for node in graph
    ]
    node_size = max(130, min(700, 15000 / max(task_count, 1)))
    nx.draw_networkx_edges(
        graph,
        positions,
        ax=axis,
        edge_color="#667085",
        width=1.0,
        alpha=0.65,
        arrows=True,
        arrowsize=max(7, min(15, 220 / max(10, task_count))),
        node_size=node_size,
        connectionstyle="arc3,rad=0.035",
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=axis,
        node_color=colors,
        node_size=node_size,
        edgecolors="white",
        linewidths=0.9,
    )
    if show_labels:
        font_size = 8 if task_count <= 40 else 6 if task_count <= 80 else 5
        nx.draw_networkx_labels(
            graph, positions, ax=axis, font_size=font_size, font_color="white", font_weight="bold"
        )
    critical_path_tasks = nx.dag_longest_path_length(graph) + 1 if task_count else 0
    instance_id = instance.get("_plot_name", "UAV instance")
    axis.set_title(
        f"{instance_id}: task precedence DAG\n"
        f"tasks={task_count} · edges={graph.number_of_edges()} · sources={len(sources)} · sinks={len(sinks)}"
        f" · critical path={critical_path_tasks} tasks"
    )
    legend = []
    if source_only:
        legend.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#2a9d55",
                markersize=8,
                label="Source task",
            )
        )
    if intermediate:
        legend.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#457b9d",
                markersize=8,
                label="Intermediate task",
            )
        )
    if sink_only:
        legend.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#e76f51",
                markersize=8,
                label="Sink task",
            )
        )
    if isolated:
        legend.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#7b8794",
                markersize=8,
                label="Isolated task",
            )
        )
    axis.legend(handles=legend, loc="upper right", framealpha=0.92)
    axis.margins(0.10)
    axis.set_axis_off()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("instance", type=Path, help="Instance JSON produced by generate_data.py")
    parser.add_argument("--environment", type=Path, help="Override environment JSON path")
    parser.add_argument(
        "--background", choices=BACKGROUND_CHOICES, default="none", help="Map background"
    )
    parser.add_argument(
        "--output-map", type=Path, help="Map PNG path; default is beside the instance"
    )
    parser.add_argument(
        "--output-dag", type=Path, help="DAG PNG path; default is beside the instance"
    )
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument(
        "--risk-grid-size",
        type=int,
        default=420,
        help="Long side of the rendered Gaussian-risk grid",
    )
    parser.add_argument("--task-labels", choices=("auto", "all", "none"), default="auto")
    parser.add_argument("--hide-dag-labels", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.dpi <= 0 or args.risk_grid_size < 2:
            raise ValueError("--dpi must be positive and --risk-grid-size must be at least 2")
        instance_path = args.instance.expanduser().resolve()
        instance = load_json(instance_path)
        instance["_plot_name"] = instance_path.stem
        environment, environment_path = load_environment(instance, instance_path, args.environment)
        validate(instance, environment)
        output_map = args.output_map or instance_path.with_name(
            f"{instance_path.stem}_map_{args.background}.png"
        )
        output_dag = args.output_dag or instance_path.with_name(f"{instance_path.stem}_dag.png")
        output_map, output_dag = (
            output_map.expanduser().resolve(),
            output_dag.expanduser().resolve(),
        )
        if output_map == output_dag:
            raise ValueError("--output-map and --output-dag must be different files")
        render_map(
            instance,
            environment,
            output_map,
            args.background,
            args.dpi,
            args.risk_grid_size,
            args.task_labels,
        )
        render_dag(instance, output_dag, args.dpi, not args.hide_dag_labels)
        print(f"Environment: {environment_path or 'embedded city_map'}")
        print(f"Saved map: {output_map}")
        print(f"Saved DAG: {output_dag}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
