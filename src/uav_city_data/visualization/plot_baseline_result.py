"""Plot a saved baseline front and selected UAV routes without rerunning search."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import triangulate

from uav_city_data.core.muta_core import _prepare_terrain_grid, _sample_path
from uav_city_data.baselines.io import load_result
from uav_city_data.baselines.shortest_paths import _boundary_building
from .plot_generated_instance import compound_patch, load_environment, load_json

OBJECTIVES = ("F1_makespan", "F2_total_energy", "F3_total_risk")
AXIS_LABELS = ("Makespan (s)", "Total energy (J)", "Total risk")
ROLES = ("F1 min", "F2 min", "F3 min")


def result_front(result):
    solutions = result.get("solutions", [])
    if not solutions:
        raise ValueError("Result has no feasible saved solutions to plot")
    values = []
    for index, item in enumerate(solutions):
        if not item.get("_feasible", False):
            raise ValueError(f"Saved solution #{index} is not feasible")
        try:
            values.append([float(item[name]) for name in OBJECTIVES])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Solution #{index} has invalid objective values") from exc
    front = np.asarray(values)
    if not np.isfinite(front).all():
        raise ValueError("Objective values must be finite")
    if "pareto_front" in result:
        declared = np.asarray(result["pareto_front"], dtype=float)
        if declared.shape != front.shape or not np.allclose(declared, front, rtol=1e-10, atol=1e-7):
            raise ValueError("pareto_front and saved solutions do not match in order/value")
    return front


def select_solutions(front, mode="extremes", *, seed=0, index=None):
    """Return {zero_based_index: [roles]}; ties use first saved index."""
    selected = {}
    if mode == "index":
        if index is None or not 0 <= index < len(front):
            raise ValueError(f"--solution-index must be in [0, {len(front) - 1}]")
        return {index: ["Specified"]}
    if index is not None:
        raise ValueError("--solution-index requires --select index")
    if mode == "random":
        return {int(np.random.default_rng(seed).integers(len(front))): ["Random"]}
    objectives = range(3) if mode == "extremes" else (int(mode[1]) - 1,)
    for objective in objectives:
        chosen = int(np.argmin(front[:, objective]))
        selected.setdefault(chosen, []).append(ROLES[objective])
    return selected


def _reference_path(reference, result_path, option):
    if not reference:
        raise ValueError(f"Result lacks a recorded path; provide {option}")
    path = Path(reference).expanduser()
    candidates = [path] if path.is_absolute() else [result_path.parent / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(f"Recorded file does not exist: {reference}; provide {option}")


def load_context(result, result_path, instance_path=None, environment_path=None):
    provenance = result.get("provenance", {})
    path = (
        Path(instance_path).expanduser().resolve()
        if instance_path
        else _reference_path(provenance.get("instance"), result_path, "--instance")
    )
    instance = load_json(path)
    if environment_path is not None or instance.get("environment_ref") or instance.get("city_map"):
        city, env_path = load_environment(instance, path, environment_path)
    else:
        env_path = _reference_path(provenance.get("environment"), result_path, "--environment")
        city = load_json(env_path)
    return instance, city, path, env_path


@dataclass
class Scene:
    instance: dict
    city: dict
    height_margin: float = 2.0
    exclude_boundary_buildings: bool = True

    def __post_init__(self):
        self.terrain = _prepare_terrain_grid(self.city)
        layers = self.city.get("air_layers", {})
        self.heights = {
            name: float(layers.get(name, {}).get("z", default))
            for name, default in (("low", 30), ("high", 50))
        }
        if not np.isfinite(list(self.heights.values())).all() or min(self.heights.values()) < 0:
            raise ValueError("Invalid air-layer heights")
        record = self.city["map_meta"]["bounds_local"]
        self.bounds = np.array(
            [record[k] for k in ("min_x", "max_x", "min_y", "max_y")], dtype=float
        )
        if not np.isfinite(self.bounds).all() or np.any(self.bounds[[1, 3]] <= self.bounds[[0, 2]]):
            raise ValueError("Invalid map bounds")
        self.tasks = {
            int(task["Tid"]): np.asarray(task["Tp"], dtype=float) for task in self.instance["tasks"]
        }
        self.sp = np.asarray(self.instance["Sp"], dtype=float)
        self.uids = sorted(int(uav["Uid"]) for uav in self.instance["UAV"])
        palette = plt.get_cmap("tab10" if len(self.uids) <= 10 else "tab20")
        self.colors = {uid: palette(i % palette.N) for i, uid in enumerate(self.uids)}

    def ground(self, xy):
        xy = np.asarray(xy, dtype=float)
        return self.terrain.sample(xy) if self.terrain is not None else np.zeros(len(xy))

    def lift(self, path, layer):
        """Reconstruct cruise z = DEM + fixed AGL, with separate ground endpoints."""
        step = min(5.0, float(self.terrain.spacing.min())) if self.terrain is not None else 5.0
        dense = _sample_path(path, step, self.terrain)
        ground = self.ground(dense)
        cruise = np.column_stack((dense, ground + self.heights[layer]))
        takeoff = np.array([[*dense[0], ground[0]], cruise[0]])
        landing = np.array([cruise[-1], [*dense[-1], ground[-1]]])
        return cruise, takeoff, landing

    def routes(self, saved):
        routes = {}
        for key, segments in saved["solution"]["uav_paths"].items():
            uid = int(key)
            if uid not in self.colors or uid in routes:
                raise ValueError(f"Unknown/duplicate UAV ID {uid}; check --instance")
            routes[uid] = []
            previous = "Sp"
            for index, segment in enumerate(segments):
                path = np.asarray(segment["path"], dtype=float)
                layer = segment["layer"]
                if (
                    path.ndim != 2
                    or path.shape[1] != 2
                    or not len(path)
                    or not np.isfinite(path).all()
                    or layer not in self.heights
                ):
                    raise ValueError(f"Invalid path or layer for UAV {uid}")
                source, target = segment["Start"], segment["End"]
                target = "Sp" if target == "Sp" else int(target)
                if source != "Sp":
                    source = int(source)
                if (
                    source != previous
                    or (target != "Sp" and target not in self.tasks)
                    or (target == "Sp" and index != len(segments) - 1)
                    or (source != "Sp" and source not in self.tasks)
                ):
                    raise ValueError(f"Invalid route sequence for UAV {uid}; check --instance")
                start = self.sp if source == "Sp" else self.tasks[source]
                if not np.allclose(path[0], start, rtol=0, atol=1e-6) or not np.allclose(
                    path[-1], self.sp if target == "Sp" else self.tasks[target], rtol=0, atol=1e-6
                ):
                    raise ValueError(f"Path endpoints disagree with instance for UAV {uid}")
                if not (target == "Sp" and np.all(path == self.sp)):
                    routes[uid].append((layer, path))
                previous = target
        if not any(routes.values()):
            raise ValueError("Selected solution has no saved UAV paths")
        return dict(sorted(routes.items()))


def _save(figure, path, dpi):
    figure.savefig(path, dpi=dpi, facecolor="white")
    plt.close(figure)


def plot_front(front, selected, output, *, title, dpi):
    fig = plt.figure(figsize=(13, 10), layout="constrained")
    axes = [fig.add_subplot(2, 2, i + 1) for i in range(3)]
    axis3d = fig.add_subplot(2, 2, 4, projection="3d")
    pairs = ((0, 1), (0, 2), (1, 2))
    markers, colors = ("*", "D", "s"), ("#d62728", "#2ca02c", "#9467bd")
    for axis, (x, y) in zip(axes, pairs):
        axis.scatter(front[:, x], front[:, y], s=20, c="#4682b4", alpha=0.65)
        axis.set(xlabel=AXIS_LABELS[x], ylabel=AXIS_LABELS[y])
        axis.grid(alpha=0.18)
    axis3d.scatter(*front.T, s=16, c="#4682b4", alpha=0.45, depthshade=False)
    handles = [
        Line2D(
            [],
            [],
            color="#4682b4",
            marker="o",
            linestyle="none",
            label=f"Saved nondominated solutions (n={len(front)})",
        )
    ]
    for offset, (index, roles) in enumerate(selected.items()):
        color, marker = colors[offset % 3], markers[offset % 3]
        label = f"#{index}: {' / '.join(roles)}"
        for axis, (x, y) in zip(axes, pairs):
            axis.scatter(
                front[index, x],
                front[index, y],
                s=135,
                marker=marker,
                c=color,
                edgecolors="white",
                linewidths=0.7,
                zorder=5,
            )
            right = front[index, x] > (front[:, x].min() + front[:, x].max()) / 2
            top = front[index, y] > front[:, y].min() + 0.8 * np.ptp(front[:, y])
            axis.annotate(
                f"#{index}",
                front[index, [x, y]],
                xytext=(-6 if right else 5, -11 if top else 6),
                ha="right" if right else "left",
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
        axis3d.scatter(
            *front[index],
            s=100,
            marker=marker,
            c=color,
            edgecolors="white",
            linewidths=0.6,
            depthshade=False,
        )
        handles.append(
            Line2D([], [], color=color, marker=marker, linestyle="none", markersize=9, label=label)
        )
    axis3d.set(xlabel=AXIS_LABELS[0], ylabel=AXIS_LABELS[1], zlabel=AXIS_LABELS[2])
    axis3d.tick_params(labelsize=8)
    fig.suptitle(title + " | Pareto front\nThree pairwise projections and objective-space 3D")
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=9)
    _save(fig, output, dpi)


def _water(feature):
    return feature.get("feature_type") == "water" or feature.get("building_type") == "water"


def _background_2d(axis, scene, layer, buildings):
    if scene.terrain is not None:
        terrain = scene.terrain
        stride = max(1, int(max(terrain.values.shape) / 300))
        axis.imshow(
            terrain.values[::stride, ::stride],
            origin="lower",
            cmap="Greys",
            extent=(
                terrain.bounds[0, 0],
                terrain.bounds[1, 0],
                terrain.bounds[0, 1],
                terrain.bounds[1, 1],
            ),
            alpha=0.15,
            zorder=0,
        )
    features = scene.city.get("building_features", [])
    water = [compound_patch(f) for f in features if _water(f) and len(f.get("polygon", [])) >= 3]
    if water:
        axis.add_collection(PatchCollection(water, fc="#add8e6", ec="none", alpha=0.7, zorder=1))
    if buildings:
        patches, colors = [], []
        bounds = scene.bounds.reshape(2, 2).T
        for feature in features:
            if _water(feature) or len(feature.get("polygon", [])) < 3:
                continue
            bottom, top = float(feature.get("min_height", 0)), float(feature.get("height", 0))
            obstructs = (
                top >= scene.heights[layer] - scene.height_margin
                and bottom <= scene.heights[layer] + scene.height_margin
                and not (
                    scene.exclude_boundary_buildings
                    and _boundary_building(feature["polygon"], bounds)
                )
            )
            patches.append(compound_patch(feature))
            colors.append("#9ba3ad" if obstructs else "#e3e6e9")
        axis.add_collection(
            PatchCollection(patches, fc=colors, ec="#939aa3", linewidths=0.12, alpha=0.65, zorder=2)
        )
    if layer == "low":
        roads = [r["geometry"] for r in scene.city.get("road_segments", [])]
        if roads:
            axis.add_collection(
                LineCollection(roads, colors="#99b5bd", linewidths=0.45, alpha=0.7, zorder=3)
            )


def _direction_arrow(axis, path, color):
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if not len(lengths) or lengths.sum() <= 1e-9:
        return
    distance = np.r_[0, lengths.cumsum()]
    xy = np.column_stack(
        [np.interp(np.array([0.53, 0.65]) * distance[-1], distance, path[:, j]) for j in range(2)]
    )
    axis.annotate(
        "",
        xy=xy[1],
        xytext=xy[0],
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.1, "mutation_scale": 9},
        zorder=6,
    )


def _legend(scene, routes):
    return [Line2D([], [], color=scene.colors[uid], lw=2, label=f"UAV {uid}") for uid in routes] + [
        Line2D([], [], marker="o", color="none", mfc="#f39b21", mec="white", label="Task"),
        Line2D([], [], marker="*", color="none", mfc="#15803d", markersize=11, label="Sp"),
    ]


def plot_routes_2d(scene, routes, output, *, title, dpi, task_labels="auto", buildings=True):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.8), layout="constrained")
    tasks = np.array(list(scene.tasks.values()))
    labels = task_labels == "all" or (task_labels == "auto" and len(tasks) <= 40)
    for axis, layer in zip(axes, ("low", "high")):
        _background_2d(axis, scene, layer, buildings)
        count = 0
        for uid, segments in routes.items():
            for flight_layer, path in segments:
                if flight_layer != layer:
                    continue
                count += 1
                axis.plot(
                    *path.T,
                    color=scene.colors[uid],
                    lw=1.8,
                    ls="-" if layer == "low" else "--",
                    alpha=0.9,
                    zorder=5,
                )
                _direction_arrow(axis, path, scene.colors[uid])
        axis.scatter(*tasks.T, s=28, c="#f39b21", edgecolors="white", linewidths=0.5, zorder=7)
        if labels:
            for tid, point in scene.tasks.items():
                axis.annotate(
                    str(tid),
                    point,
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color="#573500",
                    zorder=8,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.65, "pad": 0.2},
                )
        axis.scatter(*scene.sp, s=150, marker="*", c="#15803d", edgecolors="white", zorder=9)
        axis.set(
            xlim=scene.bounds[:2],
            ylim=scene.bounds[2:],
            xlabel="Local x (m)",
            ylabel="Local y (m)",
            title=f"{layer.capitalize()} airspace | {scene.heights[layer]:g} m AGL | {count} flights",
        )
        axis.set_aspect("equal", adjustable="box")
        if not count:
            axis.text(
                0.5,
                0.96,
                "No flights in this layer",
                transform=axis.transAxes,
                ha="center",
                va="top",
                bbox={"fc": "white", "ec": "none", "alpha": 0.85},
            )
    handles = _legend(scene, routes)
    if buildings:
        handles += [
            Patch(fc="#9ba3ad", label="Building obstacle"),
            Patch(fc="#e3e6e9", label="Other building footprint"),
        ]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(6, len(handles)), fontsize=9)
    fig.suptitle(title)
    _save(fig, output, dpi)


def _building_faces(scene):
    """Context geometry: flat building base anchored to representative-point DEM."""
    walls, roofs, tops = [], [], []
    for feature in scene.city.get("building_features", []):
        if _water(feature) or len(feature.get("polygon", [])) < 3:
            continue
        geometry = Polygon(feature["polygon"], feature.get("holes", []))
        if not geometry.is_valid:
            geometry = shapely.make_valid(geometry)
        polygons = (
            [geometry]
            if geometry.geom_type == "Polygon"
            else [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]
        )
        for polygon in polygons:
            if polygon.is_empty:
                continue
            anchor = polygon.representative_point()
            point = np.array([[anchor.x, anchor.y]])
            if scene.terrain is not None:
                # A partially outside building is only context; anchor its base
                # to the nearest DEM boundary sample. Flight samples never clip.
                point = np.clip(point, scene.terrain.bounds[0], scene.terrain.bounds[1])
            ground = float(scene.ground(point)[0])
            bottom = ground + float(feature.get("min_height", 0))
            top = ground + float(feature.get("height", 0))
            if top <= bottom:
                continue
            tops.append(top)
            for ring in (polygon.exterior, *polygon.interiors):
                points = np.asarray(ring.coords)
                for a, b in zip(points[:-1], points[1:]):
                    walls.append([[*a, bottom], [*b, bottom], [*b, top], [*a, top]])
            for triangle in triangulate(polygon):
                if polygon.covers(triangle):
                    roofs.append([[*p, top] for p in list(triangle.exterior.coords)[:3]])
    return walls, roofs, tops


def plot_routes_3d(
    scene,
    routes,
    output,
    *,
    title,
    dpi,
    task_labels="auto",
    buildings=True,
    elevation=32,
    azimuth=-58,
    vertical_exaggeration=2,
):
    fig = plt.figure(figsize=(13, 10), layout="constrained")
    axis = fig.add_subplot(projection="3d", computed_zorder=False)
    if scene.terrain is not None:
        terrain = scene.terrain
        row = np.unique(
            np.r_[
                np.arange(0, terrain.values.shape[0], max(1, terrain.values.shape[0] // 100)),
                terrain.values.shape[0] - 1,
            ]
        )
        col = np.unique(
            np.r_[
                np.arange(0, terrain.values.shape[1], max(1, terrain.values.shape[1] // 100)),
                terrain.values.shape[1] - 1,
            ]
        )
        xx, yy = np.meshgrid(
            terrain.origin[0] + col * terrain.spacing[0],
            terrain.origin[1] + row * terrain.spacing[1],
        )
        axis.plot_surface(
            xx,
            yy,
            terrain.values[np.ix_(row, col)],
            cmap="terrain",
            alpha=0.3,
            linewidth=0,
            rcount=len(row),
            ccount=len(col),
            zorder=0,
        )
        z_min, z_max = float(terrain.values.min()), float(terrain.values.max())
    else:
        xx, yy = np.meshgrid(scene.bounds[:2], scene.bounds[2:])
        axis.plot_surface(xx, yy, np.zeros_like(xx), color="#e8ecee", alpha=0.2, zorder=0)
        z_min = z_max = 0.0
    if buildings:
        walls, roofs, tops = _building_faces(scene)
        for faces, color in ((walls, "#9aa8b5"), (roofs, "#bcc6cf")):
            if faces:
                axis.add_collection3d(
                    Poly3DCollection(
                        faces, facecolors=color, edgecolors="none", alpha=0.12, zorder=1
                    )
                )
        z_max = max(z_max, max(tops, default=z_max))
    for uid, segments in routes.items():
        for layer, path in segments:
            cruise, takeoff, landing = scene.lift(path, layer)
            axis.plot(
                *cruise.T,
                color=scene.colors[uid],
                lw=1.9,
                ls="-" if layer == "low" else "--",
                alpha=0.95,
                zorder=4,
            )
            for vertical in (takeoff, landing):
                axis.plot(*vertical.T, color=scene.colors[uid], lw=0.8, ls=":", alpha=0.6, zorder=3)
            z_max = max(z_max, float(cruise[:, 2].max()))
    tasks = np.array(list(scene.tasks.values()))
    ground = scene.ground(tasks)
    axis.scatter(
        *tasks.T,
        ground,
        s=22,
        c="#f39b21",
        edgecolors="white",
        linewidths=0.4,
        depthshade=False,
        zorder=6,
    )
    if task_labels == "all" or (task_labels == "auto" and len(tasks) <= 40):
        for (tid, point), z in zip(scene.tasks.items(), ground):
            axis.text(*point, z + 1, str(tid), fontsize=7, color="#573500", zorder=7)
    axis.scatter(
        *scene.sp,
        scene.ground(scene.sp[None])[0],
        s=130,
        marker="*",
        c="#15803d",
        edgecolors="white",
        depthshade=False,
        zorder=8,
    )
    span_z = max(z_max - z_min, 1.0)
    axis.set(
        xlim=scene.bounds[:2],
        ylim=scene.bounds[2:],
        zlim=(z_min, z_max + 0.04 * span_z),
        xlabel="Local x (m)",
        ylabel="Local y (m)",
        zlabel=(
            "Elevation (m; DEM datum)" if scene.terrain is not None else "Height above ground (m)"
        ),
    )
    axis.set_box_aspect(
        (np.diff(scene.bounds[:2])[0], np.diff(scene.bounds[2:])[0], span_z * vertical_exaggeration)
    )
    axis.view_init(elev=elevation, azim=azimuth)
    axis.tick_params(labelsize=8)
    fig.suptitle(
        title + f"\nCruise: ground + AGL | vertical exaggeration x{vertical_exaggeration:g}"
    )
    handles = _legend(scene, routes) + [
        Line2D([], [], c="#555", ls="-", label=f"Low: {scene.heights['low']:g} m AGL"),
        Line2D([], [], c="#555", ls="--", label=f"High: {scene.heights['high']:g} m AGL"),
        Line2D([], [], c="#555", ls=":", label="Takeoff / landing"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(6, len(handles)), fontsize=9)
    _save(fig, output, dpi)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("result", type=Path, help="JSON written by baseline")
    parser.add_argument(
        "--output-dir", type=Path, help="Default: <result_stem>_plots beside result"
    )
    parser.add_argument("--instance", type=Path, help="Override recorded instance path")
    parser.add_argument("--environment", type=Path, help="Override environment path")
    parser.add_argument(
        "--select", choices=("extremes", "random", "f1", "f2", "f3", "index"), default="extremes"
    )
    parser.add_argument(
        "--solution-index", type=int, help="Zero-based saved solutions index; use --select index"
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for random solution selection")
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=("front", "routes2d", "routes3d"),
        default=["front", "routes2d", "routes3d"],
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--task-labels", choices=("auto", "all", "none"), default="auto")
    parser.add_argument("--no-buildings", action="store_true")
    parser.add_argument("--elevation", type=float, default=32)
    parser.add_argument("--azimuth", type=float, default=-58)
    parser.add_argument("--vertical-exaggeration", type=float, default=2)
    args = parser.parse_args()
    try:
        if (
            args.dpi <= 0
            or args.seed < 0
            or not np.isfinite([args.elevation, args.azimuth, args.vertical_exaggeration]).all()
            or args.vertical_exaggeration <= 0
        ):
            raise ValueError(
                "Require positive dpi/exaggeration, nonnegative seed and finite camera angles"
            )
        result_path = args.result.expanduser().resolve()
        result = load_result(result_path, allow_legacy=True)
        front = result_front(result)
        selected = select_solutions(front, args.select, seed=args.seed, index=args.solution_index)
        scene, routes_by_index, instance_path, environment_path = None, {}, None, None
        if set(args.plots) & {"routes2d", "routes3d"}:
            instance, city, instance_path, environment_path = load_context(
                result, result_path, args.instance, args.environment
            )
            options = result.get("graph_options", {})
            scene = Scene(
                instance,
                city,
                options.get("height_margin_m", 2.0),
                options.get("exclude_boundary_buildings", "building_buffer_m" not in options),
            )
            routes_by_index = {
                index: scene.routes(result["solutions"][index]) for index in selected
            }
        directory = (
            (args.output_dir or result_path.with_name(result_path.stem + "_plots"))
            .expanduser()
            .resolve()
        )
        directory.mkdir(parents=True, exist_ok=True)
        outputs = []
        name = str(result.get("algorithm", result_path.stem))
        name += " | joint layers" if result.get("schema_version") else " | historical result"
        if "front" in args.plots:
            path = directory / "pareto_front.png"
            plot_front(front, selected, path, title=name, dpi=args.dpi)
            outputs.append(path.name)
        records = []
        for index, roles in selected.items():
            title = (
                f"{name} | solution #{index} | {' / '.join(roles)}\n"
                f"F1={front[index, 0]:.2f} s | F2={front[index, 1]:.4g} J | F3={front[index, 2]:.4g}"
            )
            files = []
            if "routes2d" in args.plots:
                path = directory / f"solution_{index:04d}_routes_2d.png"
                plot_routes_2d(
                    scene,
                    routes_by_index[index],
                    path,
                    title=title,
                    dpi=args.dpi,
                    task_labels=args.task_labels,
                    buildings=not args.no_buildings,
                )
                files.append(path.name)
            if "routes3d" in args.plots:
                path = directory / f"solution_{index:04d}_routes_3d.png"
                plot_routes_3d(
                    scene,
                    routes_by_index[index],
                    path,
                    title=title,
                    dpi=args.dpi,
                    task_labels=args.task_labels,
                    buildings=not args.no_buildings,
                    elevation=args.elevation,
                    azimuth=args.azimuth,
                    vertical_exaggeration=args.vertical_exaggeration,
                )
                files.append(path.name)
            records.append(
                {
                    "solution_index": index,
                    "roles": roles,
                    **dict(zip(OBJECTIVES, map(float, front[index]))),
                    "files": files,
                }
            )
            outputs.extend(files)
        manifest = {
            "source_result": str(result_path),
            "algorithm": name,
            "selection": args.select,
            "seed": args.seed,
            "index_base": 0,
            "instance": str(instance_path) if instance_path else None,
            "environment": str(environment_path) if environment_path else None,
            "selected_solutions": records,
            "plots": outputs,
            "air_layer_heights_agl_m": scene.heights if scene else None,
            "vertical_exaggeration": args.vertical_exaggeration,
        }
        (directory / "selected_solutions.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        )
        for record in records:
            print(f"Selected #{record['solution_index']}: {' / '.join(record['roles'])}")
        print(f"Saved {len(outputs)} plots and selected_solutions.json: {directory}")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
