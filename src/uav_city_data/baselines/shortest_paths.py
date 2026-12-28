"""Layer-specific A* routing shared by the task assignment algorithms.

The lower layer follows annotated polylines. The upper layer uses an eight-neighbour
grid with turn and radius constraints. A* minimizes horizontal distance on the graph.
Upper-layer smoothing tests a finite set of B-splines. A route is infeasible if
none passes the checks. The mission evaluator accounts for takeoff, landing,
energy and risk once per flight leg.

Example
    graphs = build_graphs(city_map, tasks, sp, position_metadata=metadata)
    route = astar_shortest_path(graphs.high, "Sp", "T1")
Inputs are loaded dictionaries. Coordinates and routes use float64 arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import heapq
from itertools import count
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring
from shapely.strtree import STRtree

from uav_city_data.core.muta_core import (
    EPS,
    _point,
    euclid,
    prepare_city_map,
)


@dataclass(frozen=True, slots=True)
class _Edge:
    target: int
    length: float
    geometry: np.ndarray | None = (
        None  # Upper edges are straight. Lower edges retain their full polylines.
    )


@dataclass(frozen=True)
class _Obstacles:
    tree: STRtree
    bounds: np.ndarray

    def free_points(self, points):
        free = np.all((points >= self.bounds[0] - 1e-6) & (points <= self.bounds[1] + 1e-6), axis=1)
        if len(points) and len(self.tree.geometries):
            hits = self.tree.query(shapely.points(points), predicate="intersects")
            free[hits[0]] = False
        return free

    def free_segments(self, starts, ends):
        free = self.free_points(starts) & self.free_points(ends)
        return self._check_segments(starts, ends, free)

    def _check_segments(self, starts, ends, free):
        """Test interiors after endpoint checks; free is the caller's scratch mask."""
        if len(self.tree.geometries):
            # Bound the size of each GEOS query on large networks.
            for offset in range(0, len(starts), 8192):
                indices = np.flatnonzero(free[offset : offset + 8192]) + offset
                if not indices.size:
                    continue
                segments = shapely.linestrings(np.stack((starts[indices], ends[indices]), axis=1))
                hits = self.tree.query(segments, predicate="intersects")
                free[indices[hits[0]]] = False
        return free

    def path_free(self, points):
        if not self.free_points(points).all():
            return False
        return bool(
            self._check_segments(
                points[:-1], points[1:], np.ones(len(points[:-1]), dtype=bool)
            ).all()
        )


@dataclass(frozen=True)
class LayerGraph:
    layer: str
    positions: np.ndarray
    adjacency: tuple[tuple[_Edge, ...], ...]
    labels: dict[str, int]
    obstacles: _Obstacles
    grid_step: float
    max_turn_deg: float = 45.0
    min_turn_radius_m: float = 10.0

    @cached_property
    def turn_edges(self):
        """Static legal outgoing edges per (current, previous), in adjacency order.

        Equal displacement vectors have exactly the same turn test. Use the
        original float64 predicate once per distinct pair, without rounding.
        No routes, endpoints' costs or search state are shared between runs.
        """
        positions = self.positions.tolist()
        decisions = {}
        turns = [{} for _ in positions]
        for previous, row in enumerate(self.adjacency):
            px, py = positions[previous]
            for incoming in row:
                current = incoming.target
                x, y = positions[current]
                dx, dy = x - px, y - py
                allowed = []
                for edge in self.adjacency[current]:
                    tx, ty = positions[edge.target]
                    key = dx, dy, tx - x, ty - y
                    ok = decisions.get(key)
                    if ok is None:
                        ok = decisions[key] = _turn_allowed(
                            self.positions, previous, current, edge.target, self.max_turn_deg
                        )
                    if ok:
                        allowed.append(edge)
                turns[current][previous] = tuple(allowed)
        return tuple(turns)


@dataclass(frozen=True)
class PlanningGraphs:
    low: LayerGraph
    high: LayerGraph
    environment: object  # Shared NumPy environment returned by prepare_city_map.


@dataclass(frozen=True)
class _Road:
    start: str
    end: str
    line: LineString


def _polyline_length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _clean_points(points):
    if len(points) < 2:
        return points
    return points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > EPS]]


def _boundary_building(footprint, bounds):
    """Use the editor's outer-ring vertex test for potentially clipped buildings."""
    bounds = np.asarray(bounds, dtype=np.float64)
    tolerance = max(0.02, float(np.max(bounds[1] - bounds[0])) * 1e-7)
    return bool(np.any(np.abs(np.asarray(footprint)[:, None, :] - bounds) <= tolerance))


def _build_obstacles(
    city, layer_height, bounds, buffer_m, height_margin_m, *, exclude_boundary_buildings=True
):
    polygons = []
    for feature in city.get("building_features", []):
        if feature.get("feature_type") == "water" or feature.get("building_type") == "water":
            continue
        bottom, top = float(feature.get("min_height", 0.0)), float(feature["height"])
        if not math.isfinite(bottom) or not math.isfinite(top) or top < bottom:
            raise ValueError("Invalid building height interval")
        # Closed height intervals allow flight beneath elevated structures when clear.
        if top < layer_height - height_margin_m or bottom > layer_height + height_margin_m:
            continue
        if exclude_boundary_buildings and _boundary_building(feature["polygon"], bounds):
            continue
        polygon = Polygon(
            np.asarray(feature["polygon"], dtype=np.float64),
            [np.asarray(ring, dtype=np.float64) for ring in feature.get("holes", [])],
        )
        if not polygon.is_valid:
            polygon = shapely.make_valid(polygon)
        if polygon.is_empty or polygon.area <= 0:
            continue
        polygon = polygon.buffer(buffer_m, quad_segs=16) if buffer_m else polygon
        if not polygon.is_empty:
            polygons.append(polygon)
    return _Obstacles(STRtree(polygons), bounds)


def _read_roads(city, labels, positions):
    roads = {}
    for record in city.get("road_segments", []):
        road_id = str(record["id"])
        start, end = str(record["start_intersection_id"]), str(record["end_intersection_id"])
        if road_id in roads or start not in labels or end not in labels:
            raise ValueError(f"Duplicate road or unknown endpoint: {road_id}")
        geometry = np.asarray(record["geometry"], dtype=np.float64)
        if (
            geometry.ndim != 2
            or geometry.shape[1] != 2
            or len(geometry) < 2
            or not np.isfinite(geometry).all()
        ):
            raise ValueError(f"Invalid road geometry: {road_id}")
        geometry = _clean_points(geometry)
        if (
            len(geometry) < 2
            or not np.allclose(geometry[0], positions[labels[start]], rtol=0, atol=1e-6)
            or not np.allclose(geometry[-1], positions[labels[end]], rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Road geometry does not match endpoints: {road_id}")
        roads[road_id] = _Road(start, end, LineString(geometry))
    return roads


def _road_location(point, roads, metadata):
    """Use the stored corridor ID and arc fraction. Never bridge an off-network gap."""
    if metadata and "road_id" in metadata:
        road_id = str(metadata["road_id"])
        if road_id not in roads:
            return None
        road = roads[road_id]
        fraction = float(metadata["road_fraction"])
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("road_fraction must be in [0, 1]")
        distance = fraction * road.line.length
        projected = road.line.interpolate(distance)
    else:
        if not roads:
            return None
        query = Point(point)
        road_id = min(roads, key=lambda key: roads[key].line.distance(query))
        road = roads[road_id]
        distance = road.line.project(query)
        projected = road.line.interpolate(distance)
    if euclid(point, (projected.x, projected.y)) > 1e-6:
        return None
    return road_id, distance


def _build_low_layer_graph(city, special_points, metadata, obstacles):
    positions, labels = [], {}
    for record in city.get("intersection_nodes", []):
        label = str(record["id"])
        if label in labels or label in special_points:
            raise ValueError(f"Duplicate/reserved road-node ID: {label}")
        labels[label] = len(positions)
        positions.append(_point((record["x"], record["y"]), label))
    roads = _read_roads(city, labels, positions)
    insertions = {}
    for label, point in special_points.items():
        located = _road_location(point, roads, metadata.get(label))
        if located is not None:
            road_id, distance = located
            insertions.setdefault(road_id, []).append((distance, label, point))
        else:
            labels[label] = len(positions)
            positions.append(point)  # An isolated lower-layer point may still be reachable above.
    pieces = []
    for road_id, road in roads.items():
        chain = [(0.0, labels[road.start])]
        for distance, label, point in sorted(insertions.get(road_id, []), key=lambda item: item[0]):
            if distance <= 1e-6:
                labels[label] = labels[road.start]
            elif road.line.length - distance <= 1e-6:
                labels[label] = labels[road.end]
            elif abs(distance - chain[-1][0]) <= 1e-6:
                labels[label] = chain[-1][1]
            else:
                labels[label] = len(positions)
                positions.append(point)
                chain.append((distance, labels[label]))
        chain.append((road.line.length, labels[road.end]))
        for (first, source), (last, target) in zip(chain, chain[1:]):
            geometry = np.array(substring(road.line, first, last).coords, dtype=np.float64)
            geometry[0], geometry[-1] = positions[source], positions[target]
            if obstacles.path_free(geometry):
                pieces.append((source, target, _polyline_length(geometry), geometry))
    adjacency = [[] for _ in positions]
    for source, target, length, geometry in pieces:
        adjacency[source].append(_Edge(target, length, geometry))
        adjacency[target].append(_Edge(source, length, geometry[::-1]))
    coordinates = np.vstack(positions) if positions else np.empty((0, 2), dtype=np.float64)
    return LayerGraph(
        "low", coordinates, tuple(tuple(edges) for edges in adjacency), labels, obstacles, 0.0
    )


def _build_high_layer_graph(special_points, obstacles, grid_step, max_turn_deg, min_radius):
    bounds = obstacles.bounds
    xs = np.arange(bounds[0, 0], bounds[1, 0] + EPS, grid_step)
    ys = np.arange(bounds[0, 1], bounds[1, 1] + EPS, grid_step)
    xx, yy = np.meshgrid(xs, ys)
    coordinates = np.column_stack((xx.ravel(), yy.ravel()))
    free = obstacles.free_points(coordinates)
    grid_ids = np.full((len(ys), len(xs)), -1, dtype=np.intp)
    grid_ids.ravel()[free] = np.arange(int(free.sum()))
    grid_positions = coordinates[free]
    positions = list(grid_positions)
    labels = {}
    aliases = {tuple(np.round(point, 8)): index for index, point in enumerate(positions)}
    for label, point in special_points.items():
        key = tuple(np.round(point, 8))
        if key not in aliases:
            aliases[key] = len(positions)
            positions.append(point)
        labels[label] = aliases[key]
    coordinates = np.vstack(positions) if positions else np.empty((0, 2), dtype=np.float64)
    adjacency = [[] for _ in positions]

    def connect_pairs(sources, targets):
        valid = obstacles.free_segments(coordinates[sources], coordinates[targets])
        for source, target in zip(sources[valid], targets[valid]):
            length = euclid(coordinates[source], coordinates[target])
            if source == target or any(edge.target == target for edge in adjacency[source]):
                continue
            adjacency[source].append(_Edge(int(target), length))
            adjacency[target].append(_Edge(int(source), length))

    # Test each undirected segment once, including diagonal crossings.
    rows, columns = grid_ids.shape
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        x0, x1 = max(0, -dx), min(columns, columns - dx)
        y0, y1 = max(0, -dy), min(rows, rows - dy)
        sources = grid_ids[y0:y1, x0:x1].ravel()
        targets = grid_ids[y0 + dy : y1 + dy, x0 + dx : x1 + dx].ravel()
        valid = (sources >= 0) & (targets >= 0)
        connect_pairs(sources[valid], targets[valid])
    radius = math.sqrt(2) * grid_step + EPS
    special_ids = np.unique(np.fromiter(labels.values(), dtype=np.intp))
    for source in special_ids:
        point = coordinates[source]
        ix, iy = np.floor((point - bounds[0]) / grid_step).astype(np.intp)
        candidates = grid_ids[
            max(0, iy - 1) : min(rows, iy + 3), max(0, ix - 1) : min(columns, ix + 3)
        ].ravel()
        candidates = np.unique(np.concatenate((candidates[candidates >= 0], special_ids)))
        distances = np.linalg.norm(coordinates[candidates] - point, axis=1)
        candidates = candidates[(distances <= radius) & (candidates != source)]
        connect_pairs(np.full(candidates.size, source, dtype=np.intp), candidates)
    return LayerGraph(
        "high",
        coordinates,
        tuple(tuple(edges) for edges in adjacency),
        labels,
        obstacles,
        grid_step,
        max_turn_deg,
        min_radius,
    )


def build_graphs(
    city_map,
    tasks,
    sp,
    *,
    position_metadata=None,
    grid_step=10.0,
    building_buffer_m=1.0,
    low_building_buffer_m=0.0,
    exclude_boundary_buildings=True,
    height_margin_m=2.0,
    max_turn_deg=45.0,
    min_turn_radius_m=10.0,
):
    """Build both routing graphs from tasks indexed by ID and the common start.

    Use Sp and T{id} for position metadata. Stay inside map_meta.bounds_local.
    low_building_buffer_m applies to corridors and building_buffer_m to the grid.
    Both layers use closed height intervals and exclude clipped buildings by default.
    """
    parameters = np.array(
        [
            grid_step,
            building_buffer_m,
            low_building_buffer_m,
            height_margin_m,
            max_turn_deg,
            min_turn_radius_m,
        ],
        dtype=np.float64,
    )
    if (
        not np.isfinite(parameters).all()
        or grid_step <= 0
        or building_buffer_m < 0
        or low_building_buffer_m < 0
        or height_margin_m < 0
        or not isinstance(exclude_boundary_buildings, bool)
        or not 0 < max_turn_deg <= 180
        or min_turn_radius_m < 0
    ):
        raise ValueError("Invalid graph parameters")
    record = city_map["map_meta"]["bounds_local"]
    bounds = np.array(
        [[record["min_x"], record["min_y"]], [record["max_x"], record["max_y"]]], dtype=np.float64
    )
    if not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("Invalid map bounds")
    environment = prepare_city_map(city_map)
    special_points = {"Sp": _point(sp, "Sp")}
    special_points.update({f"T{tid}": task.Tp for tid, task in tasks.items()})
    if any(
        np.any(point < bounds[0] - 1e-6) or np.any(point > bounds[1] + 1e-6)
        for point in special_points.values()
    ):
        raise ValueError("Start/task point lies outside map bounds")
    buffers = {"low": low_building_buffer_m, "high": building_buffer_m}
    obstacles = {
        layer: _build_obstacles(
            city_map,
            environment.layer_heights[layer],
            bounds,
            buffer,
            height_margin_m,
            exclude_boundary_buildings=exclude_boundary_buildings,
        )
        for layer, buffer in buffers.items()
    }
    low = _build_low_layer_graph(
        city_map, special_points, position_metadata or {}, obstacles["low"]
    )
    high = _build_high_layer_graph(
        special_points,
        obstacles["high"],
        float(grid_step),
        float(max_turn_deg),
        float(min_turn_radius_m),
    )
    # Static turn restrictions are part of graph preparation, not the route cache.
    _ = high.turn_edges
    environment.spatial.bind_graphs(
        low, high.obstacles, special_points, position_metadata or {},
        height_margin_m, exclude_boundary_buildings,
    )
    return PlanningGraphs(low, high, environment)


def _turn_allowed(positions, previous, current, target, max_turn_deg):
    if previous < 0:
        return True
    first = positions[current] - positions[previous]
    second = positions[target] - positions[current]
    product = np.linalg.norm(first) * np.linalg.norm(second)
    return bool(
        product <= EPS
        or np.dot(first, second) / product >= math.cos(math.radians(max_turn_deg)) - EPS
    )


def _astar(graph, start, goal, *, heuristic_cache=None):
    """Track the incoming edge for turn checks. Euclidean distance bounds the cost below."""
    if start not in graph.labels or goal not in graph.labels:
        raise KeyError("Unknown start/goal label")
    source, target = graph.labels[start], graph.labels[goal]
    if not graph.obstacles.free_points(graph.positions[[source, target]]).all():
        return None
    turns = graph.turn_edges if graph.layer == "high" else None
    # Keep the scalar euclid calculation: vectorized norms can differ by one
    # ULP and change heap ties. A solver owns this cache for one layer only.
    estimates = heuristic_cache.get(target) if heuristic_cache is not None else None
    if estimates is None:
        estimates = [None] * len(graph.positions)
        if heuristic_cache is not None:
            heuristic_cache[target] = estimates
    if estimates[source] is None:
        estimates[source] = euclid(graph.positions[source], graph.positions[target])
    initial = (-1, source)
    best = {initial: 0.0}
    parents = {}
    serial = count()
    queue = [(estimates[source], 0.0, next(serial), initial)]
    goal_state = None
    while queue:
        _, distance, _, state = heapq.heappop(queue)
        if distance > best[state] + EPS:
            continue
        previous, current = state
        if current == target:
            goal_state = state
            break
        outgoing = (
            graph.adjacency[current] if turns is None or previous < 0 else turns[current][previous]
        )
        for edge in outgoing:
            next_state = (current if turns is not None else -1, edge.target)
            candidate = distance + edge.length
            if candidate >= best.get(next_state, math.inf) - EPS:
                continue
            best[next_state] = candidate
            parents[next_state] = (state, edge)
            heuristic = estimates[edge.target]
            if heuristic is None:
                heuristic = estimates[edge.target] = euclid(
                    graph.positions[edge.target], graph.positions[target]
                )
            heapq.heappush(queue, (candidate + heuristic, candidate, next(serial), next_state))
    if goal_state is None:
        return None
    edges, state = [], goal_state
    while state != initial:
        preceding, edge = parents[state]
        edges.append((preceding[1], edge))
        state = preceding
    edges.reverse()
    blocks = [graph.positions[source : source + 1]]
    nodes = [source]
    for current, edge in edges:
        geometry = (
            edge.geometry if edge.geometry is not None else graph.positions[[current, edge.target]]
        )
        blocks.append(geometry[1:])
        nodes.append(edge.target)
    return {
        "path": _clean_points(np.concatenate(blocks)),
        "node_path": np.asarray(nodes, dtype=np.intp),
        "graph_length": best[goal_state],
    }


def _turn_angles_ok(points, max_turn_deg):
    directions = np.diff(points, axis=0)
    if len(directions) < 2:
        return True
    lengths = np.linalg.norm(directions, axis=1)
    products = lengths[:-1] * lengths[1:]
    cosines = np.ones_like(products)
    np.divide(
        np.sum(directions[:-1] * directions[1:], axis=1),
        products,
        out=cosines,
        where=products > EPS,
    )
    return bool(np.all(cosines >= math.cos(math.radians(max_turn_deg)) - EPS))


def _path_curvatures(points):
    if len(points) < 3:
        return np.empty(0, dtype=np.float64)
    first, second = np.diff(points, axis=0)[:-1], np.diff(points, axis=0)[1:]
    product = (
        np.linalg.norm(first, axis=1)
        * np.linalg.norm(second, axis=1)
        * np.linalg.norm(points[2:] - points[:-2], axis=1)
    )
    numerator = 2 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    curvature = np.zeros_like(numerator)
    np.divide(numerator, product, out=curvature, where=product > EPS)
    return curvature


def _curvature_radius_ok(points, min_radius):
    return bool(min_radius <= EPS or np.all(_path_curvatures(points) <= 1 / min_radius + EPS))


def _curvature_change_rate(points):
    curvature = _path_curvatures(points)
    if len(curvature) < 2:
        return 0.0
    spacing = np.linalg.norm(np.diff(points, axis=0), axis=1)[1:-1]
    return float(np.mean((np.diff(curvature) / np.maximum(spacing, EPS)) ** 2))


def _shortcut_high_path(points, graph):
    points = points.copy()
    index = 0
    while index + 2 < len(points):
        # Preserve longest-first order. Batch the collision queries only,
        # keeping the common direct-to-goal case cheap.
        stop = len(points)
        while stop > index + 2:
            first = max(index + 2, stop - (1 if stop == len(points) else 32))
            ends = points[first:stop]
            valid = graph.obstacles.free_segments(np.broadcast_to(points[index], ends.shape), ends)
            for offset in np.flatnonzero(valid)[::-1]:
                candidate = np.concatenate((points[: index + 1], points[first + offset :]))
                if _turn_angles_ok(candidate, graph.max_turn_deg):
                    points = candidate
                    break
            else:
                stop = first
                continue
            break
        index += 1
    return points


def _bspline_smooth_points(points, sample_step):
    if len(points) < 3:
        return points.copy()
    if len(points) == 3:
        samples = max(2, math.ceil(_polyline_length(points) / sample_step))
        t = np.linspace(0.0, 1.0, samples + 1)
        basis = np.column_stack(((1 - t) ** 2, 2 * t * (1 - t), t**2))
        return _clean_points(basis @ points)
    controls = np.vstack((points[0], points[0], points, points[-1], points[-1]))
    blocks = [points[:1]]
    bases = {}
    for index in range(len(controls) - 3):
        samples = max(2, math.ceil(euclid(controls[index + 1], controls[index + 2]) / sample_step))
        basis = bases.get(samples)
        if basis is None:
            t = np.arange(1, samples + 1, dtype=np.float64) / samples
            basis = bases[samples] = (
                np.column_stack(
                    ((1 - t) ** 3, 4 - 6 * t * t + 3 * t**3, 1 + 3 * t + 3 * t * t - 3 * t**3, t**3)
                )
                / 6
            )
        blocks.append(basis @ controls[index : index + 4])
    result = _clean_points(np.concatenate(blocks))
    result[0], result[-1] = points[0], points[-1]
    return result


def _smooth_high_path(points, graph):
    controls = _shortcut_high_path(points, graph)
    sample_step = min(graph.grid_step / 2, 1.0)
    feasible = []
    for _ in range(5):
        candidate = _bspline_smooth_points(controls, sample_step)
        if (
            graph.obstacles.path_free(candidate)
            and _turn_angles_ok(candidate, graph.max_turn_deg)
            and _curvature_radius_ok(candidate, graph.min_turn_radius_m)
        ):
            feasible.append(
                (_polyline_length(candidate), _curvature_change_rate(candidate), candidate)
            )
        if len(controls) < 3:
            break
        dense = np.empty((2 * len(controls) - 1, 2), dtype=np.float64)
        dense[::2] = controls
        dense[1::2] = (controls[:-1] + controls[1:]) * 0.5
        controls = dense
    if not feasible:
        return None
    return min(feasible, key=lambda item: (item[0], item[1]))[2]


def astar_shortest_path(graph, start, goal, *, _heuristic_cache=None):
    """Route between Sp, T{id} or junction labels. Return None if unreachable.

    Upper routes must pass collision, turn, radius and smoothing checks.
    length measures the final horizontal path and graph_length the discrete path.
    """
    route = _astar(graph, str(start), str(goal), heuristic_cache=_heuristic_cache)
    if route is None:
        return None
    path = route["path"]
    if graph.layer == "high":
        path = _smooth_high_path(path, graph)
        if path is None:
            return None
    return {**route, "path": path, "layer": graph.layer, "length": _polyline_length(path)}
