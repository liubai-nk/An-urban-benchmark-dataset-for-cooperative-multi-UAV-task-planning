"""Continuous flight-leg checks shared by public replay and baseline output.

The routing graph is an implementation detail. A submitted upper-layer path
need not use grid vertices. A lower-layer path must trace an actual graph walk,
including the correct attachments of the start and task locations.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

ATOL = 1e-6  # local metres, as in the endpoint and map checks


class MissionTasks(dict):
    """Keep corridor attachments alongside the usual ID-indexed task dictionary."""

    def __init__(self, instance):
        super().__init__()
        self.position_metadata = {"Sp": instance.get("Sp_meta", {})}
        self.position_metadata.update(
            {f"T{int(t['Tid'])}": t.get("position_meta", {}) for t in instance["tasks"]}
        )


def _label(key):
    return "Sp" if key == "Sp" else f"T{key}"


def _stations(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def _matches(points, stations, offset, edge):
    """Compare oriented polylines at all breakpoints of either interpolation.

    Linear interpolation bounds the error between consecutive breakpoints.
    Collinear resampling may add or omit a junction vertex, but cannot cut a
    corner, change the order of bends, or jump to a crossing corridor.
    """
    end = offset + edge.length
    if end > stations[-1] + ATOL:
        return False
    vertices = edge.geometry
    i = np.searchsorted(stations, offset - ATOL)
    # Fast path for a route exported with the original vertex sampling.
    if np.array_equal(points[i : i + len(vertices)], vertices):
        return True
    inner = stations[i : np.searchsorted(stations, end)]
    along_edge = _stations(vertices)
    sample = np.concatenate((inner[inner > offset], offset + along_edge))
    for axis in (0, 1):
        a = np.interp(sample, stations, points[:, axis])
        b = np.interp(sample - offset, along_edge, vertices[:, axis])
        if np.max(np.abs(a - b)) > ATOL:
            return False
    return True


def _walk(graph, start, end, points):
    """Search all matching outgoing edges, including coincident alternatives."""
    source, target = graph.labels[start], graph.labels[end]
    stations = _stations(points)
    pending = [(source, 0.0)]
    visited = set()
    while pending:
        node, offset = pending.pop()
        key = (node, round(offset, 9))
        if key in visited:
            continue
        visited.add(key)
        if node == target and abs(stations[-1] - offset) <= ATOL:
            return True
        for edge in graph.adjacency[node]:
            if edge.length > 0 and _matches(points, stations, offset, edge):
                pending.append((edge.target, offset + edge.length))
    return False


def _mission_key(positions, metadata):
    # Include attachments to distinguish coincident, unconnected corridors.
    return tuple(
        (label, float(p[0]), float(p[1]), str(meta.get("road_id")), meta.get("road_fraction"))
        for label, p in positions.items()
        for meta in [metadata.get(label) or {}]
    )


class SpatialChecks:
    """One prepared map, with a bounded cache scoped to the current mission."""

    def __init__(self, city, heights, *, v1=False):
        self.v1 = v1
        self.city = city
        self.heights = heights
        self._mission = None
        self._prepared = None

    def bind_graphs(self, graph, high, positions, metadata, margin, exclude_boundary):
        """Reuse the actual routing indexes, including nondefault experiment settings."""
        self._prepared = (graph.obstacles, high, margin, exclude_boundary)
        self._mission = (
            _mission_key(positions, metadata),
            self._make_checker(graph, self._prepared),
        )

    def _indexes(self):
        from uav_city_data.baselines.shortest_paths import _build_obstacles

        if self._prepared is None:
            b = self.city["map_meta"]["bounds_local"]
            box = np.array([[b["min_x"], b["min_y"]], [b["max_x"], b["max_y"]]], dtype=float)
            if not np.isfinite(box).all() or np.any(box[1] <= box[0]):
                raise ValueError("Invalid map bounds")
            # v1 used the same 1 m buffer in both layers and retained clipped
            # buildings. Its slab predicate included an extra 1e-9 m tolerance.
            margin = 2.0 + 1e-9 if self.v1 else 2.0
            exclude = not self.v1
            low = _build_obstacles(
                self.city,
                self.heights["low"],
                box,
                1.0 if self.v1 else 0.0,
                margin,
                exclude_boundary_buildings=exclude,
            )
            high = _build_obstacles(
                self.city,
                self.heights["high"],
                box,
                1.0,
                margin,
                exclude_boundary_buildings=exclude,
            )
            self._prepared = (low, high, margin, exclude)
        return self._prepared

    def _make_checker(self, graph, indexes):
        from shapely.geometry import LineString, Point
        from uav_city_data.baselines.shortest_paths import _build_obstacles

        low, high, margin, exclude = indexes
        obstacles = {"low": low, "high": high}
        box = low.bounds
        # The complete vertical segment at either endpoint must be clear, even
        # when the roof is below cruising height. Check the closed [0, z + margin] band.
        columns = {}
        for layer, height in self.heights.items():
            mid = (height + margin) / 2
            columns[layer] = _build_obstacles(
                self.city, mid, box, 0.0, mid, exclude_boundary_buildings=exclude
            )

        @lru_cache(maxsize=4096)
        def blocked(layer, xy):
            return bool(len(columns[layer].tree.query(Point(xy), predicate="intersects")))

        @lru_cache(maxsize=16384)
        def check(start, end, layer, data):
            points = np.frombuffer(data, dtype=np.float64).reshape(-1, 2)
            if np.any(points < box[0] - ATOL) or np.any(points > box[1] + ATOL):
                return "outside_bounds"
            for label, xy in ((start, points[0]), (end, points[-1])):
                if label not in graph.labels or np.any(
                    np.abs(xy - graph.positions[graph.labels[label]]) > ATOL
                ):
                    return "wrong_endpoint"
                if blocked(layer, tuple(xy)):
                    return "blocked_vertical"
            path = Point(points[0]) if len(points) == 1 else LineString(points)
            if len(obstacles[layer].tree.query(path, predicate="intersects")):
                return "building_clearance"
            if layer == "low" and not _walk(graph, start, end, points):
                return "invalid_corridor_walk"
            return None

        return check

    def validate(self, paths, tasks, sp):
        """Return the first violation, or None after checking every leg and return."""
        if "bounds_local" not in (self.city.get("map_meta") or {}):
            return {"reason": "missing_bounds"}
        positions = {"Sp": sp, **{f"T{tid}": t.Tp for tid, t in tasks.items()}}
        metadata = getattr(tasks, "position_metadata", {})
        key = _mission_key(positions, metadata)
        cached = self._mission
        if cached is None or key != cached[0]:
            from uav_city_data.baselines.shortest_paths import _build_low_layer_graph

            indexes = self._indexes()
            graph = _build_low_layer_graph(self.city, positions, metadata, indexes[0])
            cached = (key, self._make_checker(graph, indexes))
            self._mission = cached
        check = cached[1]
        for uid, flights in paths.items():
            for index, flight in enumerate(flights):
                reason = check(
                    _label(flight.start), _label(flight.end), flight.layer, flight.points.tobytes()
                )
                if reason:
                    return {
                        "reason": reason,
                        "uav": uid,
                        "leg_index": index,
                        "layer": flight.layer,
                        "start": flight.start,
                        "end": flight.end,
                    }
        return None
