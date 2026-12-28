"""Build mission instances and evaluate cooperative UAV plans.

Convert input sequences to float64 arrays and index tasks and UAVs by integer ID.
Paths have shape (N, 2). Each leg starts and ends on the ground and follows
the terrain at its assigned height above ground.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from uav_city_data.core.problem_muta import Task, Uav, UavEvaluation
from uav_city_data.core.spatial import MissionTasks, SpatialChecks
from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, MODEL_NAME


RISK_INTEGRATION_STEP_M = 10.0
EPS = 1e-9


def euclid(a, b):
    """Compute Euclidean distance without copying existing float64 arrays."""
    return float(np.linalg.norm(np.subtract(a, b, dtype=np.float64)))


def _point(value, name):
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{name} must be a finite (2,) coordinate")
    return point


def _nonnegative_vector(value, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all() or np.any(vector < 0):
        raise ValueError(f"{name} must be a finite nonnegative vector")
    return vector


@dataclass(frozen=True)
class _Grid:
    values: np.ndarray
    origin: np.ndarray  # First population cell centre or first terrain sample.
    spacing: np.ndarray  # Population rows run southward and terrain rows northward.
    bounds: np.ndarray  # [[min_x, min_y], [max_x, max_y]]。

    def sample(self, points):
        """Interpolate within the grid, holding edge values over the outer half cells."""
        if np.any(points < self.bounds[0] - 1e-6) or np.any(points > self.bounds[1] + 1e-6):
            raise ValueError("Path lies outside raster bounds")
        columns_rows = (points - self.origin) / self.spacing
        columns = np.clip(columns_rows[:, 0], 0.0, self.values.shape[1] - 1)
        rows = np.clip(columns_rows[:, 1], 0.0, self.values.shape[0] - 1)
        c0 = np.floor(columns).astype(np.intp)
        r0 = np.floor(rows).astype(np.intp)
        c1 = np.minimum(c0 + 1, self.values.shape[1] - 1)
        r1 = np.minimum(r0 + 1, self.values.shape[0] - 1)
        dc, dr = columns - c0, rows - r0
        return (
            self.values[r0, c0] * (1 - dc) * (1 - dr)
            + self.values[r0, c1] * dc * (1 - dr)
            + self.values[r1, c0] * (1 - dc) * dr
            + self.values[r1, c1] * dc * dr
        )


def _grid_values(record, key):
    values = np.asarray(record[key], dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"{key} must be a nonempty finite 2-D raster")
    return values


def _minmax(values):
    """Normalize over the full grid. A constant field maps to zero."""
    span = values.max() - values.min()
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


def _risk_cutoff_radius(city_map):
    risk_field = (city_map or {}).get("risk_field", {}) or {}
    explicit = risk_field.get("decay_cutoff_distance", risk_field.get("cutoff_radius"))
    if explicit is not None:
        return max(float(explicit), 0.0)
    meta = (city_map or {}).get("map_meta", {}) or {}
    width = (city_map or {}).get("width", meta.get("width", risk_field.get("width")))
    height = (city_map or {}).get("height", meta.get("height", risk_field.get("height")))
    return None if width is None or height is None else 0.5 * min(float(width), float(height))


def _prepare_risk_grid(city_map):
    """Normalize each exposure component at population cell centres before summation."""
    risk_field = city_map.get("risk_field", {}) or {}
    population = risk_field.get("population_grid")
    if population is None:
        if risk_field.get("centers"):
            raise ValueError("Gaussian normalization requires the population reference grid")
        return None
    values = _grid_values(population, "values")
    if tuple(population["shape"]) != values.shape:
        raise ValueError("Population shape does not match values")
    bounds = population["bounds_local"]
    extent = np.array(
        [[bounds["min_x"], bounds["min_y"]], [bounds["max_x"], bounds["max_y"]]], dtype=np.float64
    )
    if not np.isfinite(extent).all() or np.any(extent[1] <= extent[0]):
        raise ValueError("Invalid population bounds")
    rows, columns = values.shape
    spacing = (extent[1] - extent[0]) / np.array([columns, rows])
    origin = np.array([extent[0, 0] + spacing[0] / 2, extent[1, 1] - spacing[1] / 2])
    spacing[1] *= -1
    xs = origin[0] + np.arange(columns) * spacing[0]
    ys = origin[1] + np.arange(rows) * spacing[1]
    xx, yy = np.meshgrid(xs, ys)
    gaussian = np.zeros_like(values)
    cutoff = _risk_cutoff_radius(city_map)
    for center in risk_field.get("centers", []):
        cx, cy = float(center["x"]), float(center["y"])
        amplitude, sigma = float(center["amplitude"]), float(center["sigma"])
        if not np.isfinite((cx, cy, amplitude, sigma)).all() or amplitude < 0 or sigma <= 0:
            raise ValueError("Invalid Gaussian risk center")
        distance_squared = (xx - cx) ** 2 + (yy - cy) ** 2
        # Cap the decay distance in the Gaussian field.
        if cutoff is not None:
            distance_squared = np.minimum(distance_squared, cutoff**2)
        gaussian += amplitude * np.exp(-distance_squared / (2 * sigma**2))
    return _Grid(_minmax(gaussian) + _minmax(values), origin, spacing, extent)


def _prepare_terrain_grid(city_map):
    terrain = city_map.get("terrain_field")
    if terrain is None:
        return None
    values = _grid_values(terrain, "elevation_m")
    grid = terrain["grid"]
    if tuple(grid["shape"]) != values.shape:
        raise ValueError("Terrain shape does not match elevation_m")
    extent = np.array(
        [[grid["x_min_m"], grid["y_min_m"]], [grid["x_max_m"], grid["y_max_m"]]], dtype=np.float64
    )
    spacing = np.array([grid["spacing_x_m"], grid["spacing_y_m"]], dtype=np.float64)
    if (
        not np.isfinite(extent).all()
        or not np.isfinite(spacing).all()
        or np.any(spacing <= 0)
        or np.any(extent[1] <= extent[0])
    ):
        raise ValueError("Invalid terrain grid geometry")
    expected_max = extent[0] + spacing * (np.array(values.shape[::-1]) - 1)
    if not np.allclose(expected_max, extent[1], rtol=1e-6, atol=1e-6):
        raise ValueError("Terrain spacing does not match bounds and shape")
    # Terrain rows run from south to north, opposite to the population grid.
    return _Grid(values, extent[0].copy(), spacing, extent)


@dataclass(frozen=True)
class _Environment:
    risk: _Grid | None
    terrain: _Grid | None
    layer_heights: dict[str, float]
    wind: np.ndarray
    integration_step: float
    spatial: SpatialChecks


def prepare_city_map(city_map, *, v1=False):
    """Prepare the environmental arrays once for repeated evaluations.

    Use v1=True on a raw map to restore the original release clearance rules.
    Prepare the arrays again if the input environment changes.
    evaluate_solution also accepts a raw environment dictionary.
    """
    if isinstance(city_map, _Environment):
        if v1 and not city_map.spatial.v1:
            raise ValueError("Prepare the raw city map with v1=True before evaluation")
        return city_map
    city_map = city_map or {}
    risk = _prepare_risk_grid(city_map)
    terrain = _prepare_terrain_grid(city_map)
    layers = city_map.get("air_layers", {}) or {}
    heights = {
        name: float(layers.get(name, {}).get("z", default))
        for name, default in (("low", 30.0), ("high", 50.0))
    }
    if any(not math.isfinite(z) or z < 0 for z in heights.values()):
        raise ValueError("Air-layer heights must be finite nonnegative AGL metres")
    base = (city_map.get("wind_field", {}) or {}).get("base", {}) or {}
    wind = _point((base.get("wx", 0.0), base.get("wy", 0.0)), "wind")
    step = RISK_INTEGRATION_STEP_M
    if terrain is not None:
        step = min(step, float(terrain.spacing.min()))
    return _Environment(risk, terrain, heights, wind, step, SpatialChecks(city_map, heights, v1=v1))


def _sample_path(points, step, terrain=None):
    """Keep bends and terrain cell crossings when densifying the path."""
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    steps = np.maximum(1, np.ceil(lengths / step).astype(np.intp))
    if terrain is None and points.dtype == np.float64 and np.all(steps == 1):
        # Already dense enough. Every original fraction is exactly 0/1.
        # Keep the multiply/add for signed zero and copy the final endpoint.
        return np.concatenate((points[:-1] + 0.0 * deltas, points[-1:]))
    blocks = []
    for point, delta, count in zip(points[:-1], deltas, steps):
        fractions = np.arange(count) / count
        if terrain is not None:
            for axis in (0, 1):
                if abs(delta[axis]) <= EPS:
                    continue
                start = (point[axis] - terrain.origin[axis]) / terrain.spacing[axis]
                end = start + delta[axis] / terrain.spacing[axis]
                lines = np.arange(math.ceil(min(start, end)), math.floor(max(start, end)) + 1)
                crossings = (
                    terrain.origin[axis] + lines * terrain.spacing[axis] - point[axis]
                ) / delta[axis]
                fractions = np.union1d(fractions, crossings[(crossings > 0) & (crossings < 1)])
        blocks.append(point + fractions[:, None] * delta)
    blocks.append(points[-1:])
    return np.concatenate(blocks)


def _terrain_climb_descent(points, terrain):
    """Include interior extrema of the quadratic height profile within each cell."""
    ground = terrain.sample(points)
    middle = terrain.sample((points[:-1] + points[1:]) * 0.5)
    # Each interval lies in one cell, with height z(t) = a*t**2 + b*t + z0.
    a = 2 * (ground[1:] + ground[:-1] - 2 * middle)
    b = ground[1:] - ground[:-1] - a
    extremum_t = np.zeros_like(a)
    np.divide(-b, 2 * a, out=extremum_t, where=np.abs(a) > EPS)
    interior = (extremum_t > 0) & (extremum_t < 1)
    extremum_t = np.clip(extremum_t, 0, 1)
    extremum_z = ground[:-1] + b * extremum_t + a * extremum_t**2
    first = np.where(interior, extremum_z - ground[:-1], np.diff(ground))
    second = np.where(interior, ground[1:] - extremum_z, 0.0)
    return (
        float(np.maximum(first, 0).sum() + np.maximum(second, 0).sum()),
        float(np.maximum(-first, 0).sum() + np.maximum(-second, 0).sum()),
    )


def _segment_geometry_with_fixed_layer(points, layer, environment):
    """Compute horizontal distance and cumulative ascent and descent separately.

    Risk sampling intervals are at most 10 m and bounded by terrain grid spacing.
    Cache along-track and crosswind components for reuse at different airspeeds.
    Wind affects horizontal motion only. Each leg includes takeoff and landing,
    even when its horizontal displacement is zero.
    """
    sampled = _sample_path(points, environment.integration_step, environment.terrain)
    deltas = np.diff(sampled, axis=0)
    distances = np.linalg.norm(deltas, axis=1)
    horizontal_distance = float(distances.sum())
    height = environment.layer_heights[layer]
    ascent = descent = height
    if environment.terrain is not None:
        ground_ascent, ground_descent = _terrain_climb_descent(sampled, environment.terrain)
        ascent += ground_ascent
        descent += ground_descent
    positive = distances > 0
    directions = deltas[positive] / distances[positive, None]
    parallel = directions @ environment.wind
    cross = directions[:, 0] * environment.wind[1] - directions[:, 1] * environment.wind[0]

    risk = 0.0
    if environment.risk is not None:
        point_risks = environment.risk.sample(sampled)
        risk = float(np.sum((point_risks[:-1] + point_risks[1:]) * 0.5 * distances))
        if layer == "high":
            risk *= 0.4
    return {
        "risk": risk,
        "layer": layer,
        "distance_m": horizontal_distance,
        "ascent_m": ascent,
        "descent_m": descent,
        "horizontal_piece_lengths_m": distances[positive],
        "wind_parallel_m_s": parallel,
        "wind_cross_m_s": cross,
    }


def _horizontal_flight_times(geometry, airspeeds):
    """Constant airspeed with heading compensation and positive ground speed.

    Return one horizontal duration per UAV; infeasible tracks have +inf time.
    Zero-length pieces have no heading and are excluded by the geometry stage.
    The positive square-root branch chooses forward along-track air velocity.
    """
    speeds = np.atleast_1d(np.asarray(airspeeds, dtype=np.float64))
    if speeds.ndim != 1 or not np.isfinite(speeds).all() or np.any(speeds <= 0):
        raise ValueError("Airspeeds must be finite and positive")
    cross = np.abs(geometry["wind_cross_m_s"])[None, :]
    speed = speeds[:, None]
    trackable = cross <= speed
    # The mask, not clipping, decides feasibility; excessive crosswind is never
    # accepted. The factored radicand is stable near the crosswind limit.
    forward = np.sqrt(np.maximum(speed - cross, 0) * (speed + cross))
    ground = forward + geometry["wind_parallel_m_s"][None, :]
    valid = trackable & (ground > 0) & np.isfinite(ground)
    durations = np.full(ground.shape, np.inf)
    np.divide(geometry["horizontal_piece_lengths_m"][None, :], ground, out=durations, where=valid)
    return durations.sum(axis=1)


def _segment_metrics_with_fixed_layer(points, layer, uav, environment):
    """Constant-airspeed horizontal flight; wind-free vertical flight."""
    geometry = _segment_geometry_with_fixed_layer(points, layer, environment)
    distance, ascent, descent = (geometry[k] for k in ("distance_m", "ascent_m", "descent_m"))
    horizontal_time = float(_horizontal_flight_times(geometry, [uav.Uv])[0])
    if not math.isfinite(horizontal_time):
        raise ValueError("Wind prevents positive-ground-speed flight along this track")
    flight_time = horizontal_time + ascent / uav.climb_speed_m_s + descent / uav.descent_speed_m_s
    energy = uav.flight_power_w * horizontal_time + uav.E_climb * ascent + uav.E_descent * descent
    return {
        **geometry,
        "horizontal_time_s": horizontal_time,
        "time": float(flight_time),
        "energy": float(energy),
    }


@dataclass(frozen=True)
class _Flight:
    start: int | str
    end: int | str
    layer: str
    points: np.ndarray


def _prepare_solution(solution):
    """Convert IDs, assignments and paths without altering the input solution."""
    alliances = {}
    for tid, members in solution.get("task_alliances", []):
        tid = int(tid)
        members = np.asarray(members, dtype=np.int64)
        if (
            tid in alliances
            or members.ndim != 1
            or not members.size
            or np.unique(members).size != members.size
        ):
            raise ValueError("Duplicate task or invalid alliance")
        alliances[tid] = members
    paths = {}
    for uid, segments in solution.get("uav_paths", {}).items():
        uid = int(uid)
        if uid in paths:
            raise ValueError("Duplicate UAV path ID")
        flights = []
        for segment in segments:
            points = np.asarray(segment["path"], dtype=np.float64)
            layer = str(segment["layer"]).lower()
            if (
                points.ndim != 2
                or points.shape[1] != 2
                or not len(points)
                or not np.isfinite(points).all()
                or layer not in {"low", "high"}
            ):
                raise ValueError("Invalid flight path or layer")
            start, end = segment["Start"], segment["End"]
            expected_kind = "return" if end == "Sp" else "task"
            if segment.get("kind", expected_kind) != expected_kind:
                raise ValueError("Flight kind disagrees with destination")
            flights.append(
                _Flight(
                    "Sp" if start == "Sp" else int(start),
                    "Sp" if end == "Sp" else int(end),
                    layer,
                    points,
                )
            )
        paths[uid] = flights
    return alliances, paths


# task_alliances contains (Tid, [Uid, ...]) pairs. uav_paths maps each Uid to its legs.
# Task legs end at a task ID. The final leg ends at Sp and has kind="return".
def evaluate_solution(solution, tasks, uavs, city_map, sp=None) -> dict:
    """Evaluate an ordered task assignment and its UAV paths.

    Pass the start and ID-indexed dictionaries from build_from_dataset_instance.
    The environment may be a dictionary or the result of prepare_city_map.
    Every active UAV returns to Sp. Return time does not extend the makespan.
    Participating UAVs share task energy equally. Accounting is local to this plan.
    _feasible requires spatial and scheduling checks, including every return.
    A skipped check is reported as None. Use objectives only for feasible plans.
    """
    sp_xy = _point(sp, "Sp")
    environment = prepare_city_map(city_map)
    accounting = {uid: UavEvaluation() for uid in uavs}
    finish_times = {}
    spatial_ok = None
    spatial_error = None

    def result(schedule_ok):
        per_uav = {uid: record.to_dict() for uid, record in sorted(accounting.items())}
        return {
            "solution": solution,
            "F1_makespan": float(max(finish_times.values(), default=0.0)),
            "F2_total_energy": sum(r["total_energy_j"] for r in per_uav.values()),
            "F3_total_risk": sum(r["total_risk"] for r in per_uav.values()),
            "uav_metrics": per_uav,
            "_spatial_feasible": spatial_ok,
            "_spatial_error": spatial_error,
            "_schedule_feasible": schedule_ok,
            "_feasible": spatial_ok is True and schedule_ok is True,
        }

    try:
        alliances, paths = _prepare_solution(solution)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return result(False)
    if set(alliances) != set(tasks) or not set(paths).issubset(uavs):
        return result(False)
    # Validate full geometry before sampling risk or scoring the assignment.
    spatial_error = environment.spatial.validate(paths, tasks, sp_xy)
    spatial_ok = spatial_error is None
    if not spatial_ok:
        return result(None)
    available = {uid: 0.0 for uid in uavs}
    positions = {uid: sp_xy for uid in uavs}
    previous = {uid: "Sp" for uid in uavs}
    cursors = {uid: 0 for uid in uavs}
    scheduled = set()
    for tid, alliance in alliances.items():
        task = tasks[tid]
        if not task.parents.issubset(scheduled) or not alliance_meets_task_capacity(
            task, alliance, uavs
        ):
            return result(False)
        arrivals = np.empty(alliance.size, dtype=np.float64)
        for index, uid in enumerate(alliance):
            flights = paths.get(uid, ())
            # Check that the next leg matches the task assignment.
            if cursors[uid] >= len(flights):
                return result(False)
            flight = flights[cursors[uid]]
            if (
                flight.start != previous[uid]
                or flight.end != tid
                or not np.allclose(flight.points[0], positions[uid], rtol=0, atol=1e-6)
                or not np.allclose(flight.points[-1], task.Tp, rtol=0, atol=1e-6)
            ):
                return result(False)
            try:
                metrics = _segment_metrics_with_fixed_layer(
                    flight.points, flight.layer, uavs[uid], environment
                )
            except ValueError:
                return result(False)
            arrivals[index] = available[uid] + metrics["time"]
            record = accounting[uid]
            record.used, record.returned_to_start = True, False
            record.task_flight_energy_j += metrics["energy"]
            record.task_flight_risk += metrics["risk"]
            record.total_flight_time_s += metrics["time"]
            cursors[uid] += 1
        parent_finish = max((finish_times[parent] for parent in task.parents), default=0.0)
        finish = max(float(arrivals.max()), parent_finish) + task.Et
        if not math.isfinite(finish):
            return result(False)
        for uid in alliance:
            available[uid] = finish
            positions[uid] = task.Tp
            previous[uid] = tid
            accounting[uid].execution_energy_j += task.Ee / len(alliance)
            accounting[uid].last_task_finish_time_s = finish
        finish_times[tid] = finish
        scheduled.add(tid)
    for uid, record in accounting.items():
        flights = paths.get(uid, ())
        if not record.used:
            if flights:
                return result(False)
            continue
        if len(flights) != cursors[uid] + 1:
            return result(False)  # Missing, duplicate or extra return flight.
        flight = flights[cursors[uid]]
        if (
            flight.start != previous[uid]
            or flight.end != "Sp"
            or not np.allclose(flight.points[0], positions[uid], rtol=0, atol=1e-6)
            or not np.allclose(flight.points[-1], sp_xy, rtol=0, atol=1e-6)
        ):
            return result(False)
        if np.array_equal(positions[uid], sp_xy) and np.all(flight.points == sp_xy):
            metrics = dict(time=0.0, energy=0.0, risk=0.0)  # Already at home: no takeoff.
        else:
            try:
                metrics = _segment_metrics_with_fixed_layer(
                    flight.points, flight.layer, uavs[uid], environment
                )
            except ValueError:
                return result(False)
        record.return_energy_j, record.return_risk = metrics["energy"], metrics["risk"]
        record.return_time_s = metrics["time"]
        record.return_departure_time_s = available[uid]
        record.return_arrival_time_s = available[uid] + metrics["time"]
        if not math.isfinite(record.return_arrival_time_s):
            return result(False)
        record.total_flight_time_s += metrics["time"]
        record.return_layer = flight.layer
        record.returned_to_start = True
    return result(True)


def alliance_meets_task_capacity(task, alliance, uav_by_id, eps=EPS):
    """Sum each distinct UAV capability vector once and check every requirement."""
    if len(set(alliance)) != len(alliance) or any(uid not in uav_by_id for uid in alliance):
        return False
    capacity = np.zeros_like(task.Tc)
    for uid in alliance:
        vector = uav_by_id[uid].Uc
        if vector.shape != task.Tc.shape:
            return False
        capacity += vector
    return bool(np.all(capacity + eps >= task.Tc))


def build_from_dataset_instance(instance):
    """Build the task dictionary, UAV dictionary and common start from an instance.

    Integer IDs index both dictionaries. Coordinates and capability vectors use
    float64 arrays. Parents are sets of IDs. The input stays unchanged.
    The caller resolves environment_ref relative to the instance file.
    """
    # Public planning instances omit both internal tags. A partial or explicit
    # legacy declaration must still go through the migration check.
    public_instance = (
        "schema_version" not in instance
        and "model" not in instance
        and "Sp_meta" in instance
        and "environment_ref" in instance
    )
    if not public_instance and (
        instance.get("schema_version") != INSTANCE_SCHEMA_VERSION
        or instance.get("model") != MODEL_NAME
    ):
        raise ValueError(
            f"Expected instance schema_version={INSTANCE_SCHEMA_VERSION} with model={MODEL_NAME}; "
            "regenerate the instance with generate-data"
        )
    vertical_fields = (
        "climb_speed_m_s",
        "descent_speed_m_s",
        "climb_power_ratio",
        "descent_power_ratio",
    )
    tasks = MissionTasks(instance)
    for record in instance["tasks"]:
        tid = int(record["Tid"])
        if tid in tasks:
            raise ValueError(f"Duplicate task ID: {tid}")
        task = Task(
            tid,
            record["Tp"],
            float(record["Et"]),
            record["Tc"],
            (int(parent) for parent in record["parents"]),
            record.get("Ee", 0.0),
        )
        task.Tp = _point(task.Tp, f"Task {tid} Tp")
        task.Tc = _nonnegative_vector(task.Tc, f"Task {tid} Tc")
        if not math.isfinite(task.Et) or task.Et < 0 or not math.isfinite(task.Ee) or task.Ee < 0:
            raise ValueError(f"Invalid task duration or energy: {tid}")
        tasks[tid] = task
    uavs = {}
    for record in instance["UAV"]:
        uid = int(record["Uid"])
        if uid in uavs:
            raise ValueError(f"Duplicate UAV ID: {uid}")
        if any(name not in record for name in vertical_fields):
            raise ValueError(f"UAV {uid}: missing vertical flight parameters; migrate the instance")
        uav = Uav(
            uid,
            record["Uv"],
            record["Uc"],
            record["flight_power_w"],
            record["E_horizontal"],
            record["E_descent"],
            record["E_climb"],
            **{name: record[name] for name in vertical_fields},
        )
        uav.Uc = _nonnegative_vector(uav.Uc, f"UAV {uid} Uc")
        coefficients = (uav.flight_power_w, uav.E_horizontal, uav.E_descent, uav.E_climb)
        if (
            not math.isfinite(uav.Uv)
            or uav.Uv <= 0
            or any(not math.isfinite(value) or value < 0 for value in coefficients)
        ):
            raise ValueError(f"Invalid UAV speed or energy coefficients: {uid}")
        if (
            any(
                not math.isfinite(getattr(uav, name)) or getattr(uav, name) <= 0
                for name in vertical_fields
            )
            or uav.flight_power_w <= 0
        ):
            raise ValueError(f"Invalid UAV vertical speed, power or ratio: {uid}")
        for coefficient, ratio, speed in (
            (uav.E_climb, uav.climb_power_ratio, uav.climb_speed_m_s),
            (uav.E_descent, uav.descent_power_ratio, uav.descent_speed_m_s),
        ):
            if not math.isclose(
                coefficient, ratio * uav.flight_power_w / speed, rel_tol=1e-10, abs_tol=1e-9
            ):
                raise ValueError(
                    f"UAV {uid}: vertical energy coefficient disagrees with power / speed"
                )
        uavs[uid] = uav
    dimensions = {task.Tc.size for task in tasks.values()} | {uav.Uc.size for uav in uavs.values()}
    if len(dimensions) > 1:
        raise ValueError("Task demand and UAV capability dimensions differ")
    if any(not task.parents.issubset(tasks) or task.Tid in task.parents for task in tasks.values()):
        raise ValueError("Unknown or self-referencing task predecessor")
    return tasks, uavs, _point(instance["Sp"], "Sp")
