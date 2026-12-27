#!/usr/bin/env python3
"""Generate one reproducible UAV instance from a build_uav_environment JSON.

Uses only the Python standard library. See metadata/generation_parameters.json in each study-area archive.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import tempfile

from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, MODEL_NAME


DEFAULT_CLIMB_SPEED_M_S = 3.0
DEFAULT_DESCENT_SPEED_M_S = 2.0
DEFAULT_CLIMB_POWER_RATIO = 1.23
DEFAULT_DESCENT_POWER_RATIO = 0.67

LEVELS = {"none": (0.0, 0), "low": (0.3, 2), "medium": (0.6, 4), "high": (0.9, 6)}
DEFAULT_WIDTH_WEIGHTS = {
    1: (1.0,),
    2: (0.66, 0.34),
    3: (0.6, 0.3, 0.1),
    4: (0.6, 0.15, 0.15, 0.1),
}


@dataclass
class Config:
    m: int = 30
    n: int = 12
    l: int = 3
    seed: int = 1234
    task_mode: str = "random"
    sp_mode: str = "random"
    building_buffer_m: float = 1.0
    integration_step_m: float = 10.0
    evaporation_factor: float = 0.7
    max_position_attempts: int = 1000
    precedence_level: str = "low"
    mean_indegree: float | None = None
    max_parents: int | None = None
    speed_min: float = 5.0
    speed_max: float = 20.0
    duration_min_minutes: int = 2
    duration_max_minutes: int = 10
    execution_power_w: float = 100.0
    flight_power_w: float = 1000.0
    climb_speed_m_s: float = DEFAULT_CLIMB_SPEED_M_S
    descent_speed_m_s: float = DEFAULT_DESCENT_SPEED_M_S
    climb_power_ratio: float = DEFAULT_CLIMB_POWER_RATIO
    descent_power_ratio: float = DEFAULT_DESCENT_POWER_RATIO
    requirement_width_weights: tuple | None = None
    max_uavs_per_type: int = 2
    multi_uav_probability: float = 0.2

    def validate(self):
        if self.m < 1 or self.n < 1 or not 1 <= self.l <= self.n:
            raise ValueError("Require m >= 1 and n >= l >= 1")
        for key, value in asdict(self).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        if self.task_mode not in ("random", "population", "risk") or self.sp_mode not in (
            "random",
            "population",
        ):
            raise ValueError("Invalid task_mode or sp_mode")
        if self.building_buffer_m < 0 or self.integration_step_m <= 0:
            raise ValueError("Buffer must be nonnegative and integration step positive")
        if not 0 < self.evaporation_factor <= 1 or self.max_position_attempts < 1:
            raise ValueError("Require 0 < evaporation_factor <= 1 and positive position attempts")
        if not 0 < self.speed_min <= self.speed_max or self.execution_power_w <= 0:
            raise ValueError("Require 0 < speed_min <= speed_max and positive execution power")
        if any(
            getattr(self, name) <= 0
            for name in (
                "flight_power_w",
                "climb_speed_m_s",
                "descent_speed_m_s",
                "climb_power_ratio",
                "descent_power_ratio",
            )
        ):
            raise ValueError("Flight power, vertical speeds and power ratios must be positive")
        if not 1 <= self.duration_min_minutes <= self.duration_max_minutes:
            raise ValueError("Duration bounds must be positive integer minutes in increasing order")
        if self.precedence_level not in LEVELS:
            raise ValueError("Unknown precedence level")
        mean, cap = self.precedence_parameters()
        if mean < 0 or cap < 0:
            raise ValueError("Precedence parameters must be nonnegative")
        if self.max_uavs_per_type < 1 or not 0 <= self.multi_uav_probability <= 1:
            raise ValueError("Invalid task UAV demand parameters")
        weights = self.requirement_width_weights
        if weights is not None and (
            not weights or any(not math.isfinite(w) or w < 0 for w in weights)
        ):
            raise ValueError(
                "Width weights must be a nonempty sequence of finite nonnegative values"
            )
        feasible_sum = sum(self.effective_width_weights())
        if not math.isfinite(feasible_sum) or feasible_sum <= 0:
            raise ValueError(
                "Width weights for the available types must have a finite positive sum"
            )

    def effective_width_weights(self):
        """Weights for requiring 1..k distinct types; random.choices normalizes them."""
        weights = self.requirement_width_weights
        if weights is None:
            weights = DEFAULT_WIDTH_WEIGHTS[min(self.l, 4)]
        return tuple(weights[: self.l])

    def precedence_parameters(self):
        mean, cap = LEVELS[self.precedence_level]
        return (
            mean if self.mean_indegree is None else self.mean_indegree,
            cap if self.max_parents is None else self.max_parents,
        )


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name}: expected a finite number")
    return float(value)


def xy(point, name):
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise ValueError(f"{name}: expected [x, y]")
    return (number(point[0], name), number(point[1], name))


def bounds(value, name):
    b = {k: number(value[k], f"{name}.{k}") for k in ("min_x", "min_y", "max_x", "max_y")}
    if b["min_x"] >= b["max_x"] or b["min_y"] >= b["max_y"]:
        raise ValueError(f"{name}: empty bounds")
    return b


def in_bounds(p, b):
    return b["min_x"] <= p[0] <= b["max_x"] and b["min_y"] <= p[1] <= b["max_y"]


def segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = dx * dx + dy * dy
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / norm)) if norm else 0.0
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def ring_contains(p, ring):
    inside = False
    for a, b in zip(ring, ring[1:] + ring[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]):
            crossing = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if p[0] < crossing:
                inside = not inside
    return inside


class Environment:
    def __init__(self, data, config):
        self.data = data
        self.config = config
        try:
            self.bounds = bounds(data["map_meta"]["bounds_local"], "map_meta.bounds_local")
            self.nodes = {}
            for node in data["intersection_nodes"]:
                node_id = node["id"]
                if not isinstance(node_id, str) or not node_id or node_id in self.nodes:
                    raise ValueError("Missing/duplicate node ID")
                p = xy([node["x"], node["y"]], node_id)
                if not in_bounds(p, self.bounds):
                    raise ValueError(f"Node {node_id} is outside map bounds")
                self.nodes[node_id] = p
            self.roads = []
            ids = set()
            for raw in data["road_segments"]:
                road_id = raw["id"]
                if not isinstance(road_id, str) or not road_id or road_id in ids:
                    raise ValueError("Missing/duplicate road ID")
                ids.add(road_id)
                start, end = raw["start_intersection_id"], raw["end_intersection_id"]
                if start not in self.nodes or end not in self.nodes or start == end:
                    raise ValueError(f"{road_id}: invalid endpoint IDs")
                points = [xy(p, road_id) for p in raw["geometry"]]
                if len(points) < 2 or any(not in_bounds(p, self.bounds) for p in points):
                    raise ValueError(f"{road_id}: invalid/out-of-bounds geometry")
                if (
                    math.dist(points[0], self.nodes[start]) > 1e-4
                    or math.dist(points[-1], self.nodes[end]) > 1e-4
                ):
                    raise ValueError(f"{road_id}: geometry does not match endpoint nodes")
                cumulative = [0.0]
                for a, b in zip(points, points[1:]):
                    cumulative.append(cumulative[-1] + math.dist(a, b))
                if cumulative[-1] <= 0:
                    raise ValueError(f"{road_id}: zero-length road")
                self.roads.append(
                    dict(
                        id=road_id,
                        start=start,
                        end=end,
                        points=points,
                        cumulative=cumulative,
                        length=cumulative[-1],
                    )
                )
            if not self.roads:
                raise ValueError("No roads in environment")
            self._select_component()
            self.buildings = []
            for feature in data["building_features"]:
                if (
                    feature.get("feature_type") == "water"
                    or feature.get("building_type") == "water"
                ):
                    continue
                rings = [
                    [xy(p, "building ring") for p in ring]
                    for ring in [feature["polygon"], *feature.get("holes", [])]
                ]
                if any(len(set(ring)) < 3 for ring in rings):
                    raise ValueError("Building rings need at least three distinct vertices")
                outer = rings[0]
                buffer = config.building_buffer_m
                box = (
                    min(p[0] for p in outer) - buffer,
                    min(p[1] for p in outer) - buffer,
                    max(p[0] for p in outer) + buffer,
                    max(p[1] for p in outer) + buffer,
                )
                self.buildings.append((box, rings))
            self.centers = []
            for center in data["risk_field"]["centers"]:
                c = {
                    k: number(center[k], f"risk center {k}")
                    for k in ("x", "y", "amplitude", "sigma")
                }
                if c["amplitude"] < 0 or c["sigma"] <= 0:
                    raise ValueError("Gaussian amplitude must be nonnegative and sigma positive")
                self.centers.append(c)
            pop = data["risk_field"]["population_grid"]
            self.pop_bounds = bounds(pop["bounds_local"], "population bounds")
            self.pop = pop["values"]
            rows, cols = pop["shape"]
            if (
                not isinstance(rows, int)
                or not isinstance(cols, int)
                or rows < 1
                or cols < 1
                or len(self.pop) != rows
                or any(len(row) != cols for row in self.pop)
            ):
                raise ValueError("Population shape does not match values")
            for row in self.pop:
                for value in row:
                    number(value, "population")
            self.weights = {}
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Invalid environment schema near {exc}") from exc

    def _select_component(self):
        adjacency = {key: set() for key in self.nodes}
        for road in self.roads:
            adjacency[road["start"]].add(road["end"])
            adjacency[road["end"]].add(road["start"])
        components, seen = [], set()
        for node in self.nodes:
            if node in seen or not adjacency[node]:
                continue
            component, stack = set(), [node]
            seen.add(node)
            while stack:
                current = stack.pop()
                component.add(current)
                for neighbor in sorted(adjacency[current]):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            components.append(component)
        selected = max(components, key=len)
        self.component_nodes = sorted(selected)
        self.active_roads = [i for i, r in enumerate(self.roads) if r["start"] in selected]
        self.adjacency = {node: [] for node in self.component_nodes}
        for i in self.active_roads:
            road = self.roads[i]
            self.adjacency[road["start"]].append(i)
            self.adjacency[road["end"]].append(i)

    def blocked(self, p):
        for box, rings in self.buildings:
            if not box[0] <= p[0] <= box[2] or not box[1] <= p[1] <= box[3]:
                continue
            if ring_contains(p, rings[0]) and not any(ring_contains(p, hole) for hole in rings[1:]):
                return True
            for ring in rings:
                if any(
                    segment_distance(p, a, b) <= self.config.building_buffer_m + 1e-9
                    for a, b in zip(ring, ring[1:] + ring[:1])
                ):
                    return True
        return False

    def population(self, p):
        b = self.pop_bounds
        if not in_bounds(p, b):
            raise ValueError("Road extends beyond population grid bounds")
        # Arrays written by build_uav_environment run north-to-south (origin='upper').
        row = min(
            len(self.pop) - 1, int((b["max_y"] - p[1]) / (b["max_y"] - b["min_y"]) * len(self.pop))
        )
        col = min(
            len(self.pop[0]) - 1,
            int((p[0] - b["min_x"]) / (b["max_x"] - b["min_x"]) * len(self.pop[0])),
        )
        # Preserve the stored source-derived value, but population sampling
        # intensities cannot be negative probabilities.
        return max(0.0, self.pop[row][col])

    def risk(self, p):
        return math.fsum(
            c["amplitude"]
            * math.exp(-((p[0] - c["x"]) ** 2 + (p[1] - c["y"]) ** 2) / (2 * c["sigma"] ** 2))
            for c in self.centers
        )

    def integrated_weights(self, mode):
        if mode not in self.weights:
            field = self.population if mode == "population" else self.risk
            weights = {}
            for i in self.active_roads:
                road = self.roads[i]
                terms = []
                for a, b in zip(road["points"], road["points"][1:]):
                    length = math.dist(a, b)
                    steps = max(1, math.ceil(length / self.config.integration_step_m))
                    for j in range(steps):
                        t = (j + 0.5) / steps
                        p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                        terms.append(field(p) * length / steps)
                weights[i] = math.fsum(terms)
                if not math.isfinite(weights[i]):
                    raise ValueError(f"{mode} road integral overflow")
            self.weights[mode] = weights
        return self.weights[mode]


def road_point(road, fraction):
    distance = fraction * road["length"]
    index = min(bisect_right(road["cumulative"], distance) - 1, len(road["points"]) - 2)
    a, b = road["points"][index : index + 2]
    length = road["cumulative"][index + 1] - road["cumulative"][index]
    t = (distance - road["cumulative"][index]) / length if length else 0.0
    return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]


class PositionSampler:
    def __init__(self, env, mode, rng):
        self.env, self.mode, self.rng = env, mode, rng
        self.selection_counts = {i: 0 for i in env.active_roads}
        self.exhausted = set()

    def sample(self):
        env, rng = self.env, self.rng
        while True:
            candidates = [i for i in env.active_roads if i not in self.exhausted]
            if not candidates:
                raise ValueError(
                    "No task/Sp position found outside buffered buildings; increase --max-position-attempts or inspect corridors"
                )
            chosen = None
            if self.mode != "random":
                base = env.integrated_weights(self.mode)
                # Log weights preserve strictly positive probability after many selections.
                logs = [
                    (
                        math.log(base[i])
                        + self.selection_counts[i] * math.log(env.config.evaporation_factor)
                        if base[i] > 0
                        else -math.inf
                    )
                    for i in candidates
                ]
                peak = max(logs)
                if peak != -math.inf:
                    weights = [
                        max(math.exp(max(-700, value - peak)), 1e-300) if value != -math.inf else 0
                        for value in logs
                    ]
                    chosen = rng.choices(candidates, weights=weights, k=1)[0]
            if chosen is None:
                nodes = [
                    node
                    for node in env.component_nodes
                    if any(i not in self.exhausted for i in env.adjacency[node])
                ]
                node = rng.choice(nodes)
                chosen = rng.choice([i for i in env.adjacency[node] if i not in self.exhausted])
            road = env.roads[chosen]
            for _ in range(env.config.max_position_attempts):
                fraction = rng.random()
                p = road_point(road, fraction)
                if env.blocked(p):
                    continue
                self.selection_counts[chosen] += 1
                return p, {"road_id": road["id"], "road_fraction": fraction}
            self.exhausted.add(chosen)


def reachability(children, order):
    reach = [0] * len(children)
    for u in reversed(order):
        for v in children[u]:
            reach[u] |= (1 << v) | reach[v]
    return reach


def generate_parent_relations(m, rng, mean_indegree, max_parents):
    """Return a DAG with no redundant edges, prioritizing that invariant over count.

    A new edge is rejected if it becomes redundant OR makes an existing edge
    redundant. A bipartite fallback supplies denser reduced DAGs when necessary.
    """
    target = round(m * mean_indegree)
    order = list(range(m))
    rng.shuffle(order)
    best = [[] for _ in range(m)]
    best_count = 0
    if target and max_parents:
        candidates = [(order[a], order[b]) for a in range(m) for b in range(a + 1, m)]
        for _ in range(4):
            rng.shuffle(candidates)
            children, parents, edges = [set() for _ in range(m)], [[] for _ in range(m)], []
            reach = [0] * m
            for u, v in candidates:
                if len(parents[v]) >= max_parents or reach[u] & (1 << v):
                    continue
                # Any existing x -> y covered by x -> ... -> u -> v -> ... -> y?
                if any(
                    (x == u or reach[x] & (1 << u)) and (y == v or reach[v] & (1 << y))
                    for x, y in edges
                ):
                    continue
                children[u].add(v)
                parents[v].append(u + 1)
                edges.append((u, v))
                reach = reachability(children, order)
                if len(edges) == target:
                    break
            if len(edges) > best_count:
                best, best_count = parents, len(edges)
            if best_count == target:
                break
        if best_count < target and m > 1:
            split = max(range(1, m), key=lambda k: (m - k) * min(k, max_parents))
            pairs = []
            for child in order[split:]:
                for parent in rng.sample(order[:split], min(split, max_parents)):
                    pairs.append((parent, child))
            rng.shuffle(pairs)
            if min(len(pairs), target) > best_count:
                best = [[] for _ in range(m)]
                for u, v in pairs[:target]:
                    best[v].append(u + 1)
                best_count = min(len(pairs), target)
    for parents in best:
        parents.sort()
    return best


def task_requirement(rng, available, config):
    weights = config.effective_width_weights()[: len(available)]
    widths = list(range(1, len(weights) + 1))
    width = rng.choices(widths, weights=weights, k=1)[0]
    demand = [0] * len(available)
    for dim in rng.sample(range(len(available)), width):
        maximum = min(available[dim], config.max_uavs_per_type)
        demand[dim] = (
            rng.randint(2, maximum)
            if maximum >= 2 and rng.random() < config.multi_uav_probability
            else 1
        )
    return demand


def make_random_instance(city_map, config=None):
    config = config or Config()
    config.validate()
    env = Environment(city_map, config)
    # Independent streams keep positions fixed when duration/DAG settings change.
    streams = [
        random.Random(f"uav-instance-v2:{config.seed}:{label}")
        for label in ("uav", "positions", "sp", "dag", "task_attributes")
    ]
    uav_rng, pos_rng, sp_rng, dag_rng, task_rng = streams
    types = [i % config.l for i in range(config.n)]
    uav_rng.shuffle(types)
    available = [types.count(i) for i in range(config.l)]
    uavs = [
        {
            "Uid": i + 1,
            "Uv": uav_rng.uniform(config.speed_min, config.speed_max),
            "Uc": [int(j == kind) for j in range(config.l)],
            "type_id": kind + 1,
        }
        for i, kind in enumerate(types)
    ]
    for uav in uavs:
        uav.update(
            flight_energy_fields(
                uav["Uv"],
                config.flight_power_w,
                climb_speed_m_s=config.climb_speed_m_s,
                descent_speed_m_s=config.descent_speed_m_s,
                climb_power_ratio=config.climb_power_ratio,
                descent_power_ratio=config.descent_power_ratio,
            )
        )
    mean, cap = config.precedence_parameters()
    parents = generate_parent_relations(config.m, dag_rng, mean, cap)
    sampler = PositionSampler(env, config.task_mode, pos_rng)
    tasks = []
    for i in range(config.m):
        position, meta = sampler.sample()
        duration = task_rng.randint(config.duration_min_minutes, config.duration_max_minutes) * 60
        tasks.append(
            {
                "Tid": i + 1,
                "Tp": position,
                "Et": duration,
                "Tc": task_requirement(task_rng, available, config),
                "Ee": config.execution_power_w * duration,
                "parents": parents[i],
                "position_meta": meta,
            }
        )
    # Sp uses fresh population weights; task evaporation does not bias the depot.
    sp_sampler = PositionSampler(env, config.sp_mode, sp_rng)
    sp, sp_meta = sp_sampler.sample()
    return {
        "schema_version": INSTANCE_SCHEMA_VERSION,
        "model": MODEL_NAME,
        "Sp": sp,
        "Sp_meta": sp_meta,
        "UAV": uavs,
        "tasks": tasks,
    }


def load_city_map(path):
    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("Environment JSON must contain an object")
    return value


def flight_energy_fields(
    speed,
    power=1000.0,
    *,
    climb_speed_m_s=DEFAULT_CLIMB_SPEED_M_S,
    descent_speed_m_s=DEFAULT_DESCENT_SPEED_M_S,
    climb_power_ratio=DEFAULT_CLIMB_POWER_RATIO,
    descent_power_ratio=DEFAULT_DESCENT_POWER_RATIO,
):
    """Generate explicit speeds (m/s), power ratios and energy coefficients (J/m).

    Speed is constant horizontal airspeed; E_horizontal is its no-wind reference
    coefficient. Actual horizontal energy uses power times wind-aware duration.
    Vertical speeds are independent of horizontal airspeed. Ratios are synthetic
    model assumptions, not measured aircraft calibration.
    """
    values = (
        speed,
        power,
        climb_speed_m_s,
        descent_speed_m_s,
        climb_power_ratio,
        descent_power_ratio,
    )
    if any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Flight speeds, power and power ratios must be finite and positive")
    return {
        "flight_power_w": power,
        "E_horizontal": power / speed,
        "climb_speed_m_s": climb_speed_m_s,
        "descent_speed_m_s": descent_speed_m_s,
        "climb_power_ratio": climb_power_ratio,
        "descent_power_ratio": descent_power_ratio,
        "E_climb": climb_power_ratio * power / climb_speed_m_s,
        "E_descent": descent_power_ratio * power / descent_speed_m_s,
    }


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--city-map", "--city_map", type=Path, required=True, help="build_uav_environment JSON"
    )
    p.add_argument("--output", type=Path, required=True, help="Single output JSON path")
    p.add_argument("-f", "--force", action="store_true", help="Overwrite existing instance")
    defaults = Config()
    for key in (
        "m",
        "n",
        "l",
        "seed",
        "max_position_attempts",
        "duration_min_minutes",
        "duration_max_minutes",
        "max_uavs_per_type",
    ):
        p.add_argument("--" + key.replace("_", "-"), type=int, default=getattr(defaults, key))
    for key in (
        "building_buffer_m",
        "integration_step_m",
        "evaporation_factor",
        "speed_min",
        "speed_max",
        "execution_power_w",
        "flight_power_w",
        "multi_uav_probability",
        "climb_speed_m_s",
        "descent_speed_m_s",
        "climb_power_ratio",
        "descent_power_ratio",
    ):
        p.add_argument("--" + key.replace("_", "-"), type=float, default=getattr(defaults, key))
    p.add_argument(
        "--task-mode", choices=("random", "population", "risk"), default=defaults.task_mode
    )
    p.add_argument("--sp-mode", choices=("random", "population"), default=defaults.sp_mode)
    p.add_argument("--precedence-level", choices=tuple(LEVELS), default=defaults.precedence_level)
    p.add_argument(
        "--mean-indegree", type=float, help="Override level's target mean direct indegree"
    )
    p.add_argument("--max-parents", type=int, help="Override level's parent cap")
    p.add_argument(
        "--requirement-width-weights",
        type=float,
        nargs="+",
        default=defaults.requirement_width_weights,
        metavar="WEIGHT",
        help="Relative weights for requiring 1, 2, ... distinct types; normalize and truncate to l. Defaults: l=2: 0.66 0.34; l=3: 0.6 0.3 0.1; l>=4: 0.6 0.15 0.15 0.1",
    )
    return p


def main():
    p = parser()
    args = p.parse_args()
    try:
        output = args.output
        if output.suffix.lower() != ".json":
            output = Path(str(output) + ".json")
        if output.resolve() == args.city_map.resolve():
            raise ValueError("Output must not overwrite the input environment")
        if output.exists() and not args.force:
            raise ValueError(f"Output exists: {output}; use --force to overwrite")
        config = Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__})
        instance = make_random_instance(load_city_map(args.city_map), config)
        instance["environment_ref"] = os.path.relpath(
            args.city_map.resolve(), output.parent.resolve()
        )
        content = json.dumps(instance, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False
            ) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            if args.force:
                temporary.replace(output)
            else:
                # Exclusive publication protects against concurrent writers too.
                os.link(temporary, output)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        print(f"Saved {output}: {config.m} tasks, {config.n} UAVs")
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
