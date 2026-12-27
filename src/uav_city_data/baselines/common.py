"""Shared MUTA encoding, shortest-path oracle, evaluation and search budgets.

Indices in Genome are internal; all public solutions use the dataset's IDs.
Every complete evaluation request counts, including duplicates and failures.
Cache reusable graph, flight and capability data, never complete objective vectors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

import numpy as np

from uav_city_data.core.muta_core import (
    EPS,
    _segment_geometry_with_fixed_layer,
    _horizontal_flight_times,
    build_from_dataset_instance,
    evaluate_solution,
)
from .shortest_paths import astar_shortest_path, build_graphs
from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, RESULT_SCHEMA_VERSION, MODEL_NAME
from .types import BaselineResult, ProgressCallback, SearchBudget

OBJECTIVES = ("F1_makespan", "F2_total_energy", "F3_total_risk")


@dataclass(frozen=True)
class Genome:
    order: tuple[int, ...]
    masks: tuple[int, ...]  # indexed by task, not by position in order
    high_masks: tuple[int, ...]  # per-task UAV bits; 1 = high, 0 = low
    return_high_mask: int = 0  # independent per-UAV return layer; 1 = high


@dataclass(frozen=True)
class Individual:
    genome: Genome
    values: tuple[float, float, float]
    feasible: bool


def dominates(a, b):
    # Search individuals store three Python floats. Avoid allocating two
    # arrays per comparison while retaining strict Pareto dominance.
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 3:
        return bool(
            a[0] <= b[0]
            and a[1] <= b[1]
            and a[2] <= b[2]
            and (a[0] < b[0] or a[1] < b[1] or a[2] < b[2])
        )
    return bool(np.all(np.asarray(a) <= b) and np.any(np.asarray(a) < b))


def _finite_flight(values):
    """Flight metrics always contain duration, energy and risk in that order."""
    return math.isfinite(values[0]) and math.isfinite(values[1]) and math.isfinite(values[2])


class Archive:
    """Unbounded nondominated archive; one representative per objective vector."""

    def __init__(self):
        self.items = []

    def add(self, individual):
        if not individual.feasible:
            return False
        if any(
            x.values == individual.values or dominates(x.values, individual.values)
            for x in self.items
        ):
            return False
        self.items = [x for x in self.items if not dominates(individual.values, x.values)]
        self.items.append(individual)
        return True


class BudgetExhausted(Exception):
    pass


class SearchRun:
    def __init__(self, problem, budget, seed, progress: ProgressCallback | None = None):
        self.problem, self.budget, self.seed = problem, budget, seed
        if progress is not None and not callable(progress):
            raise TypeError("progress must be callable or None")
        self.progress = progress
        self.rng = np.random.default_rng(seed)
        self.started = perf_counter()
        self.evaluations = self.feasible_evaluations = 0
        self.archive = Archive()
        self.history = []
        self.iterations = 0
        self.diagnostics = {}

    @property
    def elapsed(self):
        return perf_counter() - self.started

    def check(self):
        if (
            self.budget.max_evaluations is not None
            and self.evaluations >= self.budget.max_evaluations
        ):
            raise BudgetExhausted
        if self.budget.max_seconds is not None and self.elapsed >= self.budget.max_seconds:
            raise BudgetExhausted

    def evaluate(self, genome):
        """Charge one returned candidate assessment, including an infeasible result."""
        self.check()
        genome = self.problem.repair_layers(genome, self.check)
        values = self.problem.objectives(genome, check=self.check)
        self.evaluations += 1
        valid = bool(np.isfinite(values).all())
        individual = Individual(genome, tuple(map(float, values)), valid)
        self.feasible_evaluations += int(valid)
        if self.archive.add(individual):
            # An event log reconstructs every historical nondominated front without
            # copying an ever-growing front at every evaluation.
            self.history.append(
                {
                    "evaluations": self.evaluations,
                    "seconds": self.elapsed,
                    "added": individual.values,
                    "archive_size": len(self.archive.items),
                }
            )
        self.notify("evaluation")
        return individual

    def notify(self, event, *, seconds=None):
        if self.progress is not None:
            self.progress(
                {
                    "event": event,
                    "evaluations": self.evaluations,
                    "feasible_evaluations": self.feasible_evaluations,
                    "iterations": self.iterations,
                    "seconds": self.elapsed if seconds is None else seconds,
                    "pareto_size": len(self.archive.items),
                }
            )

    def result(self, algorithm, config) -> BaselineResult:
        elapsed = self.elapsed  # exclude output materialization and validation
        stop = (
            "evaluations"
            if self.budget.max_evaluations is not None
            and self.evaluations >= self.budget.max_evaluations
            else "time"
        )
        solutions = []
        for individual in sorted(self.archive.items, key=lambda x: x.values):
            solution = self.problem.materialize(individual.genome)
            checked = evaluate_solution(
                solution,
                self.problem.tasks,
                self.problem.uavs,
                self.problem.graphs.environment,
                self.problem.sp,
            )
            actual = np.array([checked[name] for name in OBJECTIVES])
            if not checked["_feasible"] or not np.allclose(
                actual, individual.values, rtol=1e-10, atol=1e-7
            ):
                raise RuntimeError("Cached search evaluation disagrees with muta_core")
            solutions.append(
                {
                    **checked,
                    "objectives": actual,
                    "total_horizontal_length": self.problem.total_length(individual.genome),
                }
            )
        self.notify("finished", seconds=elapsed)
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "instance_schema_version": INSTANCE_SCHEMA_VERSION,
            "model": MODEL_NAME,
            "algorithm": algorithm,
            "seed": self.seed,
            "config": asdict(config),
            "evaluation_policy": {
                "return_to_start": True,
                "return_in_makespan": False,
                "return_departure": "after_own_last_task",
                "return_layer": "independently_optimized",
                "execution_energy_allocation": "equal_coalition_shares",
            },
            "budget": asdict(self.budget),
            "objective_names": OBJECTIVES,
            "effective_uav_parameters": {
                uid: {
                    name: getattr(uav, name)
                    for name in (
                        "Uv",
                        "flight_power_w",
                        "climb_speed_m_s",
                        "descent_speed_m_s",
                        "climb_power_ratio",
                        "descent_power_ratio",
                        "E_horizontal",
                        "E_climb",
                        "E_descent",
                    )
                }
                for uid, uav in self.problem.uavs.items()
            },
            "evaluations": self.evaluations,
            "feasible_evaluations": self.feasible_evaluations,
            "iterations": self.iterations,
            "search_seconds": elapsed,
            "stop_reason": stop,
            "pareto_front": np.array(
                [x.values for x in sorted(self.archive.items, key=lambda x: x.values)]
            ).reshape(-1, 3),
            "solutions": solutions,
            "history": self.history,
            "diagnostics": {
                **self.diagnostics,
                "route_queries": self.problem.route_queries,
                "cached_routes": len(self.problem.routes),
            },
        }


class PathOracle:
    """Deterministic per-layer routes and UAV-independent flight integrals.

    Every solve owns a cold oracle. No schedule or complete objective vector
    is cached; callers may only share immutable planning graphs.
    """

    def __init__(self, graphs, task_ids):
        self.graphs, self.task_ids = graphs, tuple(task_ids)
        self.routes, self.geometry = {}, {}
        self._heuristics = {"low": {}, "high": {}}

    def route(self, source, target, layer=None, check=None):
        key = int(source), int(target), layer
        if key not in self.routes:
            if check:
                check()
            if layer is None:
                candidates = [self.route(source, target, name, check) for name in ("low", "high")]
                candidates = [route for route in candidates if route is not None]
                self.routes[key] = (
                    min(candidates, key=lambda r: (r["length"], r["layer"] == "high"))
                    if candidates
                    else None
                )
            else:
                start = "Sp" if source == -1 else f"T{self.task_ids[source]}"
                end = "Sp" if target == -1 else f"T{self.task_ids[target]}"
                self.routes[key] = astar_shortest_path(
                    getattr(self.graphs, layer),
                    start,
                    end,
                    _heuristic_cache=self._heuristics[layer],
                )
        return self.routes[key]

    def integrals(self, source, target, layer=None, check=None):
        route = self.route(source, target, layer, check)
        if route is None:
            return None
        key = int(source), int(target), route["layer"]
        if key not in self.geometry:
            if check:
                check()
            self.geometry[key] = _segment_geometry_with_fixed_layer(
                route["path"], route["layer"], self.graphs.environment
            )
        return self.geometry[key]


class AssignmentProblem:
    """One instance and one cold oracle per search; graphs can be shared read-only.

    Cached route metrics exactly use muta_core's flight integrator. Scheduling
    uses the same fixed task duration, synchronization and energy accounting.
    Final archived solutions are independently checked by evaluate_solution.
    """

    def __init__(
        self,
        instance,
        city_map,
        *,
        prebuilt_graphs=None,
        grid_step=10.0,
        building_buffer_m=1.0,
        low_building_buffer_m=0.0,
        exclude_boundary_buildings=True,
        height_margin_m=2.0,
        max_turn_deg=45.0,
        min_turn_radius_m=10.0,
    ):
        self.tasks, self.uavs, self.sp = build_from_dataset_instance(instance)
        self.task_ids, self.uav_ids = tuple(sorted(self.tasks)), tuple(sorted(self.uavs))
        self.m, self.n = len(self.tasks), len(self.uavs)
        if not self.m or not self.n:
            raise ValueError("Task allocation requires tasks and UAVs")
        self.task_index = {tid: i for i, tid in enumerate(self.task_ids)}
        self.parents = tuple(
            frozenset(self.task_index[p] for p in self.tasks[tid].parents) for tid in self.task_ids
        )
        self.capabilities = np.vstack([self.uavs[uid].Uc for uid in self.uav_ids])
        self.demands = np.vstack([self.tasks[tid].Tc for tid in self.task_ids])
        if np.any(self.capabilities.sum(axis=0) + EPS < self.demands):
            raise ValueError("Fleet cannot meet task capability requirements")
        self.durations = np.array([self.tasks[tid].Et for tid in self.task_ids])
        self.execution_energy = np.array([self.tasks[tid].Ee for tid in self.task_ids])
        # Detect cycles before any graph or search work.
        self.repair_order(tuple(range(self.m)))
        metadata = {"Sp": instance.get("Sp_meta", {})}
        metadata.update({f"T{x['Tid']}": x.get("position_meta", {}) for x in instance["tasks"]})
        self.graphs = prebuilt_graphs or build_graphs(
            city_map,
            self.tasks,
            self.sp,
            position_metadata=metadata,
            grid_step=grid_step,
            building_buffer_m=building_buffer_m,
            low_building_buffer_m=low_building_buffer_m,
            exclude_boundary_buildings=exclude_boundary_buildings,
            height_margin_m=height_margin_m,
            max_turn_deg=max_turn_deg,
            min_turn_radius_m=min_turn_radius_m,
        )
        for label, point in {
            "Sp": self.sp,
            **{f"T{tid}": self.tasks[tid].Tp for tid in self.task_ids},
        }.items():
            for graph in (self.graphs.low, self.graphs.high):
                if label not in graph.labels or not np.allclose(
                    graph.positions[graph.labels[label]], point, rtol=0, atol=1e-6
                ):
                    raise ValueError("Prebuilt graphs do not match instance positions")
        self.oracle = PathOracle(self.graphs, self.task_ids)
        self.routes, self.metrics = self.oracle.routes, {}
        self.route_queries = 0
        self._members = {}
        self._speeds = np.array([self.uavs[uid].Uv for uid in self.uav_ids])
        self._powers = np.array([self.uavs[uid].flight_power_w for uid in self.uav_ids])
        self._climb_speeds = np.array([self.uavs[uid].climb_speed_m_s for uid in self.uav_ids])
        self._descent_speeds = np.array([self.uavs[uid].descent_speed_m_s for uid in self.uav_ids])
        self._energy = np.array(
            [
                [getattr(self.uavs[uid], name) for name in ("E_horizontal", "E_climb", "E_descent")]
                for uid in self.uav_ids
            ]
        )

    def members(self, mask):
        mask = int(mask)
        if mask not in self._members:
            self._members[mask] = np.array(
                [u for u in range(self.n) if mask & (1 << u)], dtype=np.intp
            )
        return self._members[mask]

    def capable(self, task, mask):
        if not 0 < mask < 1 << self.n:
            return False
        # Fleet and requirements are fixed for one solve. Keep the same member
        # order and reduction as the single-task check, including its EPS.
        if not hasattr(self, "_coverage"):
            self._coverage = {}
        covered = self._coverage.get(mask)
        if covered is None:
            total = self.capabilities[self.members(mask)].sum(axis=0) + EPS
            covered = self._coverage[mask] = np.all(total >= self.demands, axis=1)
        return bool(covered[task])

    def repair_order(self, order):
        pending, done, repaired = list(order), set(), []
        if len(pending) != self.m or set(pending) != set(range(self.m)):
            raise ValueError("Task order must be a permutation")
        while pending:
            for offset, task in enumerate(pending):
                if self.parents[task] <= done:
                    repaired.append(task)
                    done.add(task)
                    pending.pop(offset)
                    break
            else:
                raise ValueError("Task precedence graph contains a cycle")
        return tuple(repaired)

    def random_genome(self, rng):
        order = self.repair_order(tuple(map(int, rng.permutation(self.m))))
        masks = []
        for task in range(self.m):
            mask = 0
            for uav in rng.permutation(self.n):
                mask |= 1 << int(uav)
                if self.capable(task, mask):
                    break
            masks.append(mask)
        high = tuple(
            sum(1 << int(u) for u in np.flatnonzero(rng.random(self.n) < 0.5))
            for _ in range(self.m)
        )
        return_high = sum(1 << int(u) for u in np.flatnonzero(rng.random(self.n) < 0.5))
        return Genome(order, tuple(masks), high, return_high)

    def repair_layers(self, genome, check=None):
        if len(genome.high_masks) != self.m:
            raise ValueError("Joint-layer genomes require one UAV layer mask per task")
        high, previous = list(genome.high_masks), [-1] * self.n
        for task in genome.order:
            if check:
                check()
            for uav in self.members(genome.masks[task]):
                layer = "high" if high[task] & (1 << int(uav)) else "low"
                if not _finite_flight(self.flight(previous[uav], task, uav, check, layer=layer)):
                    other = "low" if layer == "high" else "high"
                    if _finite_flight(self.flight(previous[uav], task, uav, check, layer=other)):
                        high[task] ^= 1 << int(uav)
                previous[uav] = task
        return_high = genome.return_high_mask
        for uav, source in enumerate(previous):
            if source < 0:
                return_high &= ~(1 << uav)
                continue
            layer = "high" if return_high & (1 << uav) else "low"
            if not _finite_flight(self.return_flight(source, uav, check, layer=layer)):
                other = "low" if layer == "high" else "high"
                if _finite_flight(self.return_flight(source, uav, check, layer=other)):
                    return_high ^= 1 << uav
        return Genome(genome.order, genome.masks, tuple(high), return_high)

    def last_tasks(self, genome):
        last = np.full(self.n, -1, dtype=int)
        for task in genome.order:
            last[self.members(genome.masks[task])] = task
        return last

    def return_flight(self, source, uav, check=None, *, layer):
        """Return metrics [duration, energy, risk], with zero cost already at Sp."""
        if source < 0 or np.array_equal(self.tasks[self.task_ids[source]].Tp, self.sp):
            return np.zeros(3)
        return self.flight(source, -1, uav, check, layer=layer)

    def return_costs(self, genome, check=None):
        costs = np.zeros(3)
        for uav, source in enumerate(self.last_tasks(genome)):
            if check:
                check()
            layer = "high" if genome.return_high_mask & (1 << uav) else "low"
            metric = self.return_flight(source, uav, check, layer=layer)
            if not np.isfinite(metric).all():
                return np.full(3, np.inf)
            costs[1:] += metric[1:]  # Mandatory return never contributes to F1.
        return costs

    def repair_mask(self, task, mask, rng):
        if self.capable(task, mask):
            return mask
        for uav in rng.permutation(self.n):
            mask |= 1 << int(uav)
            if self.capable(task, mask):
                return mask
        raise ValueError("No capable alliance")

    def route(self, source, target, check=None, *, layer=None):
        size = len(self.oracle.routes)
        route = self.oracle.route(source, target, layer, check)
        self.route_queries += len(self.oracle.routes) - size
        return route

    def flight(self, source, target, uav, check=None, *, layer=None):
        key = int(source), int(target), layer
        if key not in self.metrics:
            self.route(source, target, check, layer=layer)
            geometry = self.oracle.integrals(source, target, layer, check)
            if geometry is None:
                self.metrics[key] = np.full((self.n, 3), np.inf)
            else:
                d, a, z = [geometry[name] for name in ("distance_m", "ascent_m", "descent_m")]
                horizontal_time = _horizontal_flight_times(geometry, self._speeds)
                time = horizontal_time + a / self._climb_speeds + z / self._descent_speeds
                energy = (
                    self._powers * horizontal_time + self._energy[:, 1] * a + self._energy[:, 2] * z
                )
                self.metrics[key] = np.column_stack(
                    (time, energy, np.full(self.n, geometry["risk"]))
                )
                self.metrics[key][~np.isfinite(horizontal_time)] = np.inf
        return self.metrics[key][uav]

    def initial_state(self):
        return np.zeros(self.n), np.full(self.n, -1, dtype=int), np.zeros(self.m), np.zeros(3)

    def increment(self, task, members, state, check=None, *, high_mask=0):
        available, previous, finish, values = state
        metrics = np.array(
            [
                self.flight(
                    previous[u],
                    task,
                    u,
                    check,
                    layer="high" if high_mask & (1 << int(u)) else "low",
                )
                for u in members
            ]
        )
        if not np.isfinite(metrics).all():
            return np.full(3, np.inf), math.inf
        parent_finish = max((finish[p] for p in self.parents[task]), default=0.0)
        end = max(float(np.max(available[members] + metrics[:, 0])), parent_finish)
        end += self.durations[task]
        # Preserve max(0.0, nan) == 0.0 for an already infeasible prefix,
        # without evaluating inf - inf. Do not alter its state or stop early.
        makespan_increment = end - values[0] if end > values[0] else 0.0
        return (
            np.array(
                [
                    makespan_increment,
                    metrics[:, 1].sum() + self.execution_energy[task],
                    metrics[:, 2].sum(),
                ]
            ),
            end,
        )

    def assign(self, task, members, state, check=None, *, high_mask=0):
        increment, end = self.increment(task, members, state, check, high_mask=high_mask)
        state[0][members], state[1][members], state[2][task] = end, task, end
        state[3][:] += increment
        return increment

    def objectives(self, genome, check=None):
        if (
            len(genome.masks) != self.m
            or len(genome.order) != self.m
            or set(genome.order) != set(range(self.m))
            or (
                len(genome.high_masks) != self.m
                or any(not 0 <= mask < 1 << self.n for mask in genome.high_masks)
            )
            or not 0 <= genome.return_high_mask < 1 << self.n
        ):
            return np.full(3, np.inf)
        state, done = self.initial_state(), set()
        for task in genome.order:
            if check:
                check()
            mask = genome.masks[task]
            if not self.parents[task] <= done or not self.capable(task, mask):
                return np.full(3, np.inf)
            self.assign(task, self.members(mask), state, check, high_mask=genome.high_masks[task])
            if not np.isfinite(state[3]).all():
                return np.full(3, np.inf)
            done.add(task)
        return state[3] + self.return_costs(genome, check)

    def materialize(self, genome):
        solution = {"task_alliances": [], "uav_paths": {uid: [] for uid in self.uav_ids}}
        previous = [-1] * self.n
        for task in genome.order:
            tid, members = self.task_ids[task], self.members(genome.masks[task])
            solution["task_alliances"].append((tid, np.array([self.uav_ids[u] for u in members])))
            for uav in members:
                source = previous[uav]
                layer = "high" if genome.high_masks[task] & (1 << int(uav)) else "low"
                route = self.route(source, task, layer=layer)
                solution["uav_paths"].setdefault(self.uav_ids[uav], []).append(
                    {
                        "Start": "Sp" if source == -1 else self.task_ids[source],
                        "End": tid,
                        "kind": "task",
                        "layer": route["layer"],
                        "path": route["path"].copy(),
                    }
                )
                previous[uav] = task
        for uav, source in enumerate(previous):
            if source < 0:
                continue
            layer = "high" if genome.return_high_mask & (1 << uav) else "low"
            if np.array_equal(self.tasks[self.task_ids[source]].Tp, self.sp):
                path = self.sp[None, :].copy()
            else:
                route = self.route(source, -1, layer=layer)
                path = route["path"].copy()
            solution["uav_paths"][self.uav_ids[uav]].append(
                {
                    "Start": self.task_ids[source],
                    "End": "Sp",
                    "kind": "return",
                    "layer": layer,
                    "path": path,
                }
            )
        return solution

    def total_length(self, genome):
        previous, length = [-1] * self.n, 0.0
        for task in genome.order:
            for uav in self.members(genome.masks[task]):
                layer = "high" if genome.high_masks[task] & (1 << int(uav)) else "low"
                length += self.route(previous[uav], task, layer=layer)["length"]
                previous[uav] = task
        for uav, source in enumerate(previous):
            if source < 0 or np.array_equal(self.tasks[self.task_ids[source]].Tp, self.sp):
                continue
            layer = "high" if genome.return_high_mask & (1 << uav) else "low"
            length += self.route(source, -1, layer=layer)["length"]
        return float(length)


def select_alliance(run, task, state, trail, pick):
    """Build a capable coalition; pick chooses among remaining (UAV, layer) pairs.

    Each candidate row contains the schedule increments for the entire tentative
    coalition, including its previously selected members. The shared schedule
    is updated by the caller only after the coalition is complete.
    """
    problem = run.problem
    available, previous, finish, values = state
    flights = np.array(
        [
            problem.flight(previous[u], task, u, run.check, layer=layer)
            for u in range(problem.n)
            for layer in ("low", "high")
        ]
    )
    allowed = np.ones(2 * problem.n, dtype=bool)
    members, mask, high_mask = [], 0, 0
    latest = max((finish[p] for p in problem.parents[task]), default=0.0)
    energy = risk = 0.0
    while not mask or not problem.capable(task, mask):
        run.check()
        options = np.flatnonzero(allowed)
        vehicles = options // 2
        costs = flights[options]
        end = np.maximum(available[vehicles] + costs[:, 0], latest) + problem.durations[task]
        makespan = np.full_like(end, np.inf)
        if np.isfinite(values[0]):
            makespan = np.maximum(end - values[0], 0)
        elif np.isposinf(values[0]):
            # A finite completion cannot increase an already infinite makespan.
            makespan[np.isfinite(end)] = 0
        increments = np.column_stack(
            (makespan, energy + costs[:, 1] + problem.execution_energy[task], risk + costs[:, 2])
        )
        selected = pick(trail[vehicles, options % 2], increments, np.isfinite(costs).all(axis=1))
        option = int(options[selected])
        uav, layer = divmod(option, 2)
        members.append(uav)
        mask |= 1 << uav
        high_mask |= layer << uav
        allowed[2 * uav : 2 * uav + 2] = False
        latest = max(latest, available[uav] + flights[option, 0])
        energy += flights[option, 1]
        risk += flights[option, 2]
    return np.array(members), mask, high_mask


def select_return_layers(problem, genome, trail, rng, alpha, beta, q0, check, weights):
    """Independent return decisions after an ant's task/coalition construction.

    Weights select the colony's objective or the ant's scaled decomposition.
    F1's return increment is zero; infeasible options have zero desirability.
    """
    selected = 0
    for uav, source in enumerate(problem.last_tasks(genome)):
        if source < 0:
            continue
        check()
        metric = np.array(
            [problem.return_flight(source, uav, check, layer=layer) for layer in ("low", "high")]
        )
        valid = np.isfinite(metric).all(axis=1)
        costs = np.column_stack((np.zeros(2), metric[:, 1:]))
        eta = np.zeros(2)
        eta[valid] = 1 / (1 + costs[valid] @ weights)
        if choose(rng, trail[uav], eta, alpha, beta, q0):
            selected |= 1 << uav
    return Genome(genome.order, genome.masks, genome.high_masks, selected)


def choose(rng, pheromone, heuristic, alpha, beta, q0):
    """Pseudo-random proportional rule, evaluated in log space."""
    logs = alpha * np.log(np.maximum(pheromone, 1e-300))
    logs += beta * np.log(np.maximum(heuristic, 1e-300))
    finite = np.isfinite(logs)
    if not finite.any():
        return int(rng.integers(len(logs)))
    logs = np.where(finite, logs, -np.inf)
    if rng.random() <= q0:
        best = np.flatnonzero(logs == logs.max())
        return int(rng.choice(best))
    weights = np.exp(logs - logs.max())
    return int(rng.choice(len(weights), p=weights / weights.sum()))


def probability(value, name):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


def positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive")
