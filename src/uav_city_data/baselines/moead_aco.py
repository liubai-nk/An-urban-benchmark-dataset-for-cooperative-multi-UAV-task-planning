"""Ke, Zhang & Battiti (2013) MOEA/D-ACO adapted to precedence MUTA.

Retains grouped trails, private incumbent bonus,
archive-only deposits, bounded trails and exclusive neighborhood replacement.
Uses MPMO-ACS distance and dynamic schedule-increment heuristics, weighted by
each ant's decomposition vector with fixed historical objective scales.
Each ant grows each coalition one (UAV, layer) decision at a time.
"""

from dataclasses import dataclass, replace

import numpy as np

from .common import (
    AssignmentProblem,
    BudgetExhausted,
    Genome,
    SearchBudget,
    SearchRun,
    choose,
    positive,
    probability,
    select_alliance,
    select_return_layers,
)
from .types import BaselineResult, ProgressCallback


@dataclass(frozen=True)
class MOEADACOConfig:
    weight_divisions: int = 8  # C(H+2, 2) = 45 ants
    group_divisions: int = 2  # six representative vectors
    neighborhood_size: int = 10
    alpha: float = 1.0
    beta: float = 2.0
    q0: float = 0.9
    persistence: float = 0.95
    delta_fraction: float = 0.05
    epsilon: float | None = None  # None selects tau_min / tau_max = 1 / (2 * task_count).
    decomposition: str = "tchebycheff"
    # Rounded equal-city medians of historical reference-front medians.
    # Evidence: configs/baselines/moead_aco_scale_calibration.json.
    objective_scale: tuple[float, float, float] = (30_000.0, 20_000_000.0, 60_000.0)

    def __post_init__(self):
        for name in ("weight_divisions", "group_divisions", "neighborhood_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.group_divisions > self.weight_divisions:
            raise ValueError("group_divisions cannot exceed weight_divisions")
        for name in ("alpha", "beta"):
            positive(getattr(self, name), name)
        for name in ("q0", "persistence"):
            probability(getattr(self, name), name)
        if self.persistence >= 1:
            raise ValueError("Require persistence < 1")
        if self.epsilon is not None and (
            isinstance(self.epsilon, bool) or not 0 < self.epsilon <= 1
        ):
            raise ValueError("epsilon must be None or in (0, 1]")
        if not np.isfinite(self.delta_fraction) or self.delta_fraction < 0:
            raise ValueError("delta_fraction must be nonnegative")
        if self.decomposition not in {"tchebycheff", "weighted_sum"}:
            raise ValueError("Unknown decomposition")
        if len(self.objective_scale) != 3:
            raise ValueError("objective_scale must contain three values")
        for value in self.objective_scale:
            positive(value, "objective_scale")


def simplex_weights(divisions):
    return (
        np.array(
            [
                (i, j, divisions - i - j)
                for i in range(divisions + 1)
                for j in range(divisions - i + 1)
            ],
            dtype=float,
        )
        / divisions
    )


def scalarize(values, weights, ideal, config):
    values, scale = np.asarray(values), np.asarray(config.objective_scale)
    if not np.isfinite(values).all():
        return np.inf
    if config.decomposition == "weighted_sum":
        return float(np.sum(weights * values / scale))
    return float(np.max(weights * (values - ideal) / scale))


ALLIANCE_POLICY = "incremental_uav_layer_v1"
HEURISTIC_POLICY = "weighted_joint_increments_v1"


def _increment_heuristic(costs, weight):
    """MPMO-ACS 1/(1+increment), with the ant's scaled objective weights."""
    costs = np.asarray(costs)
    eta = np.zeros(len(costs))
    finite = np.isfinite(costs).all(axis=1)
    eta[finite] = 1 / (1 + costs[finite] @ weight)
    return eta


def _construct(run, weight, current, task_trail, member_trail, tau_max, config):
    problem, rng = run.problem, run.rng
    remembered = set(zip((-1,) + current.order[:-1], current.order)) if current else set()
    previous, done, order, masks = -1, set(), [], [0] * problem.m
    high_masks, state = [0] * problem.m, problem.initial_state()
    delta = config.delta_fraction * tau_max
    weight = weight * problem.m / np.array(config.objective_scale)

    def pick_member(trail, increments, reachable):
        eta = _increment_heuristic(increments, weight)
        eta[~reachable] = 0
        return choose(rng, trail, eta, config.alpha, config.beta, config.q0)

    while len(done) < problem.m:
        run.check()
        ready = [t for t in range(problem.m) if t not in done and problem.parents[t] <= done]
        routes = [problem.route(previous, task, run.check) for task in ready]
        eta = np.array(
            [0.0 if route is None else 1 / max(route["length"], 1e-12) for route in routes]
        )
        trails = task_trail[previous + 1, np.array(ready) + 1].copy()
        trails += delta * np.array([(previous, t) in remembered for t in ready])
        task = ready[choose(rng, trails, eta, config.alpha, config.beta, config.q0)]
        trail = member_trail[task]
        if current is not None:
            trail = trail.copy()
            for uav in problem.members(current.masks[task]):
                layer = int(bool(current.high_masks[task] & (1 << int(uav))))
                trail[uav, layer] += delta
        members, masks[task], high_masks[task] = select_alliance(
            run, task, state, trail, pick_member
        )
        problem.assign(task, members, state, run.check, high_mask=high_masks[task])
        done.add(task)
        order.append(task)
        previous = task
    genome = Genome(tuple(order), tuple(masks), tuple(high_masks))
    trail = member_trail[problem.m]
    if current is not None:
        trail = trail.copy()
        for uav, source in enumerate(problem.last_tasks(current)):
            if source >= 0:
                layer = int(bool(current.return_high_mask & (1 << uav)))
                trail[uav, layer] += delta
    return select_return_layers(
        problem, genome, trail, rng, config.alpha, config.beta, config.q0, run.check, weight
    )


def replace_neighbors(current, generated, neighborhoods, weights, ideal, config):
    """Each newly generated ant solution can replace at most one incumbent."""
    used = set()
    current = list(current)
    for i in range(len(current)):
        candidates = [
            int(j)
            for j in neighborhoods[i]
            if int(j) not in used and int(j) < len(generated) and generated[int(j)].feasible
        ]
        if not candidates:
            continue
        best = min(
            candidates, key=lambda j: scalarize(generated[j].values, weights[i], ideal, config)
        )
        if scalarize(generated[best].values, weights[i], ideal, config) < scalarize(
            current[i].values, weights[i], ideal, config
        ):
            current[i] = generated[best]
            used.add(best)
    return current


def solve(
    instance: dict,
    city_map: dict,
    *,
    config: MOEADACOConfig | None = None,
    budget: SearchBudget | None = None,
    seed: int = 0,
    prebuilt_graphs=None,
    progress: ProgressCallback | None = None,
    **graph_options,
) -> BaselineResult:
    config, budget = config or MOEADACOConfig(), budget or SearchBudget()
    problem = AssignmentProblem(
        instance, city_map, prebuilt_graphs=prebuilt_graphs, **graph_options
    )
    # Resolve once per instance. Keep the caller's config reusable across task counts.
    epsilon = config.epsilon
    if epsilon is None:
        epsilon = 1.0 / (2 * problem.m)
        config = replace(config, epsilon=epsilon)
        epsilon_policy = "task_count"
    else:
        epsilon_policy = "fixed"
    run = SearchRun(problem, budget, seed, progress)
    run.diagnostics.update(
        alliance_selection=ALLIANCE_POLICY,
        heuristic_policy=HEURISTIC_POLICY,
        epsilon_policy=epsilon_policy,
        task_count=problem.m,
        heuristic_increment_scale=(np.array(config.objective_scale) / problem.m).tolist(),
    )
    try:
        weights, representatives = (
            simplex_weights(config.weight_divisions),
            simplex_weights(config.group_divisions),
        )
        groups = np.argmin(np.linalg.norm(weights[:, None] - representatives, axis=2), axis=1)
        neighborhoods = np.argsort(
            np.linalg.norm(weights[:, None] - weights, axis=2), axis=1, kind="stable"
        )[:, : config.neighborhood_size]
        # Self must be present even for a truncated tied neighborhood.
        for ant, neighbors in enumerate(neighborhoods):
            if ant not in neighbors:
                neighbors[-1] = ant
        task_trails = np.ones((len(representatives), problem.m + 1, problem.m + 1))
        layer_trails = np.ones((len(representatives), problem.m + 1, problem.n, 2))
        tau_max = 1.0
        current = []
        for ant, group in enumerate(groups):
            run.check()
            genome = _construct(
                run, weights[ant], None, task_trails[group], layer_trails[group], tau_max, config
            )
            current.append(run.evaluate(genome))
        if run.archive.items:
            ideal = np.min([x.values for x in run.archive.items], axis=0)
        else:
            ideal = np.zeros(3)
        while True:
            generated, admitted = [], []
            for ant, incumbent in enumerate(current):
                run.check()
                group = int(groups[ant])
                genome = _construct(
                    run,
                    weights[ant],
                    incumbent.genome,
                    task_trails[group],
                    layer_trails[group],
                    tau_max,
                    config,
                )
                individual = run.evaluate(genome)
                generated.append(individual)
                # Record actual admissions, not all nondominated duplicates.
                if run.history and run.history[-1]["evaluations"] == run.evaluations:
                    admitted.append((ant, individual))
                if individual.feasible:
                    ideal = np.minimum(ideal, individual.values)
            task_trails *= config.persistence
            layer_trails *= config.persistence
            archived = {x.values for x in run.archive.items}
            admitted = [(ant, x) for ant, x in admitted if x.values in archived]
            for ant, individual in admitted:
                group = int(groups[ant])
                amount = 1 / max(scalarize(individual.values, weights[ant], ideal, config), 1e-12)
                previous = -1
                for task in individual.genome.order:
                    task_trails[group, previous + 1, task + 1] += amount
                    for uav in problem.members(individual.genome.masks[task]):
                        layer = int(bool(individual.genome.high_masks[task] & (1 << int(uav))))
                        layer_trails[group, task, uav, layer] += amount
                    previous = task
                for u, source in enumerate(problem.last_tasks(individual.genome)):
                    if source >= 0:
                        layer = int(bool(individual.genome.return_high_mask & (1 << u)))
                        layer_trails[group, problem.m, u, layer] += amount
            scalars = [
                scalarize(x.values, w, ideal, config)
                for x, w in zip(generated, weights)
                if x.feasible
            ]
            g_min = max(min(scalars, default=1.0), 1e-12)
            tau_max = (len(admitted) + 1) / ((1 - config.persistence) * g_min)
            lower = epsilon * tau_max
            np.clip(task_trails, lower, tau_max, out=task_trails)
            np.clip(layer_trails, lower, tau_max, out=layer_trails)
            current = replace_neighbors(current, generated, neighborhoods, weights, ideal, config)
            run.iterations += 1
    except BudgetExhausted:
        pass
    return run.result("moead_aco", config)
