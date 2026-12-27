"""Deb et al. NSGA-II with a discrete, precedence-feasible MUTA encoding."""

from dataclasses import dataclass

import numpy as np

from .common import (
    AssignmentProblem,
    BudgetExhausted,
    Genome,
    SearchBudget,
    SearchRun,
    dominates,
    probability,
)

from .types import BaselineResult, ProgressCallback


@dataclass(frozen=True)
class NSGA2Config:
    population_size: int = 100
    crossover_rate: float = 0.9
    order_mutation_rate: float = 0.2
    bit_mutation_rate: float | None = None  # default 1/(tasks * UAVs)
    return_layer_mutation_rate: float | None = None  # default 1/UAVs

    def __post_init__(self):
        if not isinstance(self.population_size, int) or self.population_size < 2:
            raise ValueError("population_size must be an integer >= 2")
        for name in ("crossover_rate", "order_mutation_rate"):
            probability(getattr(self, name), name)
        if self.bit_mutation_rate is not None:
            probability(self.bit_mutation_rate, "bit_mutation_rate")
        if self.return_layer_mutation_rate is not None:
            probability(self.return_layer_mutation_rate, "return_layer_mutation_rate")


def nondominated_sort(population):
    """Fast nondominated sorting, with feasible solutions ahead of infeasible."""
    dominates_set = [[] for _ in population]
    counts = np.zeros(len(population), dtype=int)
    for i, x in enumerate(population):
        for j in range(i + 1, len(population)):
            y = population[j]
            x_wins = (x.feasible and not y.feasible) or (
                x.feasible == y.feasible and dominates(x.values, y.values)
            )
            y_wins = (y.feasible and not x.feasible) or (
                x.feasible == y.feasible and dominates(y.values, x.values)
            )
            if x_wins:
                dominates_set[i].append(j)
                counts[j] += 1
            elif y_wins:
                dominates_set[j].append(i)
                counts[i] += 1
    fronts, current = [], list(map(int, np.flatnonzero(counts == 0)))
    while current:
        fronts.append(current)
        following = []
        for i in current:
            for j in dominates_set[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    following.append(j)
        current = following
    return fronts


def crowding_distance(values):
    values = np.asarray(values, dtype=float)
    size = len(values)
    distances = np.zeros(size)
    if size <= 2:
        return np.full(size, np.inf)
    for objective in range(3):
        if not np.isfinite(values[:, objective]).all():
            continue
        order = np.argsort(values[:, objective], kind="stable")
        span = values[order[-1], objective] - values[order[0], objective]
        # A constant/invalid objective gives no diversity information.
        if not np.isfinite(span) or span <= 0:
            continue
        distances[order[[0, -1]]] = np.inf
        distances[order[1:-1]] += (
            values[order[2:], objective] - values[order[:-2], objective]
        ) / span
    return distances


def rank_and_crowding(population):
    fronts = nondominated_sort(population)
    ranks, distances = np.zeros(len(population), dtype=int), np.zeros(len(population))
    for rank, front in enumerate(fronts):
        ranks[front] = rank
        distances[front] = crowding_distance([population[i].values for i in front])
    return ranks, distances, fronts


def environmental_selection(population, size, rng):
    _, distances, fronts = rank_and_crowding(population)
    selected = []
    for front in fronts:
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            # Random tie breaking prevents index bias in a degenerate front.
            shuffled = list(map(int, rng.permutation(front)))
            shuffled.sort(key=lambda i: distances[i], reverse=True)
            selected.extend(shuffled[: size - len(selected)])
            break
    return [population[i] for i in selected]


def _ordered_child(a, b, left, right):
    child = [-1] * len(a)
    child[left:right] = a[left:right]
    retained = set(a[left:right])
    remaining = [
        b[i % len(b)] for i in range(right, right + len(b)) if b[i % len(b)] not in retained
    ]
    slots = [i % len(b) for i in range(right, right + len(b)) if child[i % len(b)] == -1]
    for index, task in zip(slots, remaining):
        child[index] = task
    return tuple(child)


def offspring(problem, a, b, rng, config):
    if rng.random() < config.crossover_rate:
        left, right = sorted(map(int, rng.choice(problem.m + 1, 2, replace=False)))
        orders = (
            _ordered_child(a.order, b.order, left, right),
            _ordered_child(b.order, a.order, left, right),
        )
        flags = rng.random(problem.m) < 0.5
        masks = (
            tuple(a.masks[t] if flags[t] else b.masks[t] for t in range(problem.m)),
            tuple(b.masks[t] if flags[t] else a.masks[t] for t in range(problem.m)),
        )
        high = (
            tuple(a.high_masks[t] if flags[t] else b.high_masks[t] for t in range(problem.m)),
            tuple(b.high_masks[t] if flags[t] else a.high_masks[t] for t in range(problem.m)),
        )
        return_flags = sum(1 << int(u) for u in np.flatnonzero(rng.random(problem.n) < 0.5))
        returns = (
            (a.return_high_mask & return_flags) | (b.return_high_mask & ~return_flags),
            (b.return_high_mask & return_flags) | (a.return_high_mask & ~return_flags),
        )
    else:
        orders, masks = (a.order, b.order), (a.masks, b.masks)
        high = (a.high_masks, b.high_masks)
        returns = (a.return_high_mask, b.return_high_mask)
    children = []
    rate = config.bit_mutation_rate
    if rate is None:
        rate = 1 / (problem.m * problem.n)
    return_rate = config.return_layer_mutation_rate
    if return_rate is None:
        return_rate = 1 / problem.n
    for order, alleles, layer_alleles, return_mask in zip(orders, masks, high, returns):
        order, alleles = list(order), list(alleles)
        layer_alleles = list(layer_alleles)
        if problem.m > 1 and rng.random() < config.order_mutation_rate:
            source, target = map(int, rng.choice(problem.m, 2, replace=False))
            order.insert(target, order.pop(source))
        for task in range(problem.m):
            for uav in np.flatnonzero(rng.random(problem.n) < rate):
                alleles[task] ^= 1 << int(uav)
            alleles[task] = problem.repair_mask(task, alleles[task], rng)
            for uav in np.flatnonzero(rng.random(problem.n) < rate):
                layer_alleles[task] ^= 1 << int(uav)
        for uav in np.flatnonzero(rng.random(problem.n) < return_rate):
            return_mask ^= 1 << int(uav)
        children.append(
            Genome(problem.repair_order(order), tuple(alleles), tuple(layer_alleles), return_mask)
        )
    return children


def solve(
    instance: dict,
    city_map: dict,
    *,
    config: NSGA2Config | None = None,
    budget: SearchBudget | None = None,
    seed: int = 0,
    prebuilt_graphs=None,
    progress: ProgressCallback | None = None,
    **graph_options,
) -> BaselineResult:
    config, budget = config or NSGA2Config(), budget or SearchBudget()
    problem = AssignmentProblem(
        instance, city_map, prebuilt_graphs=prebuilt_graphs, **graph_options
    )
    run = SearchRun(problem, budget, seed, progress)
    population = []
    try:
        for _ in range(config.population_size):
            run.check()
            population.append(run.evaluate(problem.random_genome(run.rng)))
        while True:
            ranks, distances, _ = rank_and_crowding(population)

            def tournament():
                i, j = map(int, run.rng.integers(len(population), size=2))
                if (ranks[j], -distances[j]) < (ranks[i], -distances[i]):
                    i = j
                return population[i].genome

            children = []
            while len(children) < config.population_size:
                run.check()
                for genome in offspring(problem, tournament(), tournament(), run.rng, config):
                    if len(children) < config.population_size:
                        children.append(run.evaluate(genome))
            population = environmental_selection(
                population + children, config.population_size, run.rng
            )
            run.iterations += 1
    except BudgetExhausted:
        pass
    return run.result("nsga2", config)
