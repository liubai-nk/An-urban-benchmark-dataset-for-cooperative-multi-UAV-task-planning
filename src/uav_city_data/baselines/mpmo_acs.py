"""Full CACS / MPMO-ACS from Qian et al., DOI 10.1109/TEVC.2024.3364493.

All framework components are retained, including fusion-based local search.
Travel heuristics use the common shortest-path oracle. Colony 2 and 3 use
increments in project energy/risk instead of paper travel/wait objectives.
"""

from dataclasses import dataclass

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
class MPMOACSConfig:
    colony_size: int = 20
    alpha: float = 1.0
    beta: float = 2.0
    q0: float = 0.9
    rho_local: float = 0.1
    rho_global: float = 0.1
    crossover_rate: float = 1.0
    mutation_rate: float = 0.1
    sparse_solutions: int | None = None  # K defaults to colony_size

    def __post_init__(self):
        if not isinstance(self.colony_size, int) or self.colony_size < 1:
            raise ValueError("colony_size must be a positive integer")
        if self.sparse_solutions is not None and (
            not isinstance(self.sparse_solutions, int) or self.sparse_solutions < 0
        ):
            raise ValueError("sparse_solutions must be nonnegative")
        for name in ("alpha", "beta"):
            positive(getattr(self, name), name)
        for name in ("q0", "rho_local", "rho_global", "crossover_rate", "mutation_rate"):
            probability(getattr(self, name), name)


def _edges(genome):
    return np.array((-1,) + genome.order[:-1]) + 1, np.array(genome.order) + 1


def _local_update(task_trail, robot_trail, genome, problem, rate, initial):
    sources, targets = _edges(genome)
    task_trail[sources, targets] *= 1 - rate
    task_trail[sources, targets] += rate * initial
    for task in genome.order:
        members = problem.members(genome.masks[task])
        columns = (
            task,
            members,
            np.array([bool(genome.high_masks[task] & (1 << int(u))) for u in members], dtype=int),
        )
        robot_trail[columns] *= 1 - rate
        robot_trail[columns] += rate * initial
    for u, source in enumerate(problem.last_tasks(genome)):
        if source >= 0:
            layer = int(bool(genome.return_high_mask & (1 << u)))
            robot_trail[problem.m, u, layer] = (1 - rate) * robot_trail[
                problem.m, u, layer
            ] + rate * initial


def _global_update(task_trail, robot_trail, best, problem, rate, objective):
    task_trail *= 1 - rate
    robot_trail *= 1 - rate
    deposit = rate / max(best.values[objective], 1e-12)
    sources, targets = _edges(best.genome)
    task_trail[sources, targets] += deposit
    for task in best.genome.order:
        members = problem.members(best.genome.masks[task])
        columns = (
            task,
            members,
            np.array(
                [bool(best.genome.high_masks[task] & (1 << int(u))) for u in members], dtype=int
            ),
        )
        robot_trail[columns] += deposit
    for u, source in enumerate(problem.last_tasks(best.genome)):
        if source >= 0:
            layer = int(bool(best.genome.return_high_mask & (1 << u)))
            robot_trail[problem.m, u, layer] += deposit


def _construct(run, colony, task_trail, robot_trail, config):
    problem, rng = run.problem, run.rng
    state, done, order = problem.initial_state(), set(), []
    masks, high_masks, previous = [0] * problem.m, [0] * problem.m, -1

    def pick_member(trail, increments, reachable):
        costs = increments[:, colony]
        valid = reachable & np.isfinite(costs)
        eta = np.zeros(len(costs))
        eta[valid] = 1 / (costs[valid] + 1)
        return choose(rng, trail, eta, config.alpha, config.beta, config.q0)

    while len(done) < problem.m:
        run.check()
        ready = [
            task for task in range(problem.m) if task not in done and problem.parents[task] <= done
        ]
        routes = [problem.route(previous, task, run.check) for task in ready]
        eta = np.array(
            [0.0 if route is None else 1 / max(route["length"], 1e-12) for route in routes]
        )
        index = choose(
            rng,
            task_trail[previous + 1, np.array(ready) + 1],
            eta,
            config.alpha,
            config.beta,
            config.q0,
        )
        task = ready[index]
        members, masks[task], high_masks[task] = select_alliance(
            run, task, state, robot_trail[task], pick_member
        )
        problem.assign(task, members, state, run.check, high_mask=high_masks[task])
        done.add(task)
        order.append(task)
        previous = task
    return Genome(tuple(order), tuple(masks), tuple(high_masks))


def _precedence_swap_repair(order, problem):
    """Paper crossover repair: swap a task with a predecessor appearing later."""
    order = list(order)
    while True:
        changed = False
        for i in range(len(order)):
            for j in range(i + 1, len(order)):
                if order[j] in problem.parents[order[i]]:
                    order[i], order[j] = order[j], order[i]
                    changed = True
        if not changed:
            return tuple(order)


def fusion_crossover(a, b, problem, rng):
    if problem.m < 3:
        return a, b
    left, right = sorted(map(int, rng.choice(np.arange(1, problem.m), 2, replace=False)))

    def child(recipient, donor):
        middle = set(donor.order[left:right])
        outside = set(recipient.order[:left] + recipient.order[right:])
        missing = set(range(problem.m)) - outside - middle
        inserted = middle | missing
        order = (
            [t for t in recipient.order[:left] if t not in middle]
            + [t for t in donor.order if t in inserted]
            + [t for t in recipient.order[right:] if t not in middle]
        )
        masks = tuple(
            donor.masks[t] if t in inserted else recipient.masks[t] for t in range(problem.m)
        )
        high = tuple(
            donor.high_masks[t] if t in inserted else recipient.high_masks[t]
            for t in range(problem.m)
        )
        flags = sum(1 << int(u) for u in np.flatnonzero(rng.random(problem.n) < 0.5))
        returns = (recipient.return_high_mask & flags) | (donor.return_high_mask & ~flags)
        return Genome(_precedence_swap_repair(order, problem), masks, high, returns)

    return child(a, b), child(b, a)


def fusion_mutation(genome, problem, rng):
    masks = list(genome.masks)
    high = list(genome.high_masks)
    for task in genome.order:
        if rng.random() <= 0.5:
            mask = masks[task]
            for _ in range(problem.n):
                mask ^= 1 << int(rng.integers(problem.n))
                if problem.capable(task, mask):
                    masks[task] = mask
                    break
        if rng.random() <= 0.5:
            # One layer bit per selected task mutation, same Rmut outer trigger.
            member = int(rng.choice(problem.members(masks[task])))
            high[task] ^= 1 << member
    returns = genome.return_high_mask
    for u in np.flatnonzero(rng.random(problem.n) < 1 / problem.n):
        returns ^= 1 << int(u)
    return Genome(genome.order, tuple(masks), tuple(high), returns)


def fusion_pool(archive, count):
    items = archive.items
    values = np.array([x.values for x in items])
    span = np.ptp(values, axis=0)
    normalized = (values - values.min(axis=0)) / np.where(span > 0, span, 1)
    # Equivalent mean pairwise Manhattan distance without O(|A|^2) memory.
    sparsity = np.zeros(len(items))
    for axis in range(3):
        order = np.argsort(normalized[:, axis], kind="stable")
        x = normalized[order, axis]
        prefix = np.cumsum(x)
        i = np.arange(len(x))
        sparsity[order] += x * i - (prefix - x) + prefix[-1] - prefix - x * (len(x) - i - 1)
    selected = list(dict.fromkeys(map(int, np.argmin(values, axis=0))))
    if count == 0:
        return [items[i] for i in selected]
    for i in np.argsort(-sparsity, kind="stable"):
        if int(i) not in selected:
            selected.append(int(i))
            count -= 1
            if count == 0:
                break
    return [items[i] for i in selected]


def solve(
    instance: dict,
    city_map: dict,
    *,
    config: MPMOACSConfig | None = None,
    budget: SearchBudget | None = None,
    seed: int = 0,
    prebuilt_graphs=None,
    progress: ProgressCallback | None = None,
    **graph_options,
) -> BaselineResult:
    config, budget = config or MPMOACSConfig(), budget or SearchBudget()
    problem = AssignmentProblem(
        instance, city_map, prebuilt_graphs=prebuilt_graphs, **graph_options
    )
    run = SearchRun(problem, budget, seed, progress)
    run.diagnostics.update(local_search_evaluations=0, constructed_evaluations=0)
    try:
        # Random feasible initialization, Eq. (15). Retry only geometrically
        # infeasible initial schedules; these complete evaluations count too.
        while True:
            initial = run.evaluate(problem.random_genome(run.rng))
            if initial.feasible:
                break
        tau0 = 1 / (problem.m * np.maximum(initial.values, 1e-12))
        tasks = np.array([np.full((problem.m + 1, problem.m + 1), t) for t in tau0])
        robot_shape = (problem.m + 1, problem.n, 2)  # final row: return-layer decisions
        robots = np.array([np.full(robot_shape, t) for t in tau0])
        while True:
            for colony in range(3):
                for _ in range(config.colony_size):
                    genome = _construct(run, colony, tasks[colony], robots[colony], config)
                    genome = select_return_layers(
                        problem,
                        genome,
                        robots[colony, problem.m],
                        run.rng,
                        config.alpha,
                        config.beta,
                        config.q0,
                        run.check,
                        np.eye(3)[colony],
                    )
                    individual = run.evaluate(genome)
                    run.diagnostics["constructed_evaluations"] += 1
                    _local_update(
                        tasks[colony],
                        robots[colony],
                        individual.genome,
                        problem,
                        config.rho_local,
                        tau0[colony],
                    )
            pool = fusion_pool(
                run.archive,
                (
                    config.sparse_solutions
                    if config.sparse_solutions is not None
                    else config.colony_size
                ),
            )
            if len(pool) >= 2:
                for _ in range(config.colony_size):
                    run.check()
                    i, j = map(int, run.rng.choice(len(pool), 2, replace=False))
                    children = pool[i].genome, pool[j].genome
                    if run.rng.random() < config.crossover_rate:
                        children = fusion_crossover(*children, problem, run.rng)
                    if run.rng.random() < config.mutation_rate:
                        children = tuple(fusion_mutation(x, problem, run.rng) for x in children)
                    for genome in children:
                        run.evaluate(genome)
                        run.diagnostics["local_search_evaluations"] += 1
            for colony in range(3):
                best = min(run.archive.items, key=lambda x: x.values[colony])
                _global_update(
                    tasks[colony], robots[colony], best, problem, config.rho_global, colony
                )
            run.iterations += 1
    except BudgetExhausted:
        pass
    return run.result("mpmo_acs", config)
