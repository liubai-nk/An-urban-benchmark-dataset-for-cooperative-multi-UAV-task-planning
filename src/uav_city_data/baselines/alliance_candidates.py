"""Fixed, demand-first alliance pools without allocating the full subset space."""

from __future__ import annotations

import heapq
import math
import random

import numpy as np

EPS = 1e-9
POLICY = "bounded_candidates_v1"


def _sample_ranks(total, count, rng, check=lambda: None):
    """Uniform ranks without replacement, including populations larger than int64."""
    chosen = set()
    for index, upper in enumerate(range(total - count, total)):
        if index % 256 == 0:
            check()
        rank = rng.randrange(upper + 1)
        chosen.add(upper if rank in chosen else rank)
    return sorted(chosen)


def _combination(members, count, rank):
    """Unrank one lexicographic combination; never materialize all combinations."""
    selected, start = [], 0
    for position in range(count):
        for index in range(start, len(members) - (count - position) + 1):
            block = math.comb(len(members) - index - 1, count - position - 1)
            if rank < block:
                selected.append(members[index])
                start = index + 1
                break
            rank -= block
    return selected


class CandidateAlliances:
    """Keep at most K feasible coalitions per task, ranked by capability surplus.

    Equal-capability UAVs form groups. A count vector represents a family of
    coalitions; combinatorial unranking samples members only after count families
    are selected. One-hot unit capabilities start directly at the required counts.
    General nonnegative capabilities use best-first grouped-count search; that
    fallback can still be exponential when many UAVs have distinct capabilities.
    """

    def __init__(self, problem, limit=10, candidate_seed=0, check=lambda: None):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("alliance_candidate_limit must be a positive integer")
        if (
            isinstance(candidate_seed, bool)
            or not isinstance(candidate_seed, int)
            or candidate_seed < 0
        ):
            raise ValueError("candidate_seed must be a nonnegative integer")
        self.problem, self.limit, self.candidate_seed = problem, limit, candidate_seed
        grouped = {}
        for uav, capability in enumerate(problem.capabilities):
            grouped.setdefault(tuple(map(float, capability)), []).append(uav)
        self.profiles = np.array(list(grouped), dtype=float)
        self.groups = list(grouped.values())
        self.unit_types = np.all((self.profiles == 0) | (self.profiles == 1)) and np.all(
            self.profiles.sum(axis=1) == 1
        )
        self._masks, self._costs = {}, {}
        self.states_visited = 0
        for task in range(problem.m):
            check()
            seed = f"moead_candidates_v1:{candidate_seed}:{problem.task_ids[task]}"
            masks = self._generate(problem.demands[task], random.Random(seed), check)
            if not masks:
                raise ValueError(f"No feasible nonempty alliance for task {problem.task_ids[task]}")
            # SparseTrail/searchsorted use sorted masks. Priority governed which
            # masks entered the pool, not their later indexing order.
            dtype = np.int64 if problem.n < 63 else object
            self._masks[task] = np.array(sorted(masks), dtype=dtype)

    def _generate(self, demand, rng, check):
        sizes = tuple(len(group) for group in self.groups)
        if np.any(np.sum(self.problem.capabilities, axis=0) + EPS < demand):
            return []
        if self.unit_types:
            minimum = np.maximum(np.ceil(demand - EPS), 0).astype(int)
            initial = tuple(int(minimum[np.argmax(profile)]) for profile in self.profiles)
        else:
            initial = (0,) * len(sizes)
        if any(count > size for count, size in zip(initial, sizes)):
            return []
        mass = lambda counts: float((np.array(counts) @ self.profiles).sum())
        queue, seen = [(mass(initial), initial)], {initial}
        families, bound = [], math.inf
        while queue:
            check()
            total_capacity, counts = heapq.heappop(queue)
            if total_capacity > bound:
                break
            self.states_visited += 1
            capacity = np.array(counts) @ self.profiles
            if sum(counts) and np.all(capacity + EPS >= demand):
                exact = bool(np.all(np.abs(capacity - demand) <= EPS))
                priority = (0, 0.0) if exact else (1, float(np.maximum(capacity - demand, 0).sum()))
                number = math.prod(math.comb(size, count) for size, count in zip(sizes, counts))
                families.append((priority, counts, number))
                # Once K coalitions are represented, unseen states above this
                # mass cannot beat the Kth surplus. Include all tied families.
                represented = 0
                for rank, _, multiplicity in sorted(families):
                    represented += multiplicity
                    if represented >= self.limit:
                        bound = float(demand.sum()) + rank[1] + EPS * len(demand)
                        break
            for group, size in enumerate(sizes):
                if counts[group] == size:
                    continue
                following = list(counts)
                following[group] += 1
                following = tuple(following)
                if following not in seen:
                    seen.add(following)
                    value = mass(following)
                    if value <= bound:
                        heapq.heappush(queue, (value, following))

        by_priority = {}
        for priority, counts, number in sorted(families):
            by_priority.setdefault(priority, []).append((counts, number))
        selected = []
        for families in by_priority.values():
            check()
            total = sum(number for _, number in families)
            for rank in _sample_ranks(total, min(self.limit - len(selected), total), rng, check):
                check()
                for counts, number in families:
                    if rank < number:
                        mask = 0
                        for members, count in zip(self.groups, counts):
                            choices = math.comb(len(members), count)
                            local, rank = rank % choices, rank // choices
                            for uav in _combination(members, count, local):
                                mask |= 1 << uav
                        selected.append(mask)
                        break
                    rank -= number
            if len(selected) == self.limit:
                break
        return selected

    def feasible(self, task, check=lambda: None):
        check()
        return self._masks[task]

    def costs(self, task, check=lambda: None):
        """Permanent K×3 static costs, aligned with feasible(task)."""
        check()
        if task not in self._costs:
            metrics = np.array(
                [self.problem.flight(-1, task, u, check) for u in range(self.problem.n)]
            )
            costs = []
            for mask in self._masks[task]:
                check()
                members = self.problem.members(mask)
                costs.append(
                    (
                        metrics[members, 0].max() + self.problem.durations[task],
                        metrics[members, 1].sum() + self.problem.execution_energy[task],
                        metrics[members, 2].sum(),
                    )
                )
            self._costs[task] = np.array(costs)
        return self._costs[task]

    def diagnostics(self):
        records = {}
        for task, masks in self._masks.items():
            entries = []
            for mask in masks:
                members = self.problem.members(mask)
                capacity = self.problem.capabilities[members].sum(axis=0)
                entries.append(
                    {
                        "uids": [self.problem.uav_ids[u] for u in members],
                        "exact": bool(np.all(np.abs(capacity - self.problem.demands[task]) <= EPS)),
                        "surplus": float(
                            np.maximum(capacity - self.problem.demands[task], 0).sum()
                        ),
                    }
                )
            records[self.problem.task_ids[task]] = entries
        return {
            "alliance_selection": POLICY,
            "candidate_seed": self.candidate_seed,
            "alliance_candidate_limit": self.limit,
            "total_candidate_alliances": sum(map(len, self._masks.values())),
            "candidate_generation_states": self.states_visited,
            "candidate_alliances": records,
        }
