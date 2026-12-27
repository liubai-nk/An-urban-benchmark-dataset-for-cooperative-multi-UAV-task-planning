"""Python graph assembly, A* on each fixed layer and bidirectional Dijkstra on voxels."""

import math
from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np
from numba import njit

from .costs import edge, sample


class Graph(NamedTuple):
    xyz: np.ndarray
    base: int
    offsets: np.ndarray
    target: np.ndarray
    reverse: np.ndarray
    costs: np.ndarray


@njit(cache=True)
def assemble(env, xyz, base, pairs):
    n = len(xyz)
    offsets = np.zeros(n + 1, np.int32)
    for u, v in pairs:
        offsets[u + 1] += 1
        offsets[v + 1] += 1
    for i in range(n):
        offsets[i + 1] += offsets[i]
    pos = offsets.copy()
    target = np.empty(2 * len(pairs), np.int32)
    reverse = np.empty_like(target)
    costs = np.empty((len(target), 3))
    for u, v in pairs:
        f, r = pos[u], pos[v]
        pos[u] += 1
        pos[v] += 1
        target[f], target[r] = v, u
        reverse[f], reverse[r] = r, f
        z = xyz[v, 2] if u >= base else xyz[u, 2]
        t, e, risk, back_t, back_e, _, _, _, _ = edge(
            env, xyz[u, 0], xyz[u, 1], z, xyz[v, 0], xyz[v, 1], xyz[v, 2]
        )
        if u >= base:
            # The last nodes are query terminals, with takeoff and landing costs.
            t += z / 3
            e += 410 * z
            back_t += z / 2
            back_e += 335 * z
        costs[f, 0], costs[f, 1], costs[f, 2] = t, e, risk
        costs[r, 0], costs[r, 1], costs[r, 2] = back_t, back_e, risk
    return Graph(xyz, base, offsets, target, reverse, costs)


@njit(cache=True, inline="always")
def score(costs, i, w):
    return costs[i, 0] * w[0] + costs[i, 1] * w[1] + costs[i, 2] * w[2]


@njit(cache=True)
def bidirectional(g, start, goal, w):
    # Forward costs must also be used for the reverse frontier (wind and climb).
    dist = np.full((2, len(g.xyz)), np.inf)
    parent = np.empty((2, len(g.xyz)), np.int32)
    dist[0, start] = dist[1, goal] = 0.0
    parent[0, start] = parent[1, goal] = -1
    forward = [(0.0, start)]
    backward = [(0.0, goal)]
    counts = np.zeros(2, np.int64)
    best, mid = math.inf, -1
    while forward and backward:
        a, b = forward[0][0], backward[0][0]
        if a + b >= best:
            break
        side = 1 if a > b or (a == b and len(forward) > len(backward)) else 0
        heap = backward if side else forward
        distance, u = heappop(heap)
        if distance != dist[side, u]:
            continue
        counts[side] += 1
        for h in range(g.offsets[u], g.offsets[u + 1]):
            v = np.int64(g.target[h])
            if v >= g.base and v != (start if side else goal):
                continue
            new = distance + score(g.costs, g.reverse[h] if side else h, w)
            if new >= dist[side, v]:
                continue
            dist[side, v] = new
            parent[side, v] = u
            heappush(heap, (new, v))
            total = new + dist[1 - side, v]
            if total < best:
                best, mid = total, v
    path = []
    if mid >= 0:
        i = mid
        while i >= 0:
            path.append(i)
            i = parent[0, i]
        path.reverse()
        i = parent[1, mid]
        while i >= 0:
            path.append(np.int64(i))
            i = parent[1, i]
    return np.asarray(path, dtype=np.int64), best, counts


@njit(cache=True)
def radius_ok(p, i, j, k):
    if i == k:
        return False
    dx, dy = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
    ex, ey = p[k, 0] - p[j, 0], p[k, 1] - p[j, 1]
    return 2 * abs(dx * ey - dy * ex) <= (0.1 + 1e-9) * math.hypot(dx, dy) * math.hypot(
        ex, ey
    ) * math.hypot(dx + ex, dy + ey)


@njit(cache=True)
def astar(g, start, goal, w, env, low):
    # In a corridor the state is the incoming arc, to enforce the turning radius.
    dummy = len(g.target)
    size = dummy + 1 if low else len(g.xyz)
    dist = np.full(size, np.inf)
    parent = np.empty(size, np.int32)
    first = dummy if low else start
    initial = 20.0 / 3 * w[0] + 8200 * w[1] if low else 0.0
    dist[first] = initial
    parent[first] = -1
    heap = [(initial, -initial, first)]
    counts = np.zeros(2, np.int64)
    p = g.xyz
    tx, ty = p[goal, 0], p[goal, 1]
    h_goal = sample(env.dem, tx, ty)[0]
    speed = 15.0 + math.hypot(env.wx, env.wy)
    unit = (w[0] + 1000 * w[1]) / speed + 0.4 * env.risk_min * w[2]
    descent = 0.5 * w[0] + 335 * w[1]
    while heap:
        _, negative, key = heappop(heap)
        cost = -negative
        if cost != dist[key]:
            continue
        u = (start if key == dummy else g.target[key]) if low else key
        counts[0] += 1
        if u == goal:
            path = []
            while key >= 0:
                path.append((start if key == dummy else g.target[key]) if low else key)
                key = parent[key]
            path.reverse()
            return (
                np.asarray(path, dtype=np.int64),
                cost + (10 * w[0] + 6700 * w[1] if low else 0.0),
                counts,
            )
        for h in range(g.offsets[u], g.offsets[u + 1]):
            v = g.target[h]
            if not low and ((v >= g.base and v != goal) or (v < g.base and p[v, 2] != 70.0)):
                continue
            if low and key != dummy and not radius_ok(p, g.target[g.reverse[key]], u, v):
                continue
            nxt = np.int64(h if low else v)
            new = cost + score(g.costs, h, w)
            if new >= dist[nxt]:
                continue
            bound = 0.0
            if low or v != goal:
                x, y = p[v, 0], p[v, 1]
                dz = p[v, 2] + sample(env.dem, x, y)[0] - h_goal
                bound = math.hypot(x - tx, y - ty) * unit + max(20.0, dz) * descent
            parent[nxt] = key
            dist[nxt] = new
            heappush(heap, (new + bound, -new, nxt))
    return np.empty(0, np.int64), math.inf, counts
