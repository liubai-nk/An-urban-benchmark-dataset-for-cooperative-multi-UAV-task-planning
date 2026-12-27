"""Terrain-aware directed edge costs and continuous-curve objective, in Python."""

import math
from typing import NamedTuple

import numpy as np
from numba import njit


class Raster(NamedTuple):
    values: np.ndarray
    x: float
    y: float
    dx: float
    dy: float


class Environment(NamedTuple):
    risk: Raster
    dem: Raster
    wx: float
    wy: float
    step: float
    risk_min: float


def environment(city):
    def raster(src):
        if src is None:
            return Raster(np.zeros((0, 0)), 0.0, 0.0, 1.0, 1.0)
        return Raster(
            np.ascontiguousarray(src.values, dtype=float),
            *map(float, src.origin),
            *map(float, src.spacing),
        )

    return Environment(
        raster(city.risk),
        raster(city.terrain),
        *map(float, city.wind),
        float(city.integration_step),
        float(city.risk.values.min()),
    )


@njit(cache=True, inline="always")
def sample(grid, x, y):
    a = grid.values
    rows, cols = a.shape
    if rows == 0:
        return 0.0, 0.0, 0.0
    u = (x - grid.x) / grid.dx
    v = (y - grid.y) / grid.dy
    i = max(0.0, min(u, cols - 1.0))
    j = max(0.0, min(v, rows - 1.0))
    k = min(int(i), cols - 2)
    h = min(int(j), rows - 2)
    i -= k
    j -= h
    b = a[h, k] + i * (a[h, k + 1] - a[h, k])
    c = a[h + 1, k] + i * (a[h + 1, k + 1] - a[h + 1, k])
    gx = (
        ((1 - j) * (a[h, k + 1] - a[h, k]) + j * (a[h + 1, k + 1] - a[h + 1, k])) / grid.dx
        if u == k + i
        else 0.0
    )
    gy = (c - b) / grid.dy if v == h + j else 0.0
    return b + (c - b) * j, gx, gy


@njit(cache=True)
def crossings(tab, count, start, delta, origin, spacing):
    if abs(delta) >= 1e-9:
        a = (start - origin) / spacing
        b = (start + delta - origin) / spacing
        for i in range(math.ceil(min(a, b)), math.floor(max(a, b)) + 1):
            t = (origin + i * spacing - start) / delta
            if 0 < t < 1:
                tab[count] = t
                count += 1
    return count


@njit(cache=True)
def edge(env, x0, y0, z0, x1, y1, z1):
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    length = math.hypot(dx, dy)
    t = s = risk = 0.0
    up, down = max(dz, 0.0), max(-dz, 0.0)
    if length > 1e-10:
        along = (dx * env.wx + dy * env.wy) / length
        cross = (dx * env.wy - dy * env.wx) / length
        speed = math.sqrt(225.0 - cross * cross)
        t = length / (speed + along)
        s = length / (speed - along)
        dem = env.dem
        terrain = dem.values.shape[0] > 0
        n = max(1, math.ceil(length / env.step))
        count = n + 1
        extra = math.ceil(abs(dx) / dem.dx) + math.ceil(abs(dy) / dem.dy) + 4 if terrain else 0
        tab = np.empty(count + extra)
        for i in range(count):
            tab[i] = i / n
        if terrain:
            up = down = 0.0
            count = crossings(tab, count, x0, dx, dem.x, dem.dx)
            count = crossings(tab, count, y0, dy, dem.y, dem.dy)
            if count > n + 1:
                tab[:count].sort()
        prev = 0.0
        r0 = sample(env.risk, x0, y0)[0] * (1.0 - 0.012 * (z0 - 20.0))
        h0 = sample(dem, x0, y0)[0] + z0
        for i in range(1, count):
            u = tab[i]
            if u <= prev:
                continue
            x, y, z = x0 + dx * u, y0 + dy * u, z0 + dz * u
            r1 = sample(env.risk, x, y)[0] * (1.0 - 0.012 * (z - 20.0))
            risk += 0.5 * (r0 + r1) * length * (u - prev)
            if terrain:
                # Absolute elevation is quadratic on a line inside a DEM cell.
                m = 0.5 * (prev + u)
                h1 = sample(dem, x, y)[0] + z
                hm = sample(dem, x0 + dx * m, y0 + dy * m)[0] + z0 + dz * m
                a = 2 * (h0 + h1 - 2 * hm)
                b = h1 - h0 - a
                f = -b / (2 * a) if abs(a) > 1e-9 else 0.0
                peak = h0 + f * (a * f + b) if 0 < f < 1 else h1
                up += max(0.0, peak - h0) + max(0.0, h1 - peak)
                down += max(0.0, h0 - peak) + max(0.0, peak - h1)
                h0 = h1
            r0, prev = r1, u
    return (
        t + up / 3 + down / 2,
        1000 * t + 410 * up + 335 * down,
        risk,
        s + down / 3 + up / 2,
        1000 * s + 410 * down + 335 * up,
        up,
        down,
        t,
        length,
    )


@njit(cache=True)
def evaluate(env, p):
    totals = np.zeros(7)
    for i in range(1, len(p)):
        v = edge(env, p[i - 1, 0], p[i - 1, 1], p[i - 1, 2], p[i, 0], p[i, 1], p[i, 2])
        for j in range(3):
            totals[j] += v[j]
        for j in range(4):
            totals[3 + j] += v[5 + j]
    return totals


@njit(cache=True)
def smooth_loss(env, p, w, dims, field, grad):
    """Sampled surrogate used only by L-BFGS-B. Re-evaluate each accepted path."""
    n = len(p)
    rows, cols = field.shape[1:]
    a = w[0] + 1000 * w[1]
    b = w[0] / 3 + 410 * w[1]
    c = w[0] / 2 + 335 * w[1]
    val = b * p[0, 2] + c * p[-1, 2]
    grad.fill(0.0)
    grad[0, 2] = b
    grad[-1, 2] = c
    px = py = pr = rx = ry = rz = ph = 0.0
    for j in range(n):
        x, y, z = p[j, 0], p[j, 1], p[j, 2]
        elevation, tx, ty = sample(env.dem, x, y)
        h = elevation + z
        risk, qx, qy = sample(env.risk, x, y)
        fac = 1.0 - 0.012 * (z - 20.0)
        r, qz = risk * fac, -0.012 * risk
        qx *= fac
        qy *= fac
        if j:
            dx = x - p[j - 1, 0]
            dy = y - p[j - 1, 1]
            length = math.hypot(dx, dy)
            u = dx * env.wx + dy * env.wy
            m = 225.0 - env.wx * env.wx - env.wy * env.wy
            sr = math.sqrt(m * length * length + u * u + 1.0e-15)
            rbar = (r + pr) * 0.5
            val += a * (sr - u) / m + w[2] * length * rbar
            sx = a * ((m * dx + u * env.wx) / sr - env.wx) / m + w[2] * rbar * dx / max(
                1.0e-10, length
            )
            sy = a * ((m * dy + u * env.wy) / sr - env.wy) / m + w[2] * rbar * dy / max(
                1.0e-10, length
            )
            change = h - ph
            vd = b if change > 1.0e-8 else (-c if change < -1.0e-8 else 0.0)
            val += max(change, 0.0) * b + max(-change, 0.0) * c
            u0 = 0.5 * w[2] * length
            grad[j, 0] += sx + vd * tx + u0 * qx
            grad[j, 1] += sy + vd * ty + u0 * qy
            grad[j, 2] += vd + u0 * qz
            grad[j - 1, 0] += -sx - vd * px + u0 * rx
            grad[j - 1, 1] += -sy - vd * py + u0 * ry
            grad[j - 1, 2] += -vd + u0 * rz
        px, py, rx, ry, rz, pr, ph = tx, ty, qx, qy, qz, r, h
        if j == 0 or j == n - 1:
            continue
        # Trilinear obstacle penalty at the 10 m grid spacing.
        xx = min(max((x - dims[2]) / 10.0, 0.0), cols - 1.0)
        yy = min(max((y - dims[3]) / 10.0, 0.0), rows - 1.0)
        zz = min(max((z - 20.0) / 10.0, 0.0), 5.0)
        col, row, layer = min(int(xx), cols - 2), min(int(yy), rows - 2), min(4, int(zz))
        xx -= col
        yy -= row
        zz -= layer
        v0 = gx0 = gy0 = 0.0
        for k in range(2):
            a0 = field[layer + k, row, col]
            a1 = field[layer + k, row, col + 1]
            b0 = field[layer + k, row + 1, col]
            b1 = field[layer + k, row + 1, col + 1]
            side = a0 + (a1 - a0) * xx
            top = b0 + (b1 - b0) * xx
            v = side * (1 - yy) + top * yy
            gx = (1 - yy) * (a1 - a0) + yy * (b1 - b0)
            gy = top - side
            if k == 0:
                v0, gx0, gy0 = v, gx, gy
        viol = (1 - zz) * v0 + zz * v
        penalty = 0.12 * viol
        val += penalty * viol
        grad[j, 0] += 0.2 * penalty * ((1 - zz) * gx0 + zz * gx)
        grad[j, 1] += 0.2 * penalty * ((1 - zz) * gy0 + zz * gy)
        grad[j, 2] += 0.2 * penalty * (v - v0)
    lam = 0.000025
    for j in range(1, n - 1):
        x = p[j - 1, 0] + p[j + 1, 0] - 2 * p[j, 0]
        y = p[j - 1, 1] + p[j + 1, 1] - 2 * p[j, 1]
        z = p[j - 1, 2] + p[j + 1, 2] - 2 * p[j, 2]
        val += lam * (x * x + y * y + z * z)
        for k in range(-1, 2):
            mult = (-4.0 if k == 0 else 2.0) * lam
            grad[j + k, 0] += mult * x
            grad[j + k, 1] += mult * y
            grad[j + k, 2] += mult * z
    return val
