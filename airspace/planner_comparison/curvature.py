"""Bound the horizontal curvature of each rational quadratic span by subdivision."""

import math

from numba import njit


@njit(cache=True)
def midpoint(a, b):
    return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))


@njit(cache=True)
def check_spans(points):
    for i in range(0, len(points) - 2, 2):
        p, q, r = points[i], points[i + 1], points[i + 2]
        x, y = p[0] / p[2], p[1] / p[2]
        qx, qy = q[0] - x * q[2], q[1] - y * q[2]
        rx, ry = r[0] - x * r[2], r[1] - y * r[2]
        ax, ay, az = 2 * rx - 4 * qx, 2 * ry - 4 * qy, 2 * (p[2] + r[2]) - 4 * q[2]
        bx, by, bz = rx - ax, ry - ay, r[2] - p[2] - az
        det = abs(2 * p[2] * (bx * ay - by * ax))
        a = (p[2] * bx, p[2] * by, p[2])
        b = (p[2] * (bx + ax), p[2] * (by + ay), p[2] + 0.5 * bz)
        c = (
            p[2] * (bx + 2 * ax) + ax * bz - bx * az,
            p[2] * (by + 2 * ay) + ay * bz - by * az,
            r[2],
        )
        stack = [(a, b, c, 18)]
        while stack:
            a, b, c, depth = stack.pop()
            d, e = midpoint(a, b), midpoint(b, c)
            m = midpoint(d, e)
            length = math.hypot(m[0], m[1])
            if length < 1e-12:
                return False
            lo = math.inf
            for u in (a, b, c):
                lo = min(lo, (u[0] * m[0] + u[1] * m[1]) / length)
            hi = max(a[2], b[2], c[2])
            if lo > 1e-12 and det * hi * hi * hi <= 0.1 * lo * lo * lo:
                continue
            if depth == 0 or det * m[2] * m[2] * m[2] > 0.1 * length * length * length:
                return False
            stack.append((m, e, c, depth - 1))
            stack.append((a, d, m, depth - 1))
    return True
