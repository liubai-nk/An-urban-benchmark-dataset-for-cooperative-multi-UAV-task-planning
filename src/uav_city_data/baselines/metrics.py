"""Exact 3-D minimization hypervolume and Euclidean IGD (NumPy only)."""

import numpy as np


def points(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.empty((0, 3))
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected a finite (N, 3) objective array")
    return values


def nondominated(values):
    values = np.unique(points(values), axis=0)
    keep = np.ones(len(values), dtype=bool)
    for i in range(len(values)):
        keep[i] = not np.any(
            np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1)
        )
    return values[keep]


def hypervolume(front, reference=(1.1, 1.1, 1.1)):
    """Volume of the union of dominated boxes, clipped by a common reference."""
    front, reference = points(front), np.asarray(reference, dtype=float)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise ValueError("Invalid hypervolume reference")
    front = nondominated(front[np.all(front < reference, axis=1)])
    if not len(front):
        return 0.0
    xs = np.unique(front[:, 0])
    volume = 0.0
    for i, x in enumerate(xs):
        yz = front[front[:, 0] <= x, 1:]
        yz = yz[np.argsort(yz[:, 0], kind="stable")]
        z_min, area = reference[2], 0.0
        for j, (y, z) in enumerate(yz):
            z_min = min(z_min, z)
            next_y = yz[j + 1, 0] if j + 1 < len(yz) else reference[1]
            area += (next_y - y) * (reference[2] - z_min)
        next_x = xs[i + 1] if i + 1 < len(xs) else reference[0]
        volume += (next_x - x) * area
    return float(volume)


def igd(front, reference_front):
    front, reference_front = points(front), points(reference_front)
    if not len(reference_front):
        raise ValueError("IGD requires a nonempty reference front")
    if not len(front):
        return float("inf")
    total = 0.0
    for offset in range(0, len(reference_front), 512):
        distances = np.linalg.norm(reference_front[offset : offset + 512, None] - front, axis=2)
        total += distances.min(axis=1).sum()
    return float(total / len(reference_front))


def replay(history):
    front = np.empty((0, 3))
    for event in history:
        front = nondominated(np.vstack((front, event["added"])))
        yield event, front
