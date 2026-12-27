"""Cost of directed edges on the two flight layers."""

from dataclasses import replace

import numpy as np

from uav_city_data.core.muta_core import _segment_metrics_with_fixed_layer
from uav_city_data.core.problem_muta import Uav

UAV = Uav(
    1,
    15.0,
    [1],
    1000.0,
    1000 / 15,
    335.0,
    410.0,
    climb_speed_m_s=3.0,
    descent_speed_m_s=2.0,
    climb_power_ratio=1.23,
    descent_power_ratio=0.67,
)
KEYS = ["time", "energy", "risk"]


def metrics(coords, i, j, env):
    # Evaluate each straight segment once per direction. Flat cities use vectorized
    # trapezoidal quadrature checked against the project's leg evaluator below.
    base = replace(env, layer_heights={"low": 0.0, "high": 0.0})
    cost = np.empty((2, len(i), 3))

    def shared(x, y):
        r = _segment_metrics_with_fixed_layer(coords[[x, y]], "low", UAV, base)
        return np.array([r[k] for k in KEYS])

    if env.terrain is not None:
        for n, (a, b) in enumerate(zip(i, j)):
            cost[0, n] = shared(a, b)
            cost[1, n] = shared(b, a)
        return cost
    for start in range(0, len(i), 40000):
        sl = slice(start, start + 40000)
        a, b = coords[i[sl]], coords[j[sl]]
        vec = b - a
        length = np.linalg.norm(vec, axis=1)
        u = vec / np.where(length > 0, length, 1.0)[:, None]
        cross = u[:, 0] * env.wind[1] - u[:, 1] * env.wind[0]
        along = u @ env.wind
        assert np.linalg.norm(env.wind) < UAV.Uv
        v = np.sqrt(UAV.Uv**2 - cross**2)
        dt = length[None, :] / (v[None, :] + np.array([[1], [-1]]) * along[None, :])
        cost[:, sl, 0] = dt
        cost[:, sl, 1] = UAV.flight_power_w * dt
        pieces = np.maximum(1, np.ceil(length / env.integration_step).astype(int))
        exposure = np.zeros(len(a))
        for m in np.unique(pieces):
            keep = pieces == m
            xy = a[keep, None, :] + np.linspace(0, 1, m + 1)[None, :, None] * vec[keep, None, :]
            values = env.risk.sample(xy.reshape(-1, 2)).reshape(-1, m + 1)
            exposure[keep] = 0.5 * (values[:, :-1] + values[:, 1:]).mean(axis=1) * length[keep]
        cost[:, sl, 2] = exposure
    for ix in np.linspace(0, len(i) - 1, min(80, len(i)), dtype=int):
        for direction, (a, b) in enumerate(((i[ix], j[ix]), (j[ix], i[ix]))):
            np.testing.assert_allclose(cost[direction, ix], shared(a, b), atol=1e-7, rtol=1e-10)
    return cost
