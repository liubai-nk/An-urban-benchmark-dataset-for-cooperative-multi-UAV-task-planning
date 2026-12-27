"""Quadratic rational B-spline initialization, optimization and feasibility checks."""

from engine import *
from functools import lru_cache
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from uav_city_data.baselines.shortest_paths import _path_curvatures, _turn_angles_ok


@lru_cache(maxsize=64)
def basis(n):
    knots = np.r_[0.0, 0.0, np.linspace(0.0, 1.0, n - 1), 1.0, 1.0]
    samples = max(145, (n - 2) * 4 + 1)
    u = np.linspace(0, 1, samples)
    B = BSpline.design_matrix(u, knots, 2)
    if n <= 40:
        B = B.toarray()
        pinv = np.linalg.pinv(B[:, 1:-1])
    else:
        pinv = None
    return u, knots, B, pinv


def guess(raw, n, city):
    # Least-squares fit to an arc-length parametrization, with clamped endpoints.
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    s /= s[-1]
    u, knots, B, inv = basis(n)
    x = u if inv is not None else (knots[1:-2] + knots[2:-1]) / 2
    fit = np.column_stack([np.interp(x, s, d) for d in raw.T])
    if inv is not None:
        mid = inv @ (fit - B[:, [0, -1]] @ fit[[0, -1]])
        fit = np.vstack([raw[0], mid, raw[-1]])
    fit[:, :2] = np.clip(fit[:, :2], city.b[0], city.b[1])
    fit[:, 2] = np.clip(fit[:, 2], 20.0, 70.0)
    return np.column_stack([fit, np.zeros(n)])


def project(U, ctrl):
    W = np.exp(ctrl[:, 3] / 24.0)
    weighted = np.column_stack([ctrl[:, :3] * W[:, None], W])
    p = U @ weighted
    return np.ascontiguousarray(p[:, :3] / p[:, 3:]), p[:, 3:], W


def horizontal_check(p, low=False):
    xy = p[:, :2]
    if low:
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1.0e-8]]
    elif (np.linalg.norm(np.diff(xy, axis=0), axis=1) < 1.0e-9).any():
        return False
    if len(xy) < 2:
        return False
    if (np.linalg.norm(xy[2:] - xy[:-2], axis=1) < 1.0e-8).any():
        return False
    return (low or _turn_angles_ok(xy, 45.0)) and _path_curvatures(xy).max(
        initial=0.0
    ) <= 0.1 + 1.0e-9


@lru_cache(maxsize=32)
def span_basis(n):
    return BSpline.design_matrix(np.linspace(0.0, 1.0, 2 * (n - 2) + 1), basis(n)[1], 2)


def certified(city, ctrl):
    w = np.exp(ctrl[:, 3] / 24.0)
    H = span_basis(len(ctrl)) @ np.column_stack([ctrl[:, :2] * w[:, None], w])
    return bool(city.lib.certified(len(ctrl) - 2, ptr(H)))


def interpolate(ctrl, high):
    n = len(ctrl)
    length = np.linalg.norm(np.diff(ctrl[:, :3], axis=0), axis=1).sum()
    # Ten or more divisions on each knot span. Refine to <=2 m chord length.
    steps = max(10, int(np.ceil(length / ((n - 2) * 1.6))))
    knots = basis(n)[1]
    w = np.exp(ctrl[:, 3] / 24.0)
    spline = BSpline(knots, np.column_stack([ctrl[:, :3] * w[:, None], w]), 2)
    for it in range(5):
        q = spline(np.linspace(0.0, 1.0, 1 + steps * (n - 2)))
        p = np.ascontiguousarray(q[:, :3] / q[:, 3:])
        mx = np.linalg.norm(np.diff(p, axis=0), axis=1).max()
        if mx <= 2.0 + 1.0e-8:
            break
        steps = int(np.ceil(steps * mx / 2.0))
    if high:
        p[:, 2] = 70.0
    np.clip(p[:, 2], 20.0, 70.0, out=p[:, 2])
    return p


def attempt(city, raw, w, high, n):
    ctrl = guess(raw, n, city)
    if high:
        ctrl[:, 2] = 70.0
    B = basis(n)[2]
    grad = np.empty((B.shape[0], 3))
    start = ctrl[1:-1].ravel().copy()
    lo = np.tile([*city.b[0], 70.0 if high else 20.0, -16.0], n - 2)
    hi = np.tile([*city.b[1], 70.0, 16.0], n - 2)
    trial = []

    def loss(x):
        ctrl[1:-1] = x.reshape(-1, 4)
        y, denom, W = project(B, ctrl)
        f = city.lib.smooth_loss(
            city.e, len(y), ptr(y), ptr(w), ptr(city.dims), ptr(city.field), ptr(grad)
        )
        g = grad / denom
        accum = B.T @ np.column_stack([g, -np.einsum("ij,ij->i", g, y)])
        accum[:, 3] = (accum[:, 3] + np.einsum("ij,ij->i", accum[:, :3], ctrl[:, :3])) / 24.0
        accum *= W[:, None]
        trial.append((f, ctrl.copy()))
        return f, accum[1:-1].ravel()

    result = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=list(zip(lo, hi)),
        options={"maxiter": 16, "maxfun": 36, "maxls": 10, "gtol": 1.0e-7, "ftol": 1.0e-10},
    )
    # Only accepted smoothing candidates may enter the final comparison.
    candidates = [result.x, start]
    candidates.extend(c[1:-1].ravel() for f, c in sorted(trial, key=lambda row: row[0])[:4])
    best = None
    tested = set()
    reasons = [0, 0]
    for x in candidates:
        key = x.tobytes()
        if key in tested:
            continue
        tested.add(key)
        ctrl[1:-1] = x.reshape(-1, 4)
        if not certified(city, ctrl):
            reasons[0] += 1
            continue
        p = interpolate(ctrl, high)
        if not horizontal_check(p):
            reasons[0] += 1
            continue
        if not city.free(p):
            reasons[1] += 1
            continue
        xyz = np.vstack([np.r_[raw[0, :2], 0.0], p, np.r_[raw[-1, :2], 0.0]])
        costs = city.eval(xyz)
        f = costs[:3] @ w
        if best is None or f < best[0]:
            best = f, xyz, costs, ctrl.copy(), key == start.tobytes()
    return best, reasons, len(trial)


def plan(city, u, v, w, method):
    start = time.perf_counter_ns()
    raw, val, exp = city.search(u, v, w, method)
    middle = time.perf_counter_ns()
    best = None
    counts = [0, 0]
    iterations = 0
    tried = 0
    if not len(raw):
        status = "no_grid_path"
    elif method == "low":
        xyz = raw
        if horizontal_check(xyz[1:-1], True) and city.free(xyz[1:-1], corridor=True):
            costs = city.eval(xyz)
            best = (costs[:3] @ w, xyz, costs, None, False)
            status = "valid"
        else:
            status = "invalid_corridor"
    else:
        for n in (20, 40, 80, 160):
            tried = n
            best, why, steps = attempt(city, raw[1:-1], w, method == "high", n)
            iterations += steps
            counts = [a + b for a, b in zip(counts, why)]
            if best is not None:
                break
        status = "valid" if best is not None else "smoothing_failed"
    stop = time.perf_counter_ns()
    return dict(
        method=method,
        status=status,
        raw=raw,
        grid_cost=val,
        expanded=exp,
        outcome=best,
        n=tried,
        checks=counts,
        evals=iterations,
        search_ns=middle - start,
        finalize_ns=stop - middle,
        total_ns=stop - start,
    )
