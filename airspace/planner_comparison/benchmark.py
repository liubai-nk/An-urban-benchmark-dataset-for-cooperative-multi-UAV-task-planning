"""Serial paired planner timings. Run after prepare.py. Unsuccessful queries are retained."""

import argparse
import gc
import gzip
import hashlib
import json
import platform
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import scipy
import shapely as sh
from threadpoolctl import threadpool_limits

from ..layer_comparison.design import CITIES, NAMES
from .costs import evaluate, smooth_loss
from .curvature import check_spans
from .engine import City
from .prepare import WEIGHTS, scale
from .refine import plan
from .routing import astar, bidirectional

METHODS = ("low", "high", "free3d")
FIELDS = ("time_s", "energy_J", "risk", "up_m", "down_m", "horizontal_s", "distance_xy_m")
KEY = ["city", "pair", "direction", "preference"]


def query(city, u, v, w, dual_first):
    def dual():
        start = time.perf_counter_ns()
        low = plan(city, u, v, w, "low")
        high = plan(city, u, v, w, "high")
        valid = [a for a in (low, high) if a["outcome"] is not None]
        selected = min(valid, key=lambda a: a["outcome"][0]) if valid else None
        stop = time.perf_counter_ns()
        return low, high, selected, stop - start

    def single():
        start = time.perf_counter_ns()
        free = plan(city, u, v, w, "free3d")
        stop = time.perf_counter_ns()
        return free, stop - start

    if dual_first:
        low, high, choice, dual_ns = dual()
        free, free_ns = single()
    else:
        free, free_ns = single()
        low, high, choice, dual_ns = dual()
    return [low, high, free], choice, dual_ns, free_ns


def signature(plans):
    h = hashlib.sha256()
    for p in plans:
        h.update(p["status"].encode())
        h.update(p["raw"].tobytes())
        if p["outcome"] is not None:
            best = p["outcome"]
            h.update(best[1].tobytes())
            h.update(best[2].tobytes())
    return h.hexdigest()


def record(city, common, plans, choice, w, scale_vector, weight, fp):
    record = dict(common)
    paths = dict(common)
    for i, label in enumerate(["time", "energy", "risk"]):
        record["weight_" + label] = weight[i]
        record["scale_" + label] = scale_vector[i]
    for p in plans:
        m = p["method"]
        best = p["outcome"]
        ctrl = None if best is None or best[3] is None else best[3].tolist()
        paths[m] = dict(raw=p["raw"].tolist(), ctrl=ctrl, status=p["status"])
        if len(p["raw"]):
            computed = city.eval(p["raw"])[:3] @ w
            assert np.isclose(p["grid_cost"], computed, rtol=1.0e-8, atol=1.0e-10), (
                common,
                m,
                p["grid_cost"],
                computed,
            )
        vals = dict(
            status=p["status"],
            grid_J=p["grid_cost"] if len(p["raw"]) else None,
            expanded_forward=p["expanded"][0],
            expanded_backward=p["expanded"][1],
            n_ctrl=p["n"],
            evals=p["evals"],
            turn_rejections=p["checks"][0],
            building_rejections=p["checks"][1],
            initial_fit_kept=None if ctrl is None else bool(best[4]),
            J=None if best is None else best[0],
        )
        vals.update(zip(FIELDS, [None] * len(FIELDS) if best is None else best[2]))
        record.update({m + "_" + k: v for k, v in vals.items()})
    fp.write(json.dumps(paths, separators=(",", ":"), allow_nan=False) + "\n")
    record["selected"] = choice["method"] if choice is not None else "none"
    for field in ["J", *FIELDS]:
        record["dual_" + field] = record.get(record["selected"] + "_" + field)
    if choice is not None and record["free3d_J"] is not None and record["free3d_J"] > 0:
        record["change_pct"] = 100 * (record["dual_J"] / record["free3d_J"] - 1)
    return record


def run_city(city, k, dest, reps):
    rng = np.random.default_rng(20261224 + k)
    jobs = []
    for i, row in enumerate(city.rows.itertuples()):
        scales = scale(city.env, row.distance_m)
        for rev in range(2):
            for j, weight in enumerate(WEIGHTS):
                common = dict(
                    city=CITIES[k],
                    study_area=NAMES[k],
                    pair=row.pair,
                    band=row.band,
                    direction=("AB", "BA")[rev],
                    preference="W" + str(j + 1),
                    distance_m=row.distance_m,
                )
                jobs.append(
                    (
                        common,
                        2 * i + rev,
                        2 * i + 1 - rev,
                        np.ascontiguousarray(weight / scales),
                        scales,
                        weight,
                    )
                )
    for n in (0, 2, 139, 278):
        query(city, *jobs[n][1:4], n % 2 == 0)
    # Warm both planners before measuring and guard against mid-run specializations.
    kernels = (astar, bidirectional, evaluate, smooth_loss, check_spans)
    snapshot = [len(fn.signatures) for fn in kernels]
    assert all(snapshot), "Incomplete warm-up"
    gc.collect()
    checks = {}
    output = []
    timing = []
    for rep in range(reps):
        tic = time.perf_counter()
        idx = rng.permutation(len(jobs))
        if rep == 0:
            fp = gzip.open(dest / (CITIES[k] + ".jsonl.gz"), "wt", compresslevel=3)
        for seq, index in enumerate(idx):
            common, u, v, w, scales, weight = jobs[index]
            dual_first = seq % 2 == 0
            plans, chosen, dual_ns, free_ns = query(city, u, v, w, dual_first)
            stamp = signature(plans)
            if rep == 0:
                checks[index] = stamp
                output.append(record(city, common, plans, chosen, w, scales, weight, fp))
            else:
                assert stamp == checks[index], (rep, common)
            row = {key: common[key] for key in KEY}
            row.update(
                repeat=rep + 1,
                sequence=seq + 1,
                first="dual" if dual_first else "free3d",
                dual_ns=dual_ns,
                free3d_ns=free_ns,
            )
            for a in plans:
                for key in ["search_ns", "finalize_ns", "total_ns"]:
                    row[a["method"] + "_" + key] = a[key]
            assert (
                dual_ns >= row["low_total_ns"] + row["high_total_ns"]
                and free_ns >= row["free3d_total_ns"]
            )
            timing.append(row)
        assert snapshot == [len(fn.signatures) for fn in kernels]
        if rep == 0:
            fp.close()
            table = pd.DataFrame(output).sort_values(KEY)
            table.to_csv(dest / (CITIES[k] + ".csv"), index=False)
        pd.DataFrame(timing).to_csv(dest / (CITIES[k] + ".times.csv"), index=False)
        print(
            CITIES[k],
            rep + 1,
            round(time.perf_counter() - tic, 2),
            "s",
            [int((table[m + "_status"] != "valid").sum()) for m in METHODS],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--reps", type=int, default=5)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    metadata = dict(
        screening=dict(
            exclude_boundary_buildings=True,
            low_corridor_buffer_m=0.0,
            open_space_buffer_m=1.0,
            vertical_margin_m=2.0,
            endpoint_column_buffer_m=1.0,
        ),
        platform=platform.platform(),
        processor=platform.machine(),
        python=platform.python_version(),
        scipy=scipy.__version__,
        numpy=np.__version__,
        shapely=sh.__version__,
        pandas=pd.__version__,
        clock=str(time.get_clock_info("perf_counter")),
        repeats=a.reps,
        numba=numba.__version__,
        threads=numba.get_num_threads(),
        weights=WEIGHTS.tolist(),
        assembly_s={},
    )
    with threadpool_limits(limits=1):
        for k, city_name in enumerate(CITIES):
            t = time.perf_counter()
            city = City(k, a.cache)
            metadata["assembly_s"][city_name] = time.perf_counter() - t
            (a.out / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
            run_city(city, k, a.out, a.reps)
            del city
