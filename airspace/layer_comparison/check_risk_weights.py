"""Bound the effects of the intermediate-altitude risk assumption, outside all timed runs.

Only Free 3D uses the intermediate altitudes. Keep weights 1 and 0.4 at 20 m and
70 m, respectively. Reoptimize all 280 risk queries at the two extremes for 30-60 m.
"""

from pathlib import Path
import argparse
import ctypes
import os
import subprocess
import tempfile
import numpy as np
import pandas as pd
from measure import CITIES, HERE, OBJ, RISK, Engine, bind, load, sha


def check(cache, data):
    rows = pd.read_csv(data / "queries.csv", float_precision="round_trip")
    risks = rows.loc[
        rows.objective.eq("risk"), ["city", "pair", "direction", "dual", "free3d"]
    ].copy()
    assert len(risks) == 280 and risks[["pair", "direction"]].drop_duplicates().shape[0] == 280
    saved = RISK.copy()
    assert saved[0] == 1 and np.isclose(saved[-1], 0.4)
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "risk.so"
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(HERE / "search.cpp"),
                "-o",
                str(shared),
            ],
            check=True,
        )
        lib = bind(ctypes.CDLL(str(shared)))
        for city in CITIES:
            with np.load(cache / (city + ".npz")) as f:
                graph = dict(f)
            assert graph["pair_sha256"] == sha(data / "pairs.csv")
            assert graph["env_sha256"] == load(city)[-1]
            ids = dict(zip(graph["paths"], graph["term"].reshape(20, 2)))
            for label, value in [("all040", 0.4), ("all100", 1.0)]:
                try:
                    RISK[1:-1] = value
                    engine = Engine(lib, graph)
                finally:
                    RISK[:] = saved
                try:
                    for r in risks[risks.city.eq(city)].itertuples():
                        a, b = ids[r.pair][:: 1 if r.direction == "AB" else -1]
                        status, _ = engine.run(a, b, OBJ.index("risk"), 1)
                        assert status == 0
                        risks.at[r.Index, "free_" + label] = float(engine.cost[0])
                finally:
                    engine.close()
    ordered = risks[["free_all040", "free3d", "free_all100", "dual"]].to_numpy()
    assert np.all(np.diff(ordered, axis=1) >= -1.0e-7)
    for name in ("free_all040", "free3d", "free_all100"):
        delta = 100 * (risks.dual / risks[name] - 1)
        delta.loc[delta.abs() < 1.0e-6] = 0
        risks["increase_pct_" + name] = delta
        print(name, "nonzero", (delta > 1.0e-6).sum(), "median", delta.median(), "max", delta.max())
    risks.to_csv(data / "risk_weight_bounds.csv", index=False, float_format="%.14g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    check(args.cache, args.data)
