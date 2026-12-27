"""Serial paired timing. Each unique city/OD/direction/objective is queried from scratch."""

from network import *
from design import SEED
import ctypes as ct, platform, sys, subprocess, tempfile, os, hashlib
import scipy, shapely
from itertools import product

OBJ = ["time", "energy", "risk"]


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def bind(lib):
    P = ct.c_void_p
    I = ct.c_int
    lib.init_graph.restype = P
    lib.init_graph.argtypes = [I, I] + [P] * 9
    lib.free_graph.restype = None
    lib.free_graph.argtypes = [P]
    lib.run_query.restype = I
    lib.run_query.argtypes = [P] + [I] * 5 + [P] * 5
    return lib


class Engine:
    def __init__(self, lib, d):
        self.lib = lib
        self.xy = d["xy"]
        self.n = len(self.xy)
        arr = [
            self.xy,
            d["i"].astype("int32"),
            d["j"].astype("int32"),
            d["allow"],
            d["corridor"].astype("uint8"),
            d["up"],
            d["costs"],
            RISK,
            np.array(
                [
                    1.0 / UAV.climb_speed_m_s + 1.0 / UAV.descent_speed_m_s,
                    UAV.E_climb + UAV.E_descent,
                    0.0,
                ]
            ),
        ]
        self.token = lib.init_graph(self.n, len(arr[1]), *map(ptr, arr))
        self.path = np.empty(100000, dtype="int32")
        self.cost = np.empty(2, dtype="float64")
        self.len = np.empty(2, dtype="int32")
        self.exp = np.empty(2, dtype="int32")
        self.ns = np.empty(1, dtype="int64")
        self.buffers = list(map(ptr, [self.path, self.cost, self.len, self.exp, self.ns]))

    def close(self):
        self.lib.free_graph(self.token)

    def run(self, a, b, k, is3d):
        chosen = self.lib.run_query(self.token, a, b, k, is3d, len(self.path), *self.buffers)
        if chosen == -2:
            raise OverflowError("Route output capacity exceeded")
        return chosen, int(self.ns[0])

    def payload(self, chosen, is3d):
        out = {}
        start = 0
        for i, key in enumerate(["free3d"] if is3d else ["low", "high"]):
            size = int(self.len[i])
            ids = self.path[start : start + size]
            xyz = (
                np.vstack(
                    [
                        np.r_[self.xy[ids[0] % self.n], 0.0],
                        np.column_stack([self.xy[ids % self.n], HEIGHTS[ids // self.n]]),
                        np.r_[self.xy[ids[-1] % self.n], 0.0],
                    ]
                )
                if size
                else np.empty((0, 3))
            )
            out[key] = dict(
                cost=float(self.cost[i]) if size else None,
                expanded=int(self.exp[i]),
                path=xyz.tolist(),
                selected=(chosen == i),
            )
            start += size
        return out


def one_city(k, lib, cache, data, repeats):
    city = CITIES[k]
    saved = data / "routes"
    saved.mkdir(exist_ok=True, parents=True)
    with np.load(cache / (city + ".npz")) as ar:
        d = dict(ar)
    assert d["env_sha256"] == load(city)[-1]
    assert d["pair_sha256"] == sha(data / "pairs.csv")
    begin = time.perf_counter()
    eng = Engine(lib, d)
    preparation = dict(
        city=city,
        xy_vertices=len(d["xy"]),
        open_undirected_edges=len(d["i"]),
        geometry_and_cost_s=float(d["setup_s"]),
        turns_and_index_s=time.perf_counter() - begin,
    )
    print("Start", city, flush=True)
    terms = d["term"].reshape(20, 2)
    # Warm both methods for each objective. No information from a previous query is reused.
    for m, q in product(range(3), range(2)):
        eng.run(*terms[0], m, q)
    times = []
    records = {}
    rng = np.random.default_rng(SEED + 700 + k)
    items = list(product(range(20), range(2), range(3)))
    schedule = rng.permutation(np.arange(len(items))) % 2
    for trial in range(repeats):
        stamp = time.perf_counter()
        for ix in rng.permutation(len(items)):
            i, rev, m = items[ix]
            a, b = terms[i][:: (-1 if rev else 1)]
            pair = str(d["paths"][i])
            name = "BA" if rev else "AB"
            key = (pair, name, OBJ[m])
            first = (int(schedule[ix]) + trial) % 2
            row = dict(
                city=city,
                pair=pair,
                direction=name,
                objective=OBJ[m],
                repeat=trial + 1,
                first=["dual", "free3d"][first],
            )
            for q in (first, 1 - first):
                selected, dt = eng.run(a, b, m, q)
                method = "free3d" if q else "dual"
                check = (
                    selected,
                    tuple(eng.cost),
                    tuple(eng.exp),
                    hashlib.sha256(eng.path[: eng.len.sum()].tobytes()).hexdigest(),
                )
                if trial == 0:
                    records[key, q] = (check, eng.payload(selected, q))
                else:
                    assert records[key, q][0] == check, (city, key, q, check)
                row[method + "_ns"] = dt
            times.append(row)
        print(
            city,
            "round",
            trial + 1,
            "elapsed",
            round(time.perf_counter() - stamp, 3),
            "s",
            flush=True,
        )
    eng.close()
    output = [
        dict(
            pair=pair,
            direction=direction,
            objective=metric,
            **records[(pair, direction, metric), 0][1],
            **records[(pair, direction, metric), 1][1],
        )
        for pair, direction, metric in sorted(set(z[0] for z in records))
    ]
    print(
        city,
        "valid counts",
        [(name, sum(bool(r[name]["path"]) for r in output)) for name in ["low", "high", "free3d"]],
        flush=True,
    )
    (saved / (city + ".json")).write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return pd.DataFrame(times), preparation


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "results")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    opts = p.parse_args()
    cmd = [os.getenv("CXX", "c++"), "-O3", "-std=c++17", "-fPIC", "-shared"]
    with tempfile.TemporaryDirectory() as tmp:
        dll = Path(tmp) / "route.so"
        subprocess.run(cmd + [str(HERE / "search.cpp"), "-o", str(dll)], check=True)
        lib = bind(ct.CDLL(str(dll)))
        times = []
        prep = []
        for k in range(7):
            df, record = one_city(k, lib, opts.cache, opts.data, opts.repeats)
            times.append(df)
            prep.append(record)
        timing = pd.concat(times, ignore_index=True)
        assert len(timing) == 840 * opts.repeats
        timing.to_csv(opts.data / "timings.csv", index=False)
        meta = dict(
            screening=dict(
                exclude_boundary_buildings=True,
                low_corridor_buffer_m=0.0,
                open_space_buffer_m=1.0,
                vertical_margin_m=2.0,
                endpoint_column_buffer_m=1.0,
            ),
            seed=SEED,
            setup=prep,
            platform=platform.platform(),
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            shapely=shapely.__version__,
            pandas=pd.__version__,
            flags=cmd,
            compiler=subprocess.check_output([cmd[0], "--version"], text=True).splitlines()[0],
            repeats=opts.repeats,
            levels=HEIGHTS.tolist(),
            risk_weights=RISK.tolist(),
            airspeed=UAV.Uv,
            cruise_power=UAV.flight_power_w,
            climb_speed=UAV.climb_speed_m_s,
            descent_speed=UAV.descent_speed_m_s,
            climb_J_m=UAV.E_climb,
            descent_J_m=UAV.E_descent,
            upper_and_free_turn_limit_deg=45,
            upper_and_free_min_radius_m=10,
            grid_m=10,
            timing="Serial paired monotonic clock, repeated warm queries, no prior query cache. Includes per-target heuristic, search, reconstruction and dual-layer selection. Excludes static graph preparation, file I/O and verification.",
        )
        (opts.data / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
