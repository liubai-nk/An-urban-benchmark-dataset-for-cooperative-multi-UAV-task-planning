"""Python bindings and query-independent data for the two solvers."""

from prepare import *
from uav_city_data.baselines.shortest_paths import _boundary_building
import ctypes as ct
import subprocess

# Standard A* in both layers. Objective weights are specified separately in prepare.py.
HEURISTIC_WEIGHT = 1.0
P, I, F = ct.c_void_p, ct.c_int, ct.c_double


def ptr(a):
    assert a.flags.c_contiguous and a.dtype in (np.int32, np.float64)
    return ct.c_void_p(a.ctypes.data)


def bind(filename):
    lib = ct.CDLL(str(filename))
    for name, args, result in [
        ("setup", [P, P, P], P),
        ("drop_env", [P], None),
        ("graph", [P, I, P, I, P, I, P, I, P], P),
        ("drop", [P], None),
        ("solve", [P, I, I, P, F, I, P, P, P], I),
        ("evaluate", [P, I, P, P], None),
        ("certified", [I, P], I),
        ("smooth_loss", [P, I, P, P, P, P, P], F),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = result
    return lib


def compile_lib(cache):
    so = cache / "solver.so"
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            str(BASE / "solver.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    return bind(so)


def describe(grid):
    if grid is None:
        return [0.0] * 6, np.zeros(1)
    return [*grid.values.shape, *grid.origin, *grid.spacing], np.ascontiguousarray(
        grid.values, dtype=float
    )


class City:
    def __init__(self, lib, k, cache):
        self.lib = lib
        self.k = k
        raw, self.b, digest = load(CITIES[k])
        self.raw = raw
        self.env = prepare_city_map(raw)
        self.rows = rows_for(CITIES[k])
        with np.load(cache / (CITIES[k] + ".npz")) as file:
            m = dict(file)
        self.meta = json.loads(str(m["summary"]))
        assert m["env_sha256"] == digest and m["pair_sha256"] == sha(SRC / "pairs.csv")
        self.eps = HEURISTIC_WEIGHT
        r, self.risk = describe(self.env.risk)
        g, self.terrain = describe(self.env.terrain)
        self.params = np.array(
            [*r, *g, *self.env.wind, self.env.integration_step, float(self.risk.min())], float
        )
        self.e = lib.setup(ptr(self.params), ptr(self.risk), ptr(self.terrain))
        self.low_t = m["low_term"]
        self.term = m["term_xy"]
        self.vox = m["coords"]
        self.active = m["active"]
        self.field = m["field"]
        self.dims = np.array([*self.field.shape[1:], *self.vox[0, :2]], float)
        self.cx = m["conn"]
        self.low_xy = m["low_xy"]
        self.low_edges = m["low_edges"]
        xyz = np.column_stack([self.low_xy, np.full(len(self.low_xy), 20.0)])
        self.low = lib.graph(
            self.e, len(xyz), ptr(xyz), len(self.low_edges), ptr(self.low_edges), 0, None, 0, None
        )
        self.open = lib.graph(
            self.e,
            len(self.vox),
            ptr(self.vox),
            len(m["edges"]),
            ptr(m["edges"]),
            len(self.term),
            ptr(self.term),
            len(self.cx),
            ptr(self.cx),
        )
        self.out = np.empty((100000, 3))
        self.tmp = np.empty(7)
        self.exp = np.empty(2, np.int32)
        self.cost = np.empty(1)
        # Keep feature-specific vertical intervals aligned even for repaired geometries.
        self.corridor_obstacles = obs(raw, self.b, 20.0, 20.0, corridor=True)
        polygons = []
        bottom = []
        top = []
        for f in raw["building_features"]:
            if "water" in (f.get("feature_type"), f.get("building_type")):
                continue
            if _boundary_building(f["polygon"], self.b):
                continue
            g = sh.Polygon(f["polygon"], f.get("holes", []))
            if not g.is_valid:
                g = sh.make_valid(g)
            if g.is_empty or g.area <= 0:
                continue
            polygons.append(g.buffer(1.0, quad_segs=16))
            bottom.append(float(f.get("min_height", 0.0)) - 2.0)
            top.append(float(f["height"]) + 2.0)
        self.tree = sh.STRtree(polygons)
        self.bottom = np.array(bottom)
        self.top = np.array(top)
        sh.prepare(self.tree.geometries)
        self.cols = {}

    def close(self):
        self.lib.drop(self.low)
        self.lib.drop(self.open)
        self.lib.drop_env(self.e)

    def search(self, u, v, w, method):
        low = method == "low"
        self.exp.fill(0)
        m = self.lib.solve(
            self.low if low else self.open,
            int(self.low_t[u]) if low else u,
            int(self.low_t[v]) if low else v,
            ptr(w),
            0.0 if method == "free3d" else self.eps,
            len(self.out),
            ptr(self.out),
            ptr(self.cost),
            ptr(self.exp),
        )
        if m < 0:
            raise RuntimeError("path exceeded output buffer")
        return self.out[:m].copy(), self.cost[0], list(map(int, self.exp))

    def eval(self, pts):
        self.lib.evaluate(self.e, len(pts), ptr(pts), ptr(self.tmp))
        return self.tmp.copy()

    def free(self, p, *, corridor=False):
        if corridor:
            return bool(np.all(p[:, 2] == 20.0)) and self.corridor_obstacles.path_free(p[:, :2])

        # Clip each traversed XY segment to the altitude interval of the candidate
        # building. Intersections at a vertex, edge or along an ascent also count.
        lo = p.min(axis=0)
        hi = p.max(axis=0)
        if (lo[:2] < self.b[0] - 1e-6).any() or (hi[:2] > self.b[1] + 1e-6).any():
            return False
        if lo[2] < 20.0 - 1.0e-6 or hi[2] > 70.0 + 1.0e-6:
            return False
        q = np.stack([p[:-1], p[1:]], axis=1)
        ids, features = self.tree.query(sh.linestrings(q[:, :, :2]))
        if not len(ids):
            return True
        a = q[ids, 0]
        b = q[ids, 1]
        start = self.bottom[features]
        end = self.top[features]
        dz = b[:, 2] - a[:, 2]
        use = (np.maximum(a[:, 2], b[:, 2]) >= start - 1.0e-9) & (
            np.minimum(a[:, 2], b[:, 2]) <= end + 1.0e-9
        )
        if not use.any():
            return True
        a, b, dz, features, start, end = [v[use] for v in (a, b, dz, features, start, end)]
        if np.any(np.abs(dz) > 1.0e-10):
            t0 = np.divide(start - a[:, 2], dz, out=np.zeros(len(dz)), where=np.abs(dz) > 1.0e-10)
            t1 = np.divide(end - a[:, 2], dz, out=np.ones(len(dz)), where=np.abs(dz) > 1.0e-10)
            u = np.clip(np.minimum(t0, t1), 0.0, 1.0)
            v = np.clip(np.maximum(t0, t1), 0.0, 1.0)
            xy = a[:, :2]
            diff = b[:, :2] - xy
            line = np.stack([xy + diff * u[:, None], xy + diff * v[:, None]], axis=1)
        else:
            line = np.stack([a[:, :2], b[:, :2]], axis=1)
        same = np.all(line[:, 0] == line[:, 1], axis=1)
        polys = self.tree.geometries[features]
        if same.any() and sh.intersects(polys[same], sh.points(line[same, 0])).any():
            return False
        return not sh.intersects(polys[~same], sh.linestrings(line[~same])).any()
