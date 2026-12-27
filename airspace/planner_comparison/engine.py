"""Shared Python implementation for planning and for path validation."""

import numpy as np
import shapely as sh

from uav_city_data.baselines.shortest_paths import _boundary_building
from uav_city_data.core.muta_core import prepare_city_map

from ..layer_comparison.design import CITIES, load, obs, sha
from .costs import environment, evaluate
from .prepare import SRC, rows_for
from .routing import assemble, astar, bidirectional


class City:
    def __init__(self, k, cache):
        self.k = k
        raw, self.b, digest = load(CITIES[k])
        self.raw = raw
        self.env = prepare_city_map(raw)
        self.e = environment(self.env)
        self.rows = rows_for(CITIES[k])
        with np.load(cache / (CITIES[k] + ".npz")) as file:
            m = dict(file)
        assert m["env_sha256"] == digest and m["pair_sha256"] == sha(SRC / "pairs.csv")
        self.low_t = m["low_term"]
        self.term = m["term_xy"]
        self.vox = m["coords"]
        self.active = m["active"]
        self.field = m["field"]
        self.dims = np.array([*self.field.shape[1:], *self.vox[0, :2]], float)
        self.low_xy = m["low_xy"]
        self.low_edges = m["low_edges"]
        xyz = np.column_stack([self.low_xy, np.full(len(self.low_xy), 20.0)])
        self.low = assemble(self.e, xyz, len(xyz), self.low_edges)
        conn = m["conn"].copy()
        conn[:, 0] += len(self.vox)
        points = np.vstack([self.vox, np.column_stack([self.term, np.zeros(len(self.term))])])
        self.open = assemble(self.e, points, len(self.vox), np.vstack([m["edges"], conn]))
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

    def search(self, u, v, w, method):
        if method == "low":
            graph = self.low
            ids, cost, counts = astar(
                graph, int(self.low_t[u]), int(self.low_t[v]), w, self.e, True
            )
        else:
            graph = self.open
            a, b = u + graph.base, v + graph.base
            if method == "free3d":
                ids, cost, counts = bidirectional(graph, a, b, w)
            elif method == "high":
                ids, cost, counts = astar(graph, a, b, w, self.e, False)
            else:
                raise ValueError(method)
        if not len(ids):
            return np.empty((0, 3)), cost, counts.tolist()
        route = np.empty((len(ids) + 2, 3))
        route[1:-1] = graph.xyz[ids]
        route[0] = route[1]
        route[-1] = route[-2]
        route[0, 2] = route[-1, 2] = 0.0
        if method != "low":
            route[1, 2] = route[2, 2]
            route[-2, 2] = route[-3, 2]
        return route, cost, counts.tolist()

    def eval(self, pts):
        return evaluate(self.e, pts)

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
