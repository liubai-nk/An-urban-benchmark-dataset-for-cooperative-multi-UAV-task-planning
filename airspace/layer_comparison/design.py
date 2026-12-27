"""Sample once from eligible corridor length and compute obstacle occupancy at 5 m intervals.
Run from the project root. No task positions, previous routes or solver outputs are read.
"""

from pathlib import Path
import sys, json, hashlib, argparse, math
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from uav_city_data.baselines.shortest_paths import _build_obstacles, _build_low_layer_graph

HERE = Path(__file__).resolve().parent
CITIES = ["Manhattan", "Barcelona", "Paris", "Japan", "Singapore", "Shenzhen", "San_Francisco"]
NAMES = ["Manhattan", "Eixample", "Paris", "Shibuya", "Singapore", "Shenzhen", "San Francisco"]
SEED = 20261224
BANDS = {"medium": (0.45, 0.55), "long": (0.85, 1.0)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(city):
    p = ROOT / f"data/processed/{city}/{city}_environment.json"
    x = json.loads(p.read_bytes())
    b = x["map_meta"]["bounds_local"]
    bb = np.array([[b["min_x"], b["min_y"]], [b["max_x"], b["max_y"]]])
    assert [x["air_layers"][k]["z"] for k in ["low", "high"]] == [20, 70]
    return x, bb, sha(p)


def obs(city, bounds, lo, hi, *, corridor=False):
    """Use the baseline boundary filter, with zero expansion only on annotated corridors."""
    if corridor and not lo == hi == 20:
        raise ValueError("A corridor must be at 20 m")
    return _build_obstacles(
        city,
        (lo + hi) / 2,
        bounds,
        0.0 if corridor else 1.0,
        2.0 + (hi - lo) / 2,
        exclude_boundary_buildings=True,
    )


def occupancy(dest):
    """Physical footprints at each height in Fig. 6a, before planner buffers."""
    rows = []
    for c in CITIES:
        x, bb, _ = load(c)
        extent = shapely.box(*bb.ravel())
        for h in range(0, 121, 5):
            polygons = _build_obstacles(
                x, h, bb, 0.0, 0.0, exclude_boundary_buildings=True
            ).tree.geometries
            area = shapely.union_all(polygons).intersection(extent).area if len(polygons) else 0.0
            rows.append(
                dict(
                    city=c,
                    altitude_AGL_m=h,
                    obstacle_count=len(polygons),
                    occupied_area_m2=area,
                    study_area_m2=extent.area,
                    occupancy_fraction=area / extent.area,
                    stored_low_AGL_m=20,
                )
            )
    pd.DataFrame(rows).to_csv(dest / "occupancy.tsv", sep="\t", index=False)


def draw_samples(dest):
    rows = []
    metadata = []
    for k, c in enumerate(CITIES):
        x, b, digest = load(c)
        diag = np.linalg.norm(b[1] - b[0])
        scan = obs(x, b, 20, 20, corridor=True)
        clear = obs(x, b, 0, 70)
        base = _build_low_layer_graph(x, {}, {}, scan)
        edges = [(i, e.target) for i, col in enumerate(base.adjacency) for e in col]
        n = len(base.positions)
        parts, labels = connected_components(
            csr_matrix((np.ones(len(edges)), np.array(edges).T), shape=(n, n)), directed=False
        )
        lcc = np.bincount(labels).argmax()
        eligible = [
            r
            for r in x["road_segments"]
            if labels[base.labels[str(r["start_intersection_id"])]] == lcc
            and scan.path_free(np.array(r["geometry"]))
        ]
        lines = np.array([shapely.LineString(r["geometry"]) for r in eligible])
        lengths = shapely.length(lines)
        log = dict(
            city=c,
            study_area=NAMES[k],
            diagonal_m=diag,
            extent_m=(b[1] - b[0]).tolist(),
            corridor_count=len(x["road_segments"]),
            eligible_count=len(lines),
            length_m=lengths.sum(),
            components=parts,
            seed=SEED + k,
        )
        rng = np.random.default_rng(SEED + k)
        nt = {band: 0 for band in BANDS}
        batches = 0
        rejected = 0
        while min(nt.values()) < 10:
            batches += 1
            if batches > 500:
                raise ValueError(c)
            ids = rng.choice(len(lines), size=(4096, 2), p=lengths / lengths.sum())
            t = rng.random((4096, 2))
            coords = shapely.get_coordinates(
                shapely.line_interpolate_point(lines[ids], t, normalized=True)
            ).reshape(-1, 2, 2)
            distance = np.linalg.norm(coords[:, 1] - coords[:, 0], axis=1)
            for band, (lo, hi) in BANDS.items():
                if nt[band] >= 10:
                    continue
                for ix in np.flatnonzero((distance >= lo * diag) & (distance <= hi * diag)):
                    if not clear.free_points(coords[ix]).all():
                        rejected += 1
                        continue
                    nt[band] += 1
                    row = dict(
                        city=c,
                        study_area=NAMES[k],
                        band=band,
                        pair=f"B{k+1:02d}-{band[0].upper()}{nt[band]:02d}",
                        diagonal_m=diag,
                        distance_m=distance[ix],
                        fraction=distance[ix] / diag,
                        draw_index=(batches - 1) * 4096 + int(ix),
                    )
                    for j, label in enumerate("ab"):
                        row.update(
                            {
                                label + "_road": str(eligible[ids[ix, j]]["id"]),
                                label + "_fraction": t[ix, j],
                                label + "_x": coords[ix, j, 0],
                                label + "_y": coords[ix, j, 1],
                            }
                        )
                    rows.append(row)
                    if nt[band] == 10:
                        break
        log.update(blocked_candidate_pairs=rejected, batches=batches)
        metadata.append(log)
    p = pd.DataFrame(rows).sort_values("pair", ascending=True)
    assert len(p) == 140 and p.pair.is_unique and p.groupby(["city", "band"]).size().eq(10).all()
    for city in CITIES:
        coords = p.loc[p.city == city, ["a_x", "a_y", "b_x", "b_y"]].to_numpy().reshape(-1, 2)
        assert len(np.unique(coords, axis=0)) == 40
    p.to_csv(dest / "pairs.csv", index=False, float_format="%.17g")
    (dest / "sampling.json").write_text(
        json.dumps(
            dict(
                seed=SEED,
                bands=BANDS,
                study_areas=metadata,
                definition="Uniform in eligible centreline length, independent endpoints, conditioned on distance and full endpoint clearance before any route searches.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(p.groupby(["study_area", "band"]).distance_m.agg(["min", "max"]).round(1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--only", choices=["samples", "occupancy", "both"], default="both")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.only != "occupancy":
        draw_samples(args.out)
    if args.only != "samples":
        occupancy(args.out)
