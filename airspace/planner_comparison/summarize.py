"""Combine all seven strata, after timed runs and independent verification."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..layer_comparison.design import CITIES, NAMES
from .benchmark import FIELDS, KEY, METHODS
from .prepare import BASE, SRC

LABELS = [
    "Flight time",
    "Energy",
    "Ground risk",
    "Time + energy",
    "Time + risk",
    "Energy + risk",
    "All three",
]


def stats(s, name, desc):
    z = s.loc[s.paired]
    record = dict(
        group=name,
        description=desc,
        queries=len(s),
        low_valid=s.low_J.count(),
        high_valid=s.high_J.count(),
        dual_valid=s.dual_J.count(),
        free3d_valid=s.free3d_J.count(),
        paired=len(z),
        dual_low=(z.selected == "low").sum(),
        both_dual_layers_valid=z[["low_J", "high_J"]].notna().all(axis=1).sum(),
        dual_faster=(z.dual_ms < z.free3d_ms).sum(),
        dual_cost_lower=(z.change_pct < -1e-6).sum(),
        tied_cost=(abs(z.change_pct) <= 1.0e-6).sum(),
        same_trace=z.same_as_dual_trace.eq(True).sum(),
        free3d_all_high=z.min_cruise_agl_m.gt(69.99999).sum(),
        free3d_init_uses_ramp=z.grid_ramps.gt(0).sum(),
        free3d_varies_agl=(z.max_cruise_agl_m - z.min_cruise_agl_m).gt(0.001).sum(),
        all_attempts_dual_ms=s.dual_ms.median(),
        all_attempts_free3d_ms=s.free3d_ms.median(),
        all_attempts_time_ratio=s.time_ratio.median(),
    )
    for label in [
        "time_ratio",
        "change_pct",
        "dual_ms",
        "free3d_ms",
        "low_total_ms",
        "high_total_ms",
        "low_search_ms",
        "high_search_ms",
        "free3d_search_ms",
        "low_finalize_ms",
        "high_finalize_ms",
        "free3d_finalize_ms",
        "dual_search_ms",
        "dual_post_ms",
        "free3d_post_ms",
        "extra_search_ms",
        "extra_post_ms",
        "change_time_pct",
        "change_energy_pct",
        "change_risk_pct",
    ]:
        for metric, val in zip(["q1", "median", "q3"], z[label].quantile([0.25, 0.5, 0.75])):
            record[label + "_" + metric] = val
    return record


def summarize(src, cache, out):
    out.mkdir(exist_ok=True, parents=True)
    protocol = json.loads((src / "protocol.json").read_text())
    reps = protocol["repeats"]

    def combine(suffix):
        return pd.concat(
            [pd.read_csv(src / (c + suffix), float_precision="round_trip") for c in CITIES],
            ignore_index=True,
        )

    q, t, a = combine(".csv"), combine(".times.csv"), combine(".audit.csv")
    assert len(q) == 1960 and q.groupby(KEY).size().eq(1).all()
    assert len(t) == len(q) * reps and t.groupby(KEY).repeat.nunique().eq(reps).all()
    assert t.groupby(["city", "repeat", "first"]).size().eq(140).all()
    assert (t.dual_ns >= t.low_total_ns + t.high_total_ns).all()
    for m in METHODS:
        assert q[m + "_status"].eq("valid").equals(q[m + "_J"].notna())
        check = q.loc[q[m + "_J"].notna(), KEY].merge(
            a[a.method == m][KEY], how="outer", on=KEY, indicator=True, validate="one_to_one"
        )
        assert check["_merge"].eq("both").all()
    q = q.merge(
        a[a.method == "free3d"][
            KEY + ["same_as_dual_trace", "min_cruise_agl_m", "max_cruise_agl_m", "grid_ramps"]
        ],
        how="left",
        on=KEY,
        validate="one_to_one",
    )
    totals = [col for col in t if col.endswith("_ns")]
    # These values are paired BEFORE aggregation. They never replace the outer timers.
    t["dual_search_ns"] = t.low_search_ns + t.high_search_ns
    t["dual_post_ns"] = t.dual_ns - t.dual_search_ns
    t["free3d_post_ns"] = t.free3d_ns - t.free3d_search_ns
    t["extra_search_ns"] = t.free3d_search_ns - t.dual_search_ns
    t["extra_post_ns"] = t.free3d_post_ns - t.dual_post_ns
    totals += [
        "dual_search_ns",
        "dual_post_ns",
        "free3d_post_ns",
        "extra_search_ns",
        "extra_post_ns",
    ]
    med = (
        t.groupby(KEY)[totals]
        .median()
        .div(1.0e6)
        .rename(columns=lambda col: col[:-3] + "_ms")
        .reset_index()
    )
    q = q.merge(med, on=KEY, validate="one_to_one")
    q["time_ratio"] = q.free3d_ms / q.dual_ms
    q["paired"] = q.dual_J.notna() & q.free3d_J.notna()
    assert (
        np.isfinite(q.loc[q.paired, "change_pct"]).all()
        and q.loc[~q.paired, "change_pct"].isna().all()
    )
    assert (q.loc[q.paired, "free3d_J"] > 0).all()
    np.testing.assert_allclose(
        q.change_pct, 100 * (q.dual_J / q.free3d_J - 1), rtol=1.0e-9, atol=1.0e-9
    )
    for metric, field in zip(("time", "energy", "risk"), FIELDS[:3]):
        q["change_" + metric + "_pct"] = 100 * (q["dual_" + field] / q["free3d_" + field] - 1)
    groups = [stats(q, "All", "All queries")]
    for name, sub in q.groupby("preference"):
        groups.append(stats(sub, name, LABELS[int(name[1:]) - 1]))
    for area in NAMES:
        groups.append(stats(q[q.study_area == area], "area", area))
    for band, sub in q.groupby("band"):
        groups.append(stats(sub, "distance", band))
    summary = pd.DataFrame(groups)
    strata = pd.DataFrame(
        [stats(sub, key[1], key[0]) for key, sub in q.groupby(["study_area", "preference"])]
    )
    # Sum the seven query timers in each repetition. Only then take the
    # within-leg median for each method. No cross-preference caching.
    od = KEY[:3]
    bundle = (
        t.groupby(od + ["repeat"])[["dual_ns", "free3d_ns"]].sum().groupby(od).median().div(1e6)
    )
    bundle.columns = ["dual_ms", "free3d_ms"]
    bundle["time_ratio"] = bundle.free3d_ms / bundle.dual_ms
    bundle["n_paired"] = q.groupby(od).paired.sum()
    bundle = bundle.reset_index()
    assert len(bundle) == 280 and bundle.n_paired.sum() == q.paired.sum()
    for name, data in [
        ("queries", q),
        ("timings", t),
        ("verified", a),
        ("summary", summary),
        ("by_area_weight", strata),
        ("seven_queries_per_leg", bundle),
        ("failures", q.loc[~q.paired | q.low_J.isna() | q.high_J.isna()]),
    ]:
        data.to_csv(out / (name + ".csv"), index=False)
    (out / "paths").mkdir(exist_ok=True)
    for c in CITIES:
        shutil.copyfile(src / (c + ".jsonl.gz"), out / "paths" / (c + ".jsonl.gz"))
    for path in [cache / "geometry.json", src / "protocol.json", SRC / "pairs.csv"]:
        shutil.copyfile(path, out / path.name)
    print(
        summary[
            [
                "description",
                "queries",
                "dual_valid",
                "free3d_valid",
                "paired",
                "dual_low",
                "dual_faster",
                "dual_ms_median",
                "free3d_ms_median",
                "time_ratio_median",
                "change_pct_median",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        "Seven searches",
        bundle[bundle.n_paired == 7][["dual_ms", "free3d_ms", "time_ratio"]].describe().round(3),
    )
    print("Audited", len(a), a.abs_J_error.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=BASE / "results")
    args = parser.parse_args()
    summarize(args.runs, args.cache, args.out)
