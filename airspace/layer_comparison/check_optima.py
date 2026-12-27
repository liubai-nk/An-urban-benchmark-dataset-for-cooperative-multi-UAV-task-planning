"""Replay with zero heuristic to check all 2,520 recorded scalar minima. Untimed."""

from measure import *


def main(cache, data, dest):
    code = (HERE / "search.cpp").read_text()
    lookup = "if(mode)lower_bound(goal,metric,mode==1);"
    assert code.count(lookup) == 1
    # Completely disable the potential. The queue now orders labels by g only.
    alt = code.replace(lookup, "fill(heur.begin(),heur.end(),0.);")
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "zero.cpp"
        dll = Path(tmp) / "zero.so"
        cpp.write_text(alt)
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(cpp),
                "-o",
                str(dll),
            ],
            check=True,
        )
        lib = bind(ct.CDLL(str(dll)))
        for city in CITIES:
            with np.load(cache / (city + ".npz")) as f:
                net = dict(f)
            assert net["pair_sha256"] == sha(data / "pairs.csv")
            engine = Engine(lib, net)
            order = dict(zip(net["paths"], net["term"].reshape(20, 2)))
            rows = json.loads((data / "routes" / f"{city}.json").read_text())
            for r in rows:
                a, b = order[r["pair"]][:: 1 if r["direction"] == "AB" else -1]
                for mode in (0, 1):
                    status, _ = engine.run(a, b, OBJ.index(r["objective"]), mode)
                    assert status >= 0
                    for i, key in enumerate(["free3d"] if mode else ["low", "high"]):
                        tested = float(engine.cost[i])
                        ref = r[key]["cost"]
                        assert np.isclose(tested, ref, rtol=1e-9, atol=1e-7), (
                            city,
                            r["pair"],
                            key,
                            tested,
                            ref,
                        )
                        records.append(
                            dict(
                                city=city,
                                pair=r["pair"],
                                direction=r["direction"],
                                objective=r["objective"],
                                method=key,
                                astar_cost=ref,
                                dijkstra_cost=tested,
                                absolute_error=abs(tested - ref),
                            )
                        )
            engine.close()
            print(city, len(records), "verified", flush=True)
    assert len(records) == 2520
    df = pd.DataFrame(records)
    df.to_csv(dest, index=False, float_format="%.15g")
    print("Max disagreement", df.absolute_error.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "results")
    p.add_argument("--cache", type=Path, required=True)
    opts = p.parse_args()
    main(opts.cache, opts.data, opts.data / "optimality_check.csv")
