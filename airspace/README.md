# Airspace experiments

Run `bash scripts/run_airspace.sh` from the repository root after [staging all seven study areas](../docs/reproduction.md#run-new-experiments). The driver runs the two experiments in order so both use the same endpoints.

| Experiment | Inputs and measurements |
|---|---|
| [Layer comparison](layer_comparison/) · Fig. 6a–b | Sample 20 endpoint pairs per area and fly both directions. Measure footprint occupancy at 5 m intervals and optimize time, energy and risk separately at each flight layer. |
| [Planner comparison](planner_comparison/) · Fig. 6c–d | Compare the dual-layer planner with Free 3D using an 18-neighbour voxel grid. Evaluate seven weight vectors per directed leg and repeat each timing five times. |

The 280 directed legs yield 1,960 comparisons. The paired analysis includes only queries for which both planners returned valid routes. The two unsuccessful searches in the reference experiment remain in the raw records.

Each experiment writes tables to its own `results/` directory. Cached graphs and working files go to `output/airspace/`. The [driver](../scripts/run_airspace.sh) lists the build, measurement and verification steps. To inspect the archived results without recompiling, run `python scripts/validate_maps.py "$DATASET"` from the repository root.
