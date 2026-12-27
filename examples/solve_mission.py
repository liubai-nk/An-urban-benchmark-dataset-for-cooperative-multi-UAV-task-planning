"""Run NSGA-II on three tasks along one corridor, without external data."""

from uav_city_data.baselines import SearchBudget, solve_baseline
from uav_city_data.benchmarks.generate_data import flight_energy_fields
from uav_city_data.schema import INSTANCE_SCHEMA_VERSION, MODEL_NAME


def main():
    bounds = dict(min_x=-20, min_y=-20, max_x=140, max_y=20)
    city = {
        "map_meta": {"bounds_local": bounds},
        "air_layers": {"low": {"z": 20}, "high": {"z": 70}},
        "intersection_nodes": [{"id": "a", "x": 0, "y": 0}, {"id": "b", "x": 120, "y": 0}],
        "road_segments": [
            {
                "id": "ab",
                "start_intersection_id": "a",
                "end_intersection_id": "b",
                "geometry": [[0, 0], [120, 0]],
            }
        ],
        "risk_field": {
            "population_grid": {
                "shape": [2, 4],
                "bounds_local": bounds,
                "values": [[4, 8, 2, 1], [2, 6, 5, 1]],
            }
        },
    }
    # Tasks 1 and 2 can run concurrently. Task 3 needs both capabilities.
    mission = {
        "schema_version": INSTANCE_SCHEMA_VERSION,
        "model": MODEL_NAME,
        "Sp": [0, 0],
        "UAV": [
            {"Uid": 1, "Uc": [1, 0], "Uv": 15, **flight_energy_fields(15)},
            {"Uid": 2, "Uc": [0, 1], "Uv": 12, **flight_energy_fields(12)},
        ],
        "tasks": [
            dict(Tid=1, Tp=[40, 0], Tc=[1, 0], parents=[], Et=120, Ee=12000),
            dict(Tid=2, Tp=[80, 0], Tc=[0, 1], parents=[], Et=180, Ee=18000),
            dict(Tid=3, Tp=[120, 0], Tc=[1, 1], parents=[1, 2], Et=240, Ee=24000),
        ],
    }
    result = solve_baseline(
        "nsga2",
        mission,
        city,
        seed=0,
        config={"population_size": 20},
        budget=SearchBudget(max_evaluations=100),
    )
    if not result["solutions"]:
        raise RuntimeError("No feasible plan found")
    print(f"{result['evaluations']} evaluations, {len(result['solutions'])} non-dominated plans")
    print("Makespan (s)   Energy (J)   Ground risk")
    for makespan, energy, risk in result["pareto_front"]:
        print(f"{makespan:12.1f}   {energy:10.1f}   {risk:11.2f}")


if __name__ == "__main__":
    main()
