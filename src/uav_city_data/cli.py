"""Dispatch existing command-line tools without loading optional dependencies early."""

import argparse
from importlib import import_module
import sys

COMMANDS = {
    "convert-osm": "preprocessing.convert_osm_city",
    "build-environment": "preprocessing.build_uav_environment",
    "add-terrain": "preprocessing.add_usgs_terrain",
    "supplement-citygml": "preprocessing.supplement_citygml_heights",
    "supplement-bdtopo": "preprocessing.supplement_bdtopo_heights",
    "supplement-sf": "preprocessing.supplement_sf_csv_heights",
    "supplement-shenzhen": "preprocessing.supplement_shenzhen_heights",
    "generate-data": "benchmarks.generate_data",
    "analyze-heights": "validation.analyze_osm_building_heights",
    "validate-environment": "validation.validate_environment_quality",
    "check-projection-distances": "validation.check_projection_distances",
    "plot-city-3d": "visualization.plot_city_population_3d",
    "plot-integrated": "visualization.plot_integrated_city_layers",
    "plot-instance": "visualization.plot_generated_instance",
    "plot-baseline": "visualization.plot_baseline_result",
    "plot-baseline-comparison": "visualization.plot_baseline_comparison",
    "plot-corridor-coverage": "visualization.plot_corridor_osm_coverage",
    "plot-height-matches": "visualization.plot_height_footprint_matches",
    "plot-height-ratios": "visualization.plot_height_source_ratios",
    "plot-terrain": "visualization.plot_terrain_buildings_pyvista",
    "baseline": "baselines.experiments",
    "benchmark-baselines": "baselines.benchmark",
    "summarize-baselines": "baselines.summarize",
}


def main():
    groups = {
        "Plan and compare": ("baselines", "benchmarks"),
        "Build maps": ("preprocessing",),
        "Check data": ("validation",),
        "Plot results": ("visualization",),
    }
    sections = []
    for title, packages in groups.items():
        commands = [name for name, module in COMMANDS.items() if module.split(".")[0] in packages]
        sections.append(title + "\n" + "\n".join("  " + name for name in commands))
    parser = argparse.ArgumentParser(
        description="Cooperative multi-UAV planning in urban environments.",
        epilog="\n\n".join(sections + ["Run uav-city COMMAND --help for options and defaults."]),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, metavar="COMMAND")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    module = import_module("uav_city_data." + COMMANDS[args.command])
    original = sys.argv
    try:
        sys.argv = [f"uav-city {args.command}", *args.arguments]
        module.main()
    finally:
        sys.argv = original
