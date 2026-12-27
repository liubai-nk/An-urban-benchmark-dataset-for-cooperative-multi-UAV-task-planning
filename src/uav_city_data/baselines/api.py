"""Stable facade for built-in and registered task allocation solvers."""

from collections.abc import Mapping

from .registry import get_algorithm
from .types import BaselineResult, ProgressCallback, SearchBudget


def solve_baseline(
    name: str,
    instance: dict,
    city_map: dict,
    *,
    config=None,
    budget: SearchBudget | None = None,
    seed: int = 0,
    prebuilt_graphs=None,
    progress: ProgressCallback | None = None,
    **graph_options,
) -> BaselineResult:
    """Solve loaded instance/environment dictionaries without reading or writing files.

    config accepts the solver's dataclass or a mapping of its fields. Graph options
    are passed to build_graphs. See types.py for SearchBudget and ProgressEvent.
    Return to Sp is mandatory, with independently optimized return layers.
    Return legs affect energy/risk only; results include per-solution uav_metrics.
    """
    spec = get_algorithm(name)
    if config is None:
        config = spec.config_type()
    elif isinstance(config, Mapping):
        config = spec.config_type(**config)
    elif not isinstance(config, spec.config_type):
        raise TypeError(f"{name} config must be {spec.config_type.__name__} or a mapping")
    return spec.solver(
        instance,
        city_map,
        config=config,
        budget=budget,
        seed=seed,
        prebuilt_graphs=prebuilt_graphs,
        progress=progress,
        **graph_options,
    )
