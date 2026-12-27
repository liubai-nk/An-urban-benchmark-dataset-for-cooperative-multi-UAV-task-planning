"""Algorithm registration independent of CLI and optional geometry imports."""

from dataclasses import dataclass, is_dataclass
from importlib import import_module
import re

from .types import BaselineSolver


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    solver: BaselineSolver
    config_type: type


_BUILTINS = {
    "nsga2": ("nsga2", "NSGA2Config"),
    "moead_aco": ("moead_aco", "MOEADACOConfig"),
    "mpmo_acs": ("mpmo_acs", "MPMOACSConfig"),
}
_registered: dict[str, AlgorithmSpec] = {}


def list_algorithms() -> tuple[str, ...]:
    return tuple(sorted(_BUILTINS.keys() | _registered.keys()))


def register_algorithm(name: str, solver: BaselineSolver, config_type: type) -> None:
    """Register a solver for this process. Names cannot replace existing solvers.

    solver must implement the common solve signature and return BaselineResult.
    config_type must be a dataclass type with defaults and parameter validation.
    """
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None:
        raise ValueError("Algorithm names must match [a-z][a-z0-9_]*")
    if name in list_algorithms():
        raise ValueError(f"Algorithm already registered: {name}")
    if not callable(solver) or not isinstance(config_type, type) or not is_dataclass(config_type):
        raise TypeError("Expected a callable solver and a dataclass config type")
    _registered[name] = AlgorithmSpec(name, solver, config_type)


def get_algorithm(name: str) -> AlgorithmSpec:
    if name in _registered:
        return _registered[name]
    if name not in _BUILTINS:
        raise ValueError(f"Unknown algorithm {name!r}; available: {', '.join(list_algorithms())}")
    module_name, config_name = _BUILTINS[name]
    module = import_module(f"{__package__}.{module_name}")
    return AlgorithmSpec(name, module.solve, getattr(module, config_name))
