"""Public multiobjective task allocation API.

Geometry dependencies load when solving; importing the registry does not build
or load any city graphs. See types.py for the solver and result contracts.
"""

from .api import solve_baseline
from .io import load_instance, load_result, save_json, validate_instance
from .registry import get_algorithm, list_algorithms, register_algorithm
from .types import (
    BaselineSolver,
    BaselineResult,
    SolutionResult,
    UavMetrics,
    ProgressCallback,
    ProgressEvent,
    SearchBudget,
)

__all__ = [
    "solve_baseline",
    "SearchBudget",
    "load_instance",
    "load_result",
    "save_json",
    "validate_instance",
    "get_algorithm",
    "list_algorithms",
    "register_algorithm",
    "BaselineSolver",
    "BaselineResult",
    "SolutionResult",
    "UavMetrics",
    "ProgressCallback",
    "ProgressEvent",
]
