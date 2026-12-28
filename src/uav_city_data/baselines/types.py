"""Public result and synchronous progress callback contracts."""

from dataclasses import dataclass
import math
from typing import Callable, Literal, Protocol, TypedDict

import numpy as np


class ProgressEvent(TypedDict):
    event: Literal["evaluation", "finished"]
    evaluations: int
    feasible_evaluations: int
    iterations: int
    seconds: float
    pareto_size: int


ProgressCallback = Callable[[ProgressEvent], None]


class ResultMetadata(TypedDict, total=False):
    provenance: dict
    graph_options: dict
    total_seconds: float
    shared_graph_preparation_seconds: float


class UavMetrics(TypedDict):
    """One UAV's independently computed accounting within one saved solution."""

    used: bool
    returned_to_start: bool
    task_flight_energy_j: float
    execution_energy_j: float
    return_energy_j: float
    total_energy_j: float
    task_flight_risk: float
    return_risk: float
    total_risk: float
    total_flight_time_s: float
    last_task_finish_time_s: float
    return_departure_time_s: float
    return_time_s: float
    return_arrival_time_s: float
    return_layer: str | None


class SolutionResult(TypedDict):
    solution: dict
    F1_makespan: float
    F2_total_energy: float
    F3_total_risk: float
    _feasible: bool
    _spatial_feasible: bool | None
    _spatial_error: dict | None
    _schedule_feasible: bool | None
    uav_metrics: dict[int, UavMetrics]
    objectives: np.ndarray
    total_horizontal_length: float


class BaselineResult(ResultMetadata):
    schema_version: int
    instance_schema_version: int
    model: str
    algorithm: str
    seed: int
    config: dict
    budget: dict
    objective_names: tuple[str, str, str]
    effective_uav_parameters: dict
    evaluation_policy: dict
    evaluations: int
    feasible_evaluations: int
    iterations: int
    search_seconds: float
    stop_reason: str
    pareto_front: np.ndarray
    solutions: list[SolutionResult]
    history: list[dict]
    diagnostics: dict


@dataclass(frozen=True)
class SearchBudget:
    max_evaluations: int | None = 10000
    max_seconds: float | None = None

    def __post_init__(self):
        if self.max_evaluations is None and self.max_seconds is None:
            raise ValueError("At least one stopping limit is required")
        if self.max_evaluations is not None and (
            not isinstance(self.max_evaluations, int) or self.max_evaluations < 1
        ):
            raise ValueError("max_evaluations must be a positive integer or None")
        if self.max_seconds is not None and (
            not math.isfinite(self.max_seconds) or self.max_seconds <= 0
        ):
            raise ValueError("max_seconds must be finite and positive or None")


class BaselineSolver(Protocol):
    """Callable contract for built-in and external registered solvers."""

    def __call__(
        self,
        instance: dict,
        city_map: dict,
        *,
        config=None,
        budget: SearchBudget | None = None,
        seed: int = 0,
        prebuilt_graphs=None,
        progress: ProgressCallback | None = None,
        **graph_options,
    ) -> BaselineResult: ...
