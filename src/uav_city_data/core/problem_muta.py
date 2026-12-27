import numpy as np
from dataclasses import dataclass, asdict


@dataclass
class UavEvaluation:
    """Per-solution accounting; never mutate the shared UAV input objects."""

    used: bool = False
    returned_to_start: bool = True
    task_flight_energy_j: float = 0.0
    execution_energy_j: float = 0.0
    return_energy_j: float = 0.0
    task_flight_risk: float = 0.0
    return_risk: float = 0.0
    total_flight_time_s: float = 0.0
    last_task_finish_time_s: float = 0.0
    return_departure_time_s: float = 0.0
    return_time_s: float = 0.0
    return_arrival_time_s: float = 0.0
    return_layer: str | None = None

    def to_dict(self):
        return {
            **asdict(self),
            "total_energy_j": self.task_flight_energy_j
            + self.execution_energy_j
            + self.return_energy_j,
            "total_risk": self.task_flight_risk + self.return_risk,
        }


class Task:
    def __init__(self, tid, Tp, Et, Tc, parents, Ee=0.0):
        self.Tid = tid
        self.Tp = np.array(Tp, dtype=float)  # Local coordinates (m)
        self.Et = Et  # Execution time (s)
        self.Tc = np.array(Tc, dtype=float)  # Required capability counts
        self.parents = set(parents)  # Predecessor task IDs
        self.Ee = float(Ee)  # Execution energy (J)


class Uav:
    def __init__(
        self,
        Uid,
        Uv,
        Uc,
        flight_power_w,
        E_horizontal,
        E_descent,
        E_climb,
        *,
        climb_speed_m_s,
        descent_speed_m_s,
        climb_power_ratio,
        descent_power_ratio,
    ):
        self.Uid = Uid
        self.Uv = float(Uv)  # Horizontal airspeed (m/s)
        self.Uc = np.array(Uc, dtype=float)  # Capability vector
        self.assigned = []  # Assigned tasks
        self.energy_consumed = 0.0  # Energy used (J)
        self.flight_power_w = float(flight_power_w)  # Cruise power (W)
        self.E_horizontal = float(
            E_horizontal
        )  # Still-air reference (J/m). In wind use power times flight time.
        self.E_descent = float(E_descent)  # Descent (J/m)
        self.E_climb = float(E_climb)  # Climb (J/m)
        self.climb_speed_m_s = float(climb_speed_m_s)
        self.descent_speed_m_s = float(descent_speed_m_s)
        self.climb_power_ratio = float(climb_power_ratio)
        self.descent_power_ratio = float(descent_power_ratio)
