"""Small helpers shared by the tools."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PALM_POS = np.array([0.0, 0.0, 0.3])  # where the grip tools hold the palm (30 cm up, clear of the table)
TRAIN_SIM = {"timestep": 0.005, "noslip_iterations": 10, "actuator_timeconst": 0.15}  # the physics every training run uses

# The pick task every version shares: 25 mm cube (5 g), placed 10 cm away at B, 10.5 s episode. The grips and the
# hand pose change per version (see the version folders); these task settings stay the same.
PICK_TASK = {
    "stage": "pick", "hold_residual": 0.1, "ball_cube": True, "ball_radius": 0.0125, "ball_mass": 0.005, "ball_friction": 2.0,
    "stick_friction": 2.0, "pick_approach": 0.05, "pick_place": True, "steps_per_episode": 210, "hold_joint_noise": 0.02,
    "w_hold_squeeze": 0.5, "w_hold_no_contact": 1.0, "hold_force_min": 0.05, "w_pick_squeeze": 1.0, "w_pick_stick_lost": 1.0,
    "w_pick_drop": 10.0,
}  # fmt: skip


def parse_overrides(items: list[str] | None) -> dict:
    """["key=value", ...] -> {key: value}; values are parsed as JSON when possible (numbers, lists, true/false)."""
    out = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def tilt_deg(r0: np.ndarray, r1: np.ndarray) -> float:
    """Angle between two stick axes (local x), ignoring spin about the axis (the sticks are round)."""
    return float(np.degrees(np.arccos(np.clip(r0[:, 0] @ r1[:, 0], -1.0, 1.0))))


def tip_gap(sim) -> float:
    """Distance between the two stick tips (m)."""
    from chopstix.geometry import tip_offset
    from chopstix.sim import STICKS

    t = [sim.stick_pose(n)[0] + sim.stick_pose(n)[1] @ tip_offset() for n in STICKS]
    return float(np.linalg.norm(t[0] - t[1]))


_SIMS = {}


def make_sim(sim_over: dict | None = None):
    """A cached Sim with these SimCfg overrides (building the MuJoCo model takes a moment)."""
    from chopstix.sim import Sim, SimCfg

    key = json.dumps(sim_over or TRAIN_SIM, sort_keys=True)
    if key not in _SIMS:
        _SIMS[key] = Sim(SimCfg.from_overrides(sim_over or TRAIN_SIM))
    return _SIMS[key]
