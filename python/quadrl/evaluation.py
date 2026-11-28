"""Shared evaluation: run PID and/or RL through all scenarios and judge the 'OK' criteria."""
from __future__ import annotations

import numpy as np

from .scenarios import SCENARIOS, metrics, simulate

ROBUST_NOISE = {"p": 0.8, "eul": np.radians(15), "w": 1.0}

# 'ON' (OK) acceptance criteria
CRITERIA = {
    "crash_rate": 0.0,          # no flips / divergence in any test episode
    "ss_pos_err_m": 0.10,       # steady-state position error < 0.1 m
    "ss_tilt_deg": 2.0,         # roll/pitch settle around 0 deg
    "motor_du_mean": 0.01,      # mean |du| per 10 ms step (smooth motors)
    "ss_yaw_err_deg": 2.0,      # heading held at 0 deg
}


def evaluate_agent(agent, P, n_robust: int = 32, seed: int = 123) -> dict:
    res = {}
    for name, sc in SCENARIOS.items():
        log = simulate(agent, P, sc, n=1)
        res[name] = metrics(log, name, P.dt)
        res[name]["_log"] = log
    rng = np.random.default_rng(seed)
    log = simulate(agent, P, dict(SCENARIOS["tilt_recovery"]), n=n_robust, init_noise=ROBUST_NOISE, rng=rng)
    res["robust_random_init"] = metrics(log, "tilt_recovery", P.dt)
    res["robust_random_init"]["_log"] = log
    return res


# scenarios with a steady external force need a non-zero equilibrium tilt (atan(F_wind / m g)),
# so the "roll/pitch settle around 0" criterion does not apply to them
NO_TILT_CHECK = {"model_mismatch"}


def judge(res: dict) -> tuple[bool, list[str]]:
    fails = []
    for name, m in res.items():
        if m["crash_rate"] > CRITERIA["crash_rate"]:
            fails.append(f"{name}: crash_rate={m['crash_rate']:.2f}")
        if m["ss_pos_err_m"] >= CRITERIA["ss_pos_err_m"]:
            fails.append(f"{name}: ss_pos_err={m['ss_pos_err_m']:.3f}")
        if name not in NO_TILT_CHECK and m["ss_tilt_deg"] >= CRITERIA["ss_tilt_deg"]:
            fails.append(f"{name}: ss_tilt={m['ss_tilt_deg']:.2f}")
        if m["ss_yaw_err_deg"] >= CRITERIA["ss_yaw_err_deg"]:
            fails.append(f"{name}: ss_yaw={m['ss_yaw_err_deg']:.2f}")
        if m["motor_du_mean"] >= CRITERIA["motor_du_mean"]:
            fails.append(f"{name}: du_mean={m['motor_du_mean']:.4f}")
    return len(fails) == 0, fails


def score(res: dict) -> float:
    """Lower is better (used to keep the best checkpoint)."""
    s = 0.0
    for m in res.values():
        s += 100 * m["crash_rate"] + 5 * m["ss_pos_err_m"] + m["pos_rmse_m"] + 0.1 * m["ss_tilt_deg"] + 0.2 * m["ss_yaw_err_deg"] \
            + 30 * m["motor_du_mean"]
    return s


def strip(res: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}
