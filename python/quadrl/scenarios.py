"""Evaluation scenarios + closed-loop simulation runner + metrics (shared by PID and RL)."""
from __future__ import annotations

import numpy as np

from .dynamics import QuadBatch, QuadParams, euler_to_quat, wrap_pi

# Waypoint mission: takeoff from ground, hover, then 3 setpoint steps. (t_start, x, y, z)
MISSION = [
    (0.0, 0.0, 0.0, 1.0),
    (5.0, 1.0, 1.0, 1.5),
    (10.0, -1.0, 0.5, 1.0),
    (15.0, 0.0, 0.0, 1.2),
]
MISSION_T = 20.0


def mission_ref(t: float) -> np.ndarray:
    ref = MISSION[0][1:]
    for ts, *r in MISSION:
        if t >= ts:
            ref = r
    return np.array(ref, dtype=np.float64)


SCENARIOS = {
    "takeoff_hover": dict(T=10.0, p0=[0, 0, 0], eul0=[0, 0, 0], ref=lambda t: np.array([0.0, 0.0, 1.0])),
    "waypoints": dict(T=MISSION_T, p0=[0, 0, 0], eul0=[0, 0, 0], ref=mission_ref),
    "tilt_recovery": dict(T=8.0, p0=[0.5, -0.5, 1.5], eul0=[np.radians(30), np.radians(-25), np.radians(20)],
                          w0=[2.0, -1.5, 1.0], ref=lambda t: np.array([0.0, 0.0, 1.5])),
    "wind_gust": dict(T=10.0, p0=[0, 0, 1.0], eul0=[0, 0, 0], ref=lambda t: np.array([0.0, 0.0, 1.0]),
                      force=lambda t: np.array([1.0, -0.6, 0.0]) if 2.0 <= t < 5.0 else np.zeros(3)),
    # model mismatch: real drone 10% heavier than the nominal model + steady side wind
    "model_mismatch": dict(T=10.0, p0=[0, 0, 1.0], eul0=[0, 0, 0], ref=lambda t: np.array([0.0, 0.0, 1.0]),
                           mass_scale=1.10, force=lambda t: np.array([0.4, 0.3, 0.0])),
}


def simulate(controller, P: QuadParams, scenario: dict, n: int = 1, init_noise=None, rng=None):
    """Closed loop. `controller(sim, p_ref) -> u (n,4)`; must expose .reset()."""
    sim = QuadBatch(n, P)
    p0 = np.tile(np.asarray(scenario["p0"], float), (n, 1))
    eul0 = np.tile(np.asarray(scenario["eul0"], float), (n, 1))
    w0 = np.tile(np.asarray(scenario.get("w0", [0, 0, 0]), float), (n, 1))
    if init_noise is not None:
        rng = rng or np.random.default_rng(0)
        p0 = p0 + rng.uniform(-1, 1, (n, 3)) * init_noise.get("p", 0)
        eul0 = eul0 + rng.uniform(-1, 1, (n, 3)) * init_noise.get("eul", 0)
        w0 = w0 + rng.uniform(-1, 1, (n, 3)) * init_noise.get("w", 0)
        p0[:, 2] = np.maximum(p0[:, 2], 0.0)
    on_ground = p0[:, 2] <= 0.0
    T0 = np.where(on_ground[:, None], 0.0, P.mass * P.g / 4)
    sim.set_state(slice(None), p0, np.zeros((n, 3)), euler_to_quat(*eul0.T), w0, T0 * np.ones((n, 4)))
    sim.mass_scale[:] = scenario.get("mass_scale", 1.0)
    controller.reset()
    steps = int(round(scenario["T"] / P.dt))
    log = {k: np.zeros((steps, n, d)) for k, d in [("p", 3), ("v", 3), ("eul", 3), ("w", 3), ("u", 4), ("ref", 3)]}
    log["t"] = np.arange(steps) * P.dt
    crashed = np.zeros(n, bool)
    for k in range(steps):
        t = k * P.dt
        ref = np.tile(scenario["ref"](t), (n, 1))
        if "force" in scenario:
            sim.ext_force[:] = scenario["force"](t)
        u = controller(sim, ref)
        log["p"][k], log["v"][k], log["eul"][k], log["w"][k] = sim.p, sim.v, sim.euler, sim.w
        log["u"][k], log["ref"][k] = u, ref
        sim.step(u)
        eul = sim.euler
        crashed |= (np.abs(eul[:, 0]) > np.radians(80)) | (np.abs(eul[:, 1]) > np.radians(80)) \
            | (np.linalg.norm(sim.p - ref, axis=1) > 5.0) | ~np.isfinite(sim.p).all(axis=1)
    log["crashed"] = crashed
    return log


def segment_bounds(scenario_name: str, T: float):
    """Time windows (start, end) of constant setpoints, used for settling metrics."""
    if scenario_name == "waypoints":
        ts = [m[0] for m in MISSION] + [MISSION_T]
        return list(zip(ts[:-1], ts[1:]))
    return [(0.0, T)]


def metrics(log: dict, scenario_name: str, dt: float, ss_window: float = 1.0) -> dict:
    """Metrics for vehicle 0 (or averaged over the batch)."""
    t, p, ref, eul, u = log["t"], log["p"], log["ref"], log["eul"], log["u"]
    err = np.linalg.norm(p - ref, axis=2)  # (steps, n)
    T = t[-1] + dt
    ss, settle, overshoot = [], [], []
    for (a, b) in segment_bounds(scenario_name, T):
        idx = (t >= a) & (t < b)
        tail = (t >= b - ss_window) & (t < b)
        ss.append(err[tail].mean(axis=0))
        e_seg = err[idx]
        # settling time: last time error > 0.1 m within the segment
        above = e_seg > 0.10
        last = np.where(above.any(axis=0), (above.shape[0] - np.argmax(above[::-1], axis=0)) * dt, 0.0)
        settle.append(last)
        r0 = ref[idx][0]
        p_start = p[idx][0]
        dist0 = np.linalg.norm(r0 - p_start, axis=1)
        # overshoot = max progress beyond target along the step direction
        dirv = (r0 - p_start) / np.maximum(dist0[:, None], 1e-6)
        proj = np.einsum("tnd,nd->tn", p[idx] - r0, dirv)
        overshoot.append(np.where(dist0 > 0.2, np.maximum(proj.max(axis=0), 0.0), 0.0))
    du = np.abs(np.diff(u, axis=0))  # (steps-1, n, 4)
    tilt = np.degrees(np.sqrt(eul[..., 0] ** 2 + eul[..., 1] ** 2))
    yaw_err = np.degrees(np.abs(wrap_pi(eul[..., 2])))
    half = t >= 0  # all
    out = dict(
        crash_rate=float(log["crashed"].mean()),
        ss_pos_err_m=float(np.mean(ss)),               # mean over segments & vehicles
        ss_pos_err_max_m=float(np.max(ss)),
        pos_rmse_m=float(np.sqrt((err[half] ** 2).mean())),
        settle_time_s=float(np.mean(settle)),
        overshoot_m=float(np.mean(overshoot)),
        max_tilt_deg=float(tilt.max()),
        ss_tilt_deg=float(tilt[t >= T - ss_window].mean()),
        ss_yaw_err_deg=float(yaw_err[t >= T - ss_window].mean()),
        motor_du_mean=float(du.mean()),                # mean |u_k - u_{k-1}|
        motor_du_max=float(du.max()),
        motor_u_std_ss=float(u[t >= T - ss_window].std(axis=0).mean()),
        energy_u=float(u.mean()),
    )
    return out
