"""Cascaded PID baseline (position -> attitude -> body rate -> mixer -> 4 motors).

Runs at control_dt (100 Hz) — the same rate as the RL policy. Batched over N vehicles.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .dynamics import ROOT, QuadParams, rot_to_euler, wrap_pi

PID_GAINS_FILE = os.path.join(ROOT, "config", "pid_gains.json")

DEFAULT_GAINS = {
    "pos_kp": [1.6, 1.6, 2.5],
    "pos_ki": [0.15, 0.15, 0.6],
    "pos_kd": [2.2, 2.2, 2.5],
    "att_kp": [7.0, 7.0, 3.0],
    "rate_kp": [18.0, 18.0, 8.0],
    "rate_ki": [2.0, 2.0, 1.0],
    "rate_kd": [0.15, 0.15, 0.0],
    "max_tilt_deg": 30.0,
    "max_acc_z": 6.0,
    "max_rate": [6.0, 6.0, 3.0],
    "int_limit_pos": 2.0,
    "int_limit_rate": 1.0,
}


def load_gains(path: str = PID_GAINS_FILE) -> dict:
    g = dict(DEFAULT_GAINS)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            g.update(json.load(f))
    return g


class CascadedPID:
    def __init__(self, n: int, P: QuadParams, gains: dict | None = None):
        self.P, self.n = P, n
        g = gains or load_gains()
        self.g = g
        a = lambda k: np.asarray(g[k], dtype=np.float64)  # noqa: E731
        self.pos_kp, self.pos_ki, self.pos_kd = a("pos_kp"), a("pos_ki"), a("pos_kd")
        self.att_kp = a("att_kp")
        self.rate_kp, self.rate_ki, self.rate_kd = a("rate_kp"), a("rate_ki"), a("rate_kd")
        self.max_rate = a("max_rate")
        self.Minv = np.linalg.inv(P.mixer)
        self.reset()

    def reset(self, idx=None):
        if idx is None:
            self.i_pos = np.zeros((self.n, 3))
            self.i_rate = np.zeros((self.n, 3))
            self.prev_rate_err = np.zeros((self.n, 3))
        else:
            self.i_pos[idx] = 0
            self.i_rate[idx] = 0
            self.prev_rate_err[idx] = 0

    def __call__(self, p, v, R, w, p_ref, yaw_ref=None):
        P, g, dt = self.P, self.g, self.P.dt
        n = p.shape[0]
        yaw_ref = np.zeros(n) if yaw_ref is None else yaw_ref
        # ---------- position loop -> desired acceleration
        e = p_ref - p
        # conditional integration (anti-windup): only integrate near the setpoint
        near = (np.abs(e) < g.get("int_zone_pos", 0.5)).astype(float)
        self.i_pos = np.clip(self.i_pos + near * e * dt, -g["int_limit_pos"], g["int_limit_pos"])
        a_des = self.pos_kp * e + self.pos_ki * self.i_pos - self.pos_kd * v
        a_des[:, 2] = np.clip(a_des[:, 2], -0.8 * P.g, g["max_acc_z"])
        a_max_xy = P.g * np.tan(np.radians(g["max_tilt_deg"]))
        nxy = np.linalg.norm(a_des[:, :2], axis=1, keepdims=True)
        a_des[:, :2] *= np.minimum(1.0, a_max_xy / np.maximum(nxy, 1e-9))
        # ---------- thrust vector -> attitude setpoint
        f = a_des + np.array([0, 0, P.g])
        cy, sy = np.cos(yaw_ref), np.sin(yaw_ref)
        ax = cy * f[:, 0] + sy * f[:, 1]
        ay = -sy * f[:, 0] + cy * f[:, 1]
        pitch_d = np.arctan2(ax, f[:, 2])
        roll_d = np.arctan2(-ay, np.sqrt(ax ** 2 + f[:, 2] ** 2))
        F = P.mass * np.einsum("ij,ij->i", f, R[:, :, 2])  # project on body z
        F = np.clip(F, 0.0, 4 * P.T_max)
        # ---------- attitude loop -> rate setpoint
        eul = rot_to_euler(R)
        att_err = np.stack([roll_d - eul[:, 0], pitch_d - eul[:, 1], wrap_pi(yaw_ref - eul[:, 2])], axis=-1)
        rate_d = np.clip(self.att_kp * att_err, -self.max_rate, self.max_rate)
        # ---------- rate loop -> torques
        re = rate_d - w
        self.i_rate = np.clip(self.i_rate + re * dt, -g["int_limit_rate"], g["int_limit_rate"])
        dre = (re - self.prev_rate_err) / dt
        self.prev_rate_err = re
        alpha = self.rate_kp * re + self.rate_ki * self.i_rate + self.rate_kd * dre
        tau = alpha * P.J + np.cross(w, w * P.J)
        # ---------- mixer -> motor commands
        T = np.concatenate([F[:, None], tau], axis=1) @ self.Minv.T
        return np.clip(T / P.T_max, 0.0, 1.0)


class PIDAgent:
    """Adapter: controller(sim, p_ref) interface used by scenarios.simulate."""

    def __init__(self, P: QuadParams, n: int = 1, gains: dict | None = None):
        self.P, self.n, self.gains = P, n, gains
        self.pid = None

    def reset(self):
        self.pid = None

    def __call__(self, sim, p_ref):
        if self.pid is None or self.pid.n != sim.n:
            self.pid = CascadedPID(sim.n, self.P, self.gains)
        return self.pid(sim.p, sim.v, sim.R, sim.w, p_ref)
