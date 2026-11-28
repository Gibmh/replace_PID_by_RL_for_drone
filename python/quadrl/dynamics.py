"""Batched 6-DOF quadcopter (X configuration) rigid-body dynamics.

State per vehicle (N vehicles simulated in parallel with numpy):
    p  (3)  position, world ENU frame [m]
    v  (3)  velocity, world frame [m/s]
    q  (4)  attitude quaternion body->world, [w, x, y, z]
    w  (3)  body angular rate (FLU) [rad/s]
    T  (4)  actual motor thrusts [N] (first-order motor lag)
Input: u (4) normalized motor commands in [0, 1]  ->  T_cmd = u * T_max.
Integration: RK4 at physics_dt, zero-order hold of u over control_dt.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(ROOT, "config", "quad_params.json")


@dataclass
class QuadParams:
    mass: float
    g: float
    L: float
    J: np.ndarray  # (3,)
    kf: float
    c_tau: float
    T_max: float
    tau_m: float
    drag: np.ndarray  # (3,)
    mpos: np.ndarray  # (4,2) motor xy positions [m]
    spin: np.ndarray  # (4,)
    dt: float
    dt_phys: float

    @property
    def u_hover(self) -> float:
        return self.mass * self.g / (4.0 * self.T_max)

    @property
    def mixer(self) -> np.ndarray:
        """M such that [F, tau_x, tau_y, tau_z] = M @ T (T = 4 motor thrusts)."""
        x, y = self.mpos[:, 0], self.mpos[:, 1]
        return np.vstack([np.ones(4), y, -x, self.c_tau * self.spin])


def load_params(path: str = DEFAULT_CONFIG) -> QuadParams:
    with open(path, "r", encoding="utf-8") as f:
        c = json.load(f)
    d = c["arm_length"] / np.sqrt(2.0)
    return QuadParams(
        mass=c["mass"], g=c["gravity"], L=c["arm_length"],
        J=np.array(c["inertia"], dtype=np.float64),
        kf=c["thrust_coeff_kf"], c_tau=c["torque_to_thrust_ratio"],
        T_max=c["max_thrust_per_motor"], tau_m=c["motor_time_constant"],
        drag=np.array(c["linear_drag"], dtype=np.float64),
        mpos=np.array(c["motor_positions_xy"], dtype=np.float64) * d,
        spin=np.array(c["motor_spin_dir"], dtype=np.float64),
        dt=c["control_dt"], dt_phys=c["physics_dt"],
    )


# ---------------------------------------------------------------- math utils
def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(N,4) [w,x,y,z] -> (N,3,3) rotation body->world."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def euler_to_quat(roll, pitch, yaw) -> np.ndarray:
    """ZYX Euler -> quaternion (N,4)."""
    roll, pitch, yaw = map(np.atleast_1d, (roll, pitch, yaw))
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], axis=-1)


def rot_to_euler(R: np.ndarray) -> np.ndarray:
    """(N,3,3) -> (N,3) roll, pitch, yaw (ZYX)."""
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    pitch = -np.arcsin(np.clip(R[:, 2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return np.stack([roll, pitch, yaw], axis=-1)


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- simulator
class QuadBatch:
    """N quadcopters integrated in parallel."""

    def __init__(self, n: int, params: QuadParams | None = None):
        self.P = params or load_params()
        self.n = n
        self.p = np.zeros((n, 3))
        self.v = np.zeros((n, 3))
        self.q = np.tile([1.0, 0, 0, 0], (n, 1))
        self.w = np.zeros((n, 3))
        self.T = np.full((n, 4), self.P.mass * self.P.g / 4)
        # per-vehicle multipliers (domain randomisation); 1.0 = nominal
        self.mass_scale = np.ones(n)
        self.thrust_scale = np.ones((n, 4))
        self.ext_force = np.zeros((n, 3))  # world-frame disturbance force [N]

    # ---- state helpers
    def set_state(self, idx, p, v, q, w, T=None):
        self.p[idx], self.v[idx], self.q[idx], self.w[idx] = p, v, q, w
        if T is None:
            T = self.P.mass * self.P.g / 4 * np.ones((np.size(idx) if np.ndim(idx) else 1, 4))
        self.T[idx] = T

    @property
    def R(self):
        return quat_to_rot(self.q)

    @property
    def euler(self):
        return rot_to_euler(self.R)

    # ---- dynamics
    def _deriv(self, p, v, q, w, T, T_cmd):
        P = self.P
        m = P.mass * self.mass_scale[:, None]
        R = quat_to_rot(q)
        F = T.sum(axis=1)
        acc = R[:, :, 2] * F[:, None] / m
        acc[:, 2] -= P.g
        acc += (-P.drag * v + self.ext_force) / m
        wrench = T @ P.mixer.T  # (N,4): F, tx, ty, tz
        tau = wrench[:, 1:]
        Jw = w * P.J
        wdot = (tau - np.cross(w, Jw)) / P.J
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
        qdot = 0.5 * np.stack([
            -qx * wx - qy * wy - qz * wz,
            qw * wx + qy * wz - qz * wy,
            qw * wy - qx * wz + qz * wx,
            qw * wz + qx * wy - qy * wx,
        ], axis=-1)
        Tdot = (T_cmd - T) / P.tau_m
        return v, acc, qdot, wdot, Tdot

    def step(self, u: np.ndarray):
        """Advance one control period with motor commands u (N,4) in [0,1]."""
        P = self.P
        u = np.clip(u, 0.0, 1.0)
        T_cmd = u * P.T_max * self.thrust_scale
        h = P.dt_phys
        for _ in range(int(round(P.dt / P.dt_phys))):
            s = (self.p, self.v, self.q, self.w, self.T)
            k1 = self._deriv(*s, T_cmd)
            k2 = self._deriv(*[x + 0.5 * h * k for x, k in zip(s, k1)], T_cmd)
            k3 = self._deriv(*[x + 0.5 * h * k for x, k in zip(s, k2)], T_cmd)
            k4 = self._deriv(*[x + h * k for x, k in zip(s, k3)], T_cmd)
            new = [x + h / 6.0 * (a + 2 * b + 2 * c + d) for x, a, b, c, d in zip(s, k1, k2, k3, k4)]
            self.p, self.v, self.q, self.w, self.T = new
            self.q /= np.linalg.norm(self.q, axis=1, keepdims=True)
            self._ground()

    def _ground(self):
        """Simple rigid floor at z=0: no penetration, resting contact."""
        hit = self.p[:, 2] < 0.0
        if np.any(hit):
            self.p[hit, 2] = 0.0
            down = hit & (self.v[:, 2] < 0)
            self.v[down, 2] = 0.0
            # while sitting on the floor with insufficient thrust, kill sliding
            resting = hit & (self.T.sum(axis=1) < self.P.mass * self.mass_scale * self.P.g)
            self.v[resting] = 0.0
            self.w[resting] = 0.0
