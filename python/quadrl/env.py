"""Vectorised RL environment: the policy commands the 4 motors directly.

Implements the Stable-Baselines3 VecEnv API on top of QuadBatch so N drones are
simulated in one numpy call (much faster than N separate gym envs).
"""
from __future__ import annotations

import json
import os

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from .dynamics import ROOT, QuadBatch, QuadParams, euler_to_quat, load_params, rot_to_euler, wrap_pi

ENV_CFG_FILE = os.path.join(ROOT, "config", "rl_config.json")

DEFAULT_ENV_CFG = {
    "episode_s": 6.0,
    "action_scale": 0.6,          # u = clip(u_hover + action_scale * a, 0, 1), a in [-1,1]^4
    "pos_clip": 2.0,              # coarse position-error channel clip [m]
    "pos_fine": 0.3,              # fine position-error channel scale [m]
    "vel_scale": 2.0,
    "rate_scale": 5.0,
    "use_integral": False,        # append integral of position error to obs
    "int_clip": 1.0,
    # reward weights (per 10 ms step)
    "w_alive": 3.0,
    "w_pos": 1.0,
    "w_pos_bonus": 0.5,
    "pos_bonus_scale": 0.05,
    "w_vel": 0.10,
    "w_tilt": 1.0,
    "w_yaw": 0.2,
    "w_rate": 0.02,
    "w_smooth": 0.5,
    "w_action": 0.02,
    "crash_penalty": 50.0,
    # termination
    "max_tilt_deg": 80.0,
    "max_pos_err": 4.0,
    # reset distribution
    "p_ground_start": 0.2,
    "init_pos_range": 1.5,
    "init_tilt_deg": 30.0,
    "init_yaw_deg": 60.0,
    "init_vel": 1.0,
    "init_rate": 2.0,
    "p_target_switch": 0.5,
    "target_switch_range": 1.5,
    # domain randomisation
    "mass_rand": 0.05,
    "thrust_rand": 0.03,
    "wind_force": 0.3,
}


def load_env_cfg(path: str = ENV_CFG_FILE) -> dict:
    c = dict(DEFAULT_ENV_CFG)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            c.update(json.load(f))
    return c


def obs_dim(cfg: dict) -> int:
    return 25 + (3 if cfg["use_integral"] else 0)


def build_obs(p, v, R, w, ref, last_a, cfg, i_err=None):
    """Observation (all world-frame except body rates). Shared with export/MATLAB."""
    e = ref - p
    n = np.linalg.norm(e, axis=1, keepdims=True)
    e_coarse = e * np.minimum(1.0, cfg["pos_clip"] / np.maximum(n, 1e-9)) / cfg["pos_clip"]
    e_fine = np.clip(e / cfg["pos_fine"], -1.0, 1.0)
    parts = [e_coarse, e_fine, np.clip(v / cfg["vel_scale"], -3, 3), R.reshape(-1, 9),
             np.clip(w / cfg["rate_scale"], -3, 3), last_a]
    if cfg["use_integral"]:
        parts.append(i_err / cfg["int_clip"])
    return np.concatenate(parts, axis=1).astype(np.float32)


def action_to_motor(a, P: QuadParams, cfg):
    return np.clip(P.u_hover + cfg["action_scale"] * np.clip(a, -1, 1), 0.0, 1.0)


class QuadMotorVecEnv(VecEnv):
    def __init__(self, num_envs: int = 64, cfg: dict | None = None, P: QuadParams | None = None, seed: int = 0):
        self.cfg = cfg or load_env_cfg()
        self.P = P or load_params()
        d = obs_dim(self.cfg)
        obs_space = gym.spaces.Box(-np.inf, np.inf, (d,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.render_mode = None
        super().__init__(num_envs, obs_space, act_space)
        self.rng = np.random.default_rng(seed)
        self.sim = QuadBatch(num_envs, self.P)
        self.max_steps = int(round(self.cfg["episode_s"] / self.P.dt))
        n = num_envs
        self.ref = np.zeros((n, 3))
        self.last_a = np.zeros((n, 4))
        self.i_err = np.zeros((n, 3))
        self.t = np.zeros(n, int)
        self.switch_step = np.full(n, -1)
        self.ep_ret = np.zeros(n)
        self._actions = None
        self.render_mode = None

    # ------------------------------------------------------------ resets
    def _reset_idx(self, idx):
        c, P, r = self.cfg, self.P, self.rng
        k = len(idx)
        if k == 0:
            return
        ref = np.column_stack([r.uniform(-1.5, 1.5, k), r.uniform(-1.5, 1.5, k), r.uniform(0.5, 2.5, k)])
        ground = r.random(k) < c["p_ground_start"]
        p = ref + r.uniform(-1, 1, (k, 3)) * c["init_pos_range"]
        p[:, 2] = np.maximum(p[:, 2], 0.3)
        tilt = np.radians(c["init_tilt_deg"])
        eul = np.column_stack([r.uniform(-tilt, tilt, k), r.uniform(-tilt, tilt, k),
                               r.uniform(-1, 1, k) * np.radians(c["init_yaw_deg"])])
        v = r.uniform(-1, 1, (k, 3)) * c["init_vel"]
        w = r.uniform(-1, 1, (k, 3)) * c["init_rate"]
        T = np.full((k, 4), P.mass * P.g / 4)
        # ground starts: level, at rest, motors off, target 0.5..2 m above
        p[ground] = np.column_stack([ref[ground, 0] + r.uniform(-0.5, 0.5, ground.sum()),
                                     ref[ground, 1] + r.uniform(-0.5, 0.5, ground.sum()),
                                     np.zeros(ground.sum())])
        eul[ground, :2] = 0.0
        v[ground] = 0.0
        w[ground] = 0.0
        T[ground] = 0.0
        self.sim.set_state(idx, p, v, euler_to_quat(*eul.T), w, T)
        self.sim.mass_scale[idx] = 1 + r.uniform(-1, 1, k) * c["mass_rand"]
        self.sim.thrust_scale[idx] = 1 + r.uniform(-1, 1, (k, 4)) * c["thrust_rand"]
        self.sim.ext_force[idx] = r.uniform(-1, 1, (k, 3)) * c["wind_force"]
        self.ref[idx] = ref
        self.last_a[idx] = 0.0
        self.i_err[idx] = 0.0
        self.t[idx] = 0
        self.ep_ret[idx] = 0.0
        sw = r.random(k) < c["p_target_switch"]
        self.switch_step[idx] = np.where(sw, r.integers(self.max_steps // 4, 3 * self.max_steps // 4, k), -1)

    def _obs(self):
        s = self.sim
        return build_obs(s.p, s.v, s.R, s.w, self.ref, self.last_a, self.cfg, self.i_err)

    def reset(self):
        self._reset_idx(np.arange(self.num_envs))
        return self._obs()

    # ------------------------------------------------------------ step
    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float64)

    def step_wait(self):
        c, P, s = self.cfg, self.P, self.sim
        a = np.clip(self._actions, -1, 1)
        # target switch mid-episode (step response from an already-flying state)
        sw = self.t == self.switch_step
        if sw.any():
            k = sw.sum()
            new = self.ref[sw] + self.rng.uniform(-1, 1, (k, 3)) * c["target_switch_range"]
            new[:, :2] = np.clip(new[:, :2], -2.5, 2.5)
            new[:, 2] = np.clip(new[:, 2], 0.5, 3.0)
            self.ref[sw] = new
            self.i_err[sw] = 0.0
        u = action_to_motor(a, P, c)
        s.step(u)
        self.t += 1

        e = self.ref - s.p
        dist = np.linalg.norm(e, axis=1)
        self.i_err = np.clip(self.i_err + np.where(np.abs(e) < 0.5, e, 0.0) * P.dt, -c["int_clip"], c["int_clip"])
        R = s.R
        eul = rot_to_euler(R)
        tilt2 = eul[:, 0] ** 2 + eul[:, 1] ** 2
        yaw_err = np.abs(wrap_pi(eul[:, 2]))
        da = a - self.last_a
        rew = (c["w_alive"]
               - c["w_pos"] * dist
               + c["w_pos_bonus"] * np.exp(-dist / c["pos_bonus_scale"])
               - c["w_vel"] * np.linalg.norm(s.v, axis=1)
               - c["w_tilt"] * tilt2
               - c["w_yaw"] * yaw_err
               - c["w_rate"] * np.sum(s.w ** 2, axis=1)
               - c["w_smooth"] * np.sum(da ** 2, axis=1)
               - c["w_action"] * np.sum(a ** 2, axis=1))
        self.last_a = a.copy()

        crashed = (np.abs(eul[:, 0]) > np.radians(c["max_tilt_deg"])) | \
                  (np.abs(eul[:, 1]) > np.radians(c["max_tilt_deg"])) | \
                  (dist > c["max_pos_err"]) | ~np.isfinite(s.p).all(axis=1)
        rew = np.where(crashed, rew - c["crash_penalty"], rew)
        truncated = (self.t >= self.max_steps) & ~crashed
        dones = crashed | truncated
        self.ep_ret += rew
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        idx = np.flatnonzero(dones)
        for i in idx:
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = bool(truncated[i])
            infos[i]["episode"] = {"r": float(self.ep_ret[i]), "l": int(self.t[i]), "crash": bool(crashed[i])}
        if len(idx):
            self._reset_idx(idx)
            obs[idx] = self._obs()[idx]
        return obs, rew.astype(np.float32), dones, infos

    # ------------------------------------------------------------ boilerplate
    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs


class RLAgent:
    """Closed-loop adapter for scenarios.simulate. `policy(obs)->a` (numpy, deterministic)."""

    def __init__(self, policy, P: QuadParams, cfg: dict):
        self.policy, self.P, self.cfg = policy, P, cfg
        self.last_a = None
        self.i_err = None
        self.prev_ref = None

    def reset(self):
        self.last_a = None

    def __call__(self, sim, ref):
        if self.last_a is None:
            self.last_a = np.zeros((sim.n, 4))
            self.i_err = np.zeros((sim.n, 3))
        else:
            # same ordering as the env: integrate error of the *previous* setpoint after the step
            c, e = self.cfg, self.prev_ref - sim.p
            self.i_err = np.clip(self.i_err + np.where(np.abs(e) < 0.5, e, 0.0) * self.P.dt,
                                 -c["int_clip"], c["int_clip"])
        changed = np.any(ref != self.prev_ref, axis=1)
        self.i_err[changed] = 0.0
        self.prev_ref = ref.copy()
        obs = build_obs(sim.p, sim.v, sim.R, sim.w, ref, self.last_a, self.cfg, self.i_err)
        a = np.clip(self.policy(obs), -1, 1)
        self.last_a = a
        return action_to_motor(a, self.P, self.cfg)
