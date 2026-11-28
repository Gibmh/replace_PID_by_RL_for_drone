"""Train a PPO policy that outputs the 4 motor commands directly.

usage: python train.py --run v1 --steps 20000000
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from quadrl.dynamics import ROOT, load_params
from quadrl.env import QuadMotorVecEnv, RLAgent, load_env_cfg
from quadrl.evaluation import evaluate_agent, judge, score, strip

PPO_DEFAULTS = dict(n_envs=64, n_steps=256, batch_size=4096, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                    lr=3e-4, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                    pi=[128, 128], vf=[256, 256], log_std_init=-1.6, target_kl=None)


def numpy_policy(model):
    pol = model.policy

    def f(obs):
        with torch.no_grad():
            a = pol._predict(torch.as_tensor(obs, dtype=torch.float32), deterministic=True)
        return a.numpy().astype(np.float64)
    return f


class EvalCallback(BaseCallback):
    def __init__(self, run_dir, P, cfg, every=500_000):
        super().__init__()
        self.run_dir, self.P, self.cfg, self.every = run_dir, P, cfg, every
        self.next_eval, self.best = every, np.inf
        self.ep_buf = []
        self.hist_file = os.path.join(run_dir, "eval_history.jsonl")
        self.t0 = time.time()

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.ep_buf.append(info["episode"])
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self._evaluate()
        return True

    def _evaluate(self):
        agent = RLAgent(numpy_policy(self.model), self.P, self.cfg)
        res = evaluate_agent(agent, self.P, n_robust=16)
        ok, fails = judge(res)
        sc = score(res)
        eps = self.ep_buf[-2000:]
        rec = dict(steps=self.num_timesteps, wall_min=(time.time() - self.t0) / 60, score=sc, ok=ok,
                   n_fail=len(fails), fails=fails[:6],
                   train_ep_rew=float(np.mean([e["r"] for e in eps])) if eps else None,
                   train_ep_len=float(np.mean([e["l"] for e in eps])) if eps else None,
                   train_crash=float(np.mean([e["crash"] for e in eps])) if eps else None,
                   std=float(torch.exp(self.model.policy.log_std.detach()).mean()),
                   metrics=strip(res))
        with open(self.hist_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        short = {k: (round(v["ss_pos_err_m"], 3), round(v["crash_rate"], 2), round(v["motor_du_mean"], 4))
                 for k, v in rec["metrics"].items()}
        print(f"[eval] {self.num_timesteps/1e6:.1f}M  {rec['wall_min']:.1f}min  score={sc:.3f} ok={ok} "
              f"eplen={rec['train_ep_len']} crash={rec['train_crash']} std={rec['std']:.3f}\n   {short}", flush=True)
        self.model.save(os.path.join(self.run_dir, "latest"))
        if ok and not getattr(self, "_ok_saved", False):
            self._ok_saved = True
        # keep the best checkpoint; any passing checkpoint beats any failing one
        key = sc - (1000 if ok else 0)
        if key < self.best:
            self.best = key
            self.model.save(os.path.join(self.run_dir, "best"))
            with open(os.path.join(self.run_dir, "best_eval.json"), "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=1)
            print("   -> new best", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--steps", type=float, default=20e6)
    ap.add_argument("--eval_every", type=float, default=1e6)
    ap.add_argument("--env_cfg", default=None, help="json file overriding config/rl_config.json")
    ap.add_argument("--ppo_cfg", default=None, help="json overriding PPO defaults")
    ap.add_argument("--init", default=None, help="warm-start from a saved model zip")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(4)
    run_dir = os.path.join(ROOT, "models", args.run)
    os.makedirs(run_dir, exist_ok=True)
    P = load_params()
    cfg = load_env_cfg(args.env_cfg) if args.env_cfg else load_env_cfg()
    hp = dict(PPO_DEFAULTS)
    if args.ppo_cfg:
        with open(args.ppo_cfg, encoding="utf-8") as f:
            hp.update(json.load(f))
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(env=cfg, ppo=hp, args=vars(args)), f, indent=1)

    venv = VecNormalize(QuadMotorVecEnv(hp["n_envs"], cfg, P, seed=args.seed), norm_obs=False, norm_reward=True,
                        gamma=hp["gamma"])
    lr0 = hp["lr"]
    if args.init:
        model = PPO.load(args.init, env=venv, device="cpu")
        model.learning_rate = lambda f: lr0 * f
        model._setup_lr_schedule()
    else:
        model = PPO("MlpPolicy", venv, n_steps=hp["n_steps"], batch_size=hp["batch_size"], n_epochs=hp["n_epochs"],
                    gamma=hp["gamma"], gae_lambda=hp["gae_lambda"], learning_rate=lambda f: lr0 * f,
                    clip_range=hp["clip_range"], ent_coef=hp["ent_coef"], vf_coef=hp["vf_coef"],
                    max_grad_norm=hp["max_grad_norm"], target_kl=hp["target_kl"], seed=args.seed, device="cpu",
                    policy_kwargs=dict(net_arch=dict(pi=hp["pi"], vf=hp["vf"]), activation_fn=torch.nn.Tanh,
                                       log_std_init=hp["log_std_init"]),
                    verbose=0)
    cb = EvalCallback(run_dir, P, cfg, every=int(args.eval_every))
    t0 = time.time()
    model.learn(total_timesteps=int(args.steps), callback=cb, progress_bar=False)
    cb._evaluate()
    model.save(os.path.join(run_dir, "final"))
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
