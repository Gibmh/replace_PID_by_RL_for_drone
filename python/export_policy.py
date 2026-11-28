"""Export the trained PPO actor to models/export/ (policy_weights.mat for MATLAB + policy.onnx).

usage: python export_policy.py --model ../models/v1/best.zip
Also verifies numerically that the exported forward pass == SB3 deterministic action.
"""
import argparse
import json
import os
import shutil

import numpy as np
import onnxruntime as ort
import scipy.io as sio
import torch
from stable_baselines3 import PPO

from quadrl.dynamics import ROOT, load_params

EXPORT_DIR = os.path.join(ROOT, "models", "export")


class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.body = policy.mlp_extractor.policy_net
        self.head = policy.action_net

    def forward(self, obs):
        return torch.clamp(self.head(self.body(obs)), -1.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "final", "best.zip"))
    args = ap.parse_args()
    run_dir = os.path.dirname(os.path.abspath(args.model))
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))["env"]
    model = PPO.load(args.model, device="cpu")
    P = load_params()
    os.makedirs(EXPORT_DIR, exist_ok=True)

    lins = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    acts = [m for m in model.policy.mlp_extractor.policy_net if not isinstance(m, torch.nn.Linear)]
    assert all(isinstance(a, torch.nn.Tanh) for a in acts), "export assumes tanh hidden activations"
    d = {"n_hidden": len(lins), "u_hover": P.u_hover, "dt": P.dt, "cfg_json": json.dumps(cfg),
         "Wout": model.policy.action_net.weight.detach().numpy(), "bout": model.policy.action_net.bias.detach().numpy()}
    for i, l in enumerate(lins, 1):
        d[f"W{i}"] = l.weight.detach().numpy()
        d[f"b{i}"] = l.bias.detach().numpy()
    sio.savemat(os.path.join(EXPORT_DIR, "policy_weights.mat"), d)

    actor = Actor(model.policy).eval()
    n_obs = model.observation_space.shape[0]
    onnx_path = os.path.join(EXPORT_DIR, "policy.onnx")
    torch.onnx.export(actor, torch.zeros(1, n_obs), onnx_path, input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17, dynamo=False)
    shutil.copy(os.path.join(run_dir, "config.json"), os.path.join(EXPORT_DIR, "train_config.json"))
    shutil.copy(args.model, os.path.join(EXPORT_DIR, "policy_sb3.zip"))

    # ---- verification: SB3 vs numpy re-implementation vs ONNX runtime
    obs = np.random.default_rng(0).normal(0, 0.5, (256, n_obs)).astype(np.float32)
    a_sb3, _ = model.predict(obs, deterministic=True)
    h = obs.astype(np.float64)
    for i in range(1, len(lins) + 1):
        h = np.tanh(h @ d[f"W{i}"].T + d[f"b{i}"])
    a_np = np.clip(h @ d["Wout"].T + d["bout"], -1, 1)
    a_onnx = ort.InferenceSession(onnx_path).run(None, {"obs": obs})[0]
    print("max |sb3-numpy| =", np.abs(a_sb3 - a_np).max(), " max |sb3-onnx| =", np.abs(a_sb3 - a_onnx).max())
    assert np.abs(a_sb3 - a_np).max() < 1e-4 and np.abs(a_sb3 - a_onnx).max() < 1e-4
    print("exported to", EXPORT_DIR)


if __name__ == "__main__":
    main()
