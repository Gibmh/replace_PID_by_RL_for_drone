"""Plot training/evaluation curves from models/<run>/eval_history.jsonl -> results/training_<run>.png"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from quadrl.dynamics import ROOT  # noqa: E402


def main(runs):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for run in runs:
        f = os.path.join(ROOT, "models", run, "eval_history.jsonl")
        if not os.path.exists(f):
            continue
        H = [json.loads(line) for line in open(f, encoding="utf-8")]
        s = np.array([h["steps"] for h in H]) / 1e6
        ax[0, 0].plot(s, [h["train_ep_rew"] for h in H], label=run)
        ax[0, 1].plot(s, [h["train_crash"] for h in H], label=run)
        ss = [np.mean([m["ss_pos_err_m"] for m in h["metrics"].values()]) for h in H]
        ax[1, 0].semilogy(s, ss, label=run)
        ax[1, 1].plot(s, [np.mean([m["motor_du_mean"] for m in h["metrics"].values()]) for h in H], label=run)
    ax[0, 0].set_title("train episode return (raw reward)")
    ax[0, 1].set_title("train crash fraction (per episode)")
    ax[1, 0].set_title("eval: mean steady-state position error [m]")
    ax[1, 0].axhline(0.1, c="g", ls="--", lw=1)
    ax[1, 1].set_title("eval: mean |du| per step (motor smoothness)")
    for a in ax.flat:
        a.set_xlabel("environment steps [M]"); a.grid(alpha=.3); a.legend()
    out = os.path.join(ROOT, "results", "training_curves.png")
    fig.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1:] or ["v1", "v2"])
