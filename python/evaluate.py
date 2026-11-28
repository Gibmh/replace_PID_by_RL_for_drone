"""Evaluate exported RL policy vs PID in the Python simulator.

Writes results/python/{<scenario>.png, metrics_python.csv, metrics_python.json, logs_python.mat}
and prints the pass/fail verdict against the 'OK' criteria.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

from quadrl.dynamics import ROOT, load_params  # noqa: E402
from quadrl.env import RLAgent  # noqa: E402
from quadrl.evaluation import CRITERIA, evaluate_agent, judge, strip  # noqa: E402
from quadrl.pid import PIDAgent  # noqa: E402

OUT = os.path.join(ROOT, "results", "python")
EXPORT = os.path.join(ROOT, "models", "export", "policy_weights.mat")


def load_exported_policy(path=EXPORT):
    d = sio.loadmat(path)
    n = int(d["n_hidden"].squeeze())
    Ws = [(d[f"W{i}"].astype(np.float32), d[f"b{i}"].ravel().astype(np.float32)) for i in range(1, n + 1)]
    Wo, bo = d["Wout"].astype(np.float32), d["bout"].ravel().astype(np.float32)
    cfg = json.loads(str(d["cfg_json"].squeeze()))

    def policy(obs):
        h = obs.astype(np.float32)
        for W, b in Ws:
            h = np.tanh(h @ W.T + b)
        return (h @ Wo.T + bo).astype(np.float64)
    return policy, cfg


def plot(name, lp, lr, file):
    t = lp["t"]
    fig, ax = plt.subplots(3, 3, figsize=(16, 10), constrained_layout=True)
    fig.suptitle(f"RL (PPO, direct 4-motor) vs cascaded PID — {name}", fontweight="bold")
    cP, cR = "#0072BD", "#D95319"
    for k, lab in enumerate(["x [m]", "y [m]", "z [m]"]):
        a = ax[0, k]
        a.plot(t, lp["ref"][:, 0, k], "k--", lw=1, label="reference")
        a.plot(t, lp["p"][:, 0, k], c=cP, lw=1.4, label="PID")
        a.plot(t, lr["p"][:, 0, k], c=cR, lw=1.4, label="RL")
        a.set_ylabel(lab); a.grid(alpha=.3)
    ax[0, 0].legend()
    for k, lab in enumerate(["roll [deg]", "pitch [deg]", "yaw [deg]"]):
        a = ax[1, k]
        a.plot(t, np.degrees(lp["eul"][:, 0, k]), c=cP, lw=1.2, label="PID")
        a.plot(t, np.degrees(lr["eul"][:, 0, k]), c=cR, lw=1.2, label="RL")
        a.axhline(0, c="k", lw=.6, ls=":"); a.set_ylabel(lab); a.grid(alpha=.3)
    for j, (lg, ttl) in enumerate([(lp, "PID: 4 motors"), (lr, "RL: 4 motors")]):
        a = ax[2, j]
        for m in range(4):
            a.plot(t, lg["u"][:, 0, m], lw=1, label=f"M{m+1}")
        a.set_ylim(0, 1); a.set_title(ttl); a.set_ylabel("motor cmd u"); a.grid(alpha=.3)
    ax[2, 0].legend(ncol=4, fontsize=8)
    a = ax[2, 2]
    err_p = np.linalg.norm(lp["p"][:, 0] - lp["ref"][:, 0], axis=1)
    err_r = np.linalg.norm(lr["p"][:, 0] - lr["ref"][:, 0], axis=1)
    a.semilogy(t, err_p + 1e-4, c=cP, label="PID"); a.semilogy(t, err_r + 1e-4, c=cR, label="RL")
    a.axhline(0.1, c="g", ls="--", lw=1, label="0.1 m"); a.set_title("position error |e| [m]")
    a.legend(); a.grid(alpha=.3, which="both")
    for a in ax.flat:
        a.set_xlabel("t [s]")
    fig.savefig(file, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    P = load_params()
    policy, cfg = load_exported_policy()
    res_pid = evaluate_agent(PIDAgent(P), P, n_robust=64)
    res_rl = evaluate_agent(RLAgent(policy, P, cfg), P, n_robust=64)
    rows, mat = [], {}
    for name in res_pid:
        for ctl, res in [("PID", res_pid), ("RL", res_rl)]:
            m = {k: v for k, v in res[name].items() if not k.startswith("_")}
            rows.append(dict(scenario=name, controller=ctl, **m))
            if name != "robust_random_init":
                mat[f"{name}_{ctl.lower()}_p"] = res[name]["_log"]["p"][:, 0]
                mat[f"{name}_{ctl.lower()}_u"] = res[name]["_log"]["u"][:, 0]
        if name != "robust_random_init":
            plot(name, res_pid[name]["_log"], res_rl[name]["_log"], os.path.join(OUT, f"{name}.png"))
    sio.savemat(os.path.join(OUT, "logs_python.mat"), mat)
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "metrics_python.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(round(r[k], 5)) if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    ok_rl, fails_rl = judge(res_rl)
    ok_pid, fails_pid = judge(res_pid)
    summary = dict(criteria=CRITERIA, rl_ok=ok_rl, rl_fails=fails_rl, pid_ok=ok_pid, pid_fails=fails_pid,
                   rl=strip(res_rl), pid=strip(res_pid))
    with open(os.path.join(OUT, "metrics_python.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    show = ["crash_rate", "ss_pos_err_m", "pos_rmse_m", "settle_time_s", "overshoot_m", "max_tilt_deg",
            "ss_tilt_deg", "ss_yaw_err_deg", "motor_du_mean"]
    print(f"{'scenario':20s}{'ctl':5s}" + "".join(f"{s[:13]:>14s}" for s in show))
    for r in rows:
        print(f"{r['scenario']:20s}{r['controller']:5s}" + "".join(f"{r[s]:14.4f}" for s in show))
    print("\nRL  verdict:", "OK" if ok_rl else "NOT OK", fails_rl)
    print("PID verdict:", "OK" if ok_pid else "NOT OK", fails_pid)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
