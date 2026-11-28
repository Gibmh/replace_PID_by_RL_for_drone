"""Auto-tune the cascaded PID baseline (Nelder-Mead on log-gains) and save config/pid_gains.json."""
import json

import numpy as np
from scipy.optimize import minimize

from quadrl.dynamics import load_params
from quadrl.pid import DEFAULT_GAINS, PID_GAINS_FILE, PIDAgent
from quadrl.scenarios import SCENARIOS, metrics, simulate

P = load_params()
KEYS = [("pos_kp", [0, 1]), ("pos_kp", [2]), ("pos_ki", [0, 1]), ("pos_ki", [2]), ("pos_kd", [0, 1]),
        ("pos_kd", [2]), ("att_kp", [0, 1]), ("rate_kp", [0, 1]), ("rate_kd", [0, 1])]


def make_gains(x):
    g = json.loads(json.dumps(DEFAULT_GAINS))
    for (k, idx), xi in zip(KEYS, x):
        for i in idx:
            g[k][i] = float(np.exp(xi))
    return g


def cost(x, verbose=False):
    g = make_gains(x)
    c = 0.0
    for name in ["waypoints", "tilt_recovery", "wind_gust"]:
        m = metrics(simulate(PIDAgent(P, gains=g), P, SCENARIOS[name]), name, P.dt)
        if m["crash_rate"] > 0:
            return 1e3
        c += m["pos_rmse_m"] + 3 * m["ss_pos_err_m"] + 0.05 * m["settle_time_s"] + 1.0 * m["overshoot_m"] \
            + 20 * m["motor_du_mean"] + 0.01 * m["max_tilt_deg"]
        if verbose:
            print(name, {k: round(v, 4) for k, v in m.items()})
    return c


if __name__ == "__main__":
    x0 = np.log([DEFAULT_GAINS[k][idx[0]] for k, idx in KEYS])
    print("initial cost", cost(x0))
    res = minimize(cost, x0, method="Nelder-Mead", options=dict(maxiter=250, xatol=1e-3, fatol=1e-4, disp=True))
    g = make_gains(res.x)
    print("final cost", res.fun)
    cost(res.x, verbose=True)
    with open(PID_GAINS_FILE, "w", encoding="utf-8") as f:
        json.dump(g, f, indent=2)
    print("saved", PID_GAINS_FILE)
