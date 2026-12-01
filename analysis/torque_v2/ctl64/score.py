# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
"""Score out_ctl64 (Chief 2026-11-24 15:45: A PI heading hold, B 64-draw P-only reruns, C ctrl-vs-ctrl seed spread).
Per run (t 20-100 s): fell, body vx, median/max |heading err| (deg), sat fraction, body yaw rate (deg/s), PI integral |I| (rad/s).
Per case: median and p95 over draws, Atlas gate fails (median|err|<=3, max|err|<=6, sat<5%), paired delta vs its reference
(same DR model and same --seed), and C: ctrl-vs-ctrl delta with a different seed on the same model.
Regression: P_ctrl/P_r-5/P_r-8/P_woz412/P_y* k00-31 must be bit-identical to the earlier 32-draw runs."""
import json, os
import numpy as np
W = os.path.expanduser("~/quack-core/hinton/torque_v2"); O = f"{W}/out_ctl64"; STEADY = slice(1000, None); DT = 0.02
def row(run):
    g = json.load(open(f"{run}/gates.json")); hh = np.load(f"{run}/heading_hold.npy")[STEADY]
    err = np.degrees(np.abs(hh[:, 1])); psi = np.degrees(np.unwrap(hh[:, 0])); t = np.arange(len(psi)) * DT
    r = {"fell": bool(g["fell"]), "body_vx": g["body_vx_steady"], "hdg10": g["heading_drift_deg_per_10s_steady"],
         "errmed": float(np.median(err)), "errmax": float(err.max()), "sat": float(hh[:, 3].mean()),
         "yaw_rate": float(np.polyfit(t, psi, 1)[0])}
    if hh.shape[1] > 4:
        r["I_mean"] = float(hh[:, 4].mean()); r["I_absmax"] = float(np.abs(hh[:, 4]).max())
        r["I_atclamp"] = float((np.abs(hh[:, 4]) >= 0.05 - 1e-9).mean())
    return r
cases = sorted(d for d in os.listdir(O) if os.path.isdir(f"{O}/{d}"))
res = {c: {f"{k}/{s}": row(f"{O}/{c}/{k}/{s}") for k in ("dr", "nom") if os.path.isdir(f"{O}/{c}/{k}") for s in sorted(os.listdir(f"{O}/{c}/{k}"))} for c in cases}
json.dump(res, open(f"{O}/score_ctl64.json", "w"), indent=1)
REF = {"P_r-5": "P_ctrl", "P_r-8": "P_ctrl", "P_woz412": "P_ctrl", "PI_y0": "P_ctrl",
       "P_ctrl_s1000": "P_ctrl", "P_ctrl_s2000": "P_ctrl", "PI_y0_s1000": "PI_y0", "PI_y0_s2000": "PI_y0"}
for c in cases:
    if c.startswith("PI_y") and c[3:] not in ("y0", "y0_s1000", "y0_s2000"): REF[c] = "P_" + c[3:]
    if c.startswith("P_y"): REF[c] = "P_ctrl"
q = lambda x, p: round(float(np.percentile(x, p)), 3)
summ = {}
for c in cases:
    for kind in ("dr", "nom"):
        r = {k: v for k, v in res[c].items() if k.startswith(kind)}
        if not r: continue
        f = lambda key: np.array([r[k][key] for k in r])
        fails = (f("errmed") > 3) | (f("errmax") > 6) | (f("sat") >= 0.05)
        s = dict(n=len(r), falls=int(f("fell").sum()), vx_mean=round(float(f("body_vx").mean()), 4),
                 errmed_median=q(f("errmed"), 50), errmed_p95=q(f("errmed"), 95), errmed_worst=round(float(f("errmed").max()), 3),
                 errmax_median=q(f("errmax"), 50), errmax_p95=q(f("errmax"), 95), sat_mean=round(float(f("sat").mean()), 3),
                 gate_fails=int(fails.sum()), fail_keys=[k for k, x in zip(r, fails) if x][:12],
                 hdg10_median=q(f("hdg10"), 50), yaw_rate_median=q(f("yaw_rate"), 50))
        if "I_mean" in next(iter(r.values())):
            s.update(I_mean_median=q(f("I_mean"), 50), I_absmax_max=round(float(f("I_absmax").max()), 4), I_atclamp_mean=round(float(f("I_atclamp").mean()), 3))
        ref = REF.get(c)
        if ref and ref in res:
            keys = [k for k in r if k in res[ref]]
            d = np.array([r[k]["errmed"] - res[ref][k]["errmed"] for k in keys]); dv = np.array([r[k]["body_vx"] / res[ref][k]["body_vx"] for k in keys])
            s.update(ref=ref, d_errmed_median=q(d, 50), d_errmed_p95=q(d, 95), d_errmed_absp95=q(np.abs(d), 95), d_errmed_max=round(float(d.max()), 3),
                     vx_ratio_mean=round(float(np.mean(dv)), 3), vx_ratio_min=round(float(dv.min()), 3))
        summ[f"{c}/{kind}"] = s; print(c, kind, s)
# regression vs the earlier 32-draw runs (bit-identical arrays)
OLD = {"P_ctrl": f"{W}/out_headq/dr", "P_woz412": f"{W}/out_head_hh/hh_woz412/walk"}
for p in ("r-5", "r-8", "y+5", "y-5"): OLD[f"P_{p}"] = f"{W}/out_overlay_sweep/walk/{p}/dr"
for p in ("y+2", "y-2", "y+3", "y-3"): OLD[f"P_{p}"] = f"{W}/out_overlay_brk/walk/{p}/dr"
reg = {}
for c, od in OLD.items():
    ok = [all(np.array_equal(np.load(f"{O}/{c}/dr/k{k:02d}/{a}.npy"), np.load(f"{od}/k{k:02d}/{a}.npy")) for a in ("base_qpos", "motor_targets", "heading_hold"))
          for k in range(32) if os.path.exists(f"{od}/k{k:02d}/base_qpos.npy") and os.path.exists(f"{O}/{c}/dr/k{k:02d}/base_qpos.npy")]
    reg[c] = f"{sum(ok)}/{len(ok)} bit-identical"; print("regression", c, reg[c])
summ["_regression"] = reg
json.dump(summ, open(f"{O}/summary_ctl64.json", "w"), indent=1)
