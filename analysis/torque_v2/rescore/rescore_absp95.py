# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
"""Rescore paired delta on BOTH metrics (Chief 2026-12-01 22:40, fixes review Major 1).
No reruns: reads existing out_ctl64 / out_massf8 / out_capf heading_hold.npy.
Per run: errmed = median |heading err| (deg), t >= 20 s. Paired delta d = errmed(case) - errmed(ref), same DR model + same --seed key.
Reports signed p95(d) and p95(|d|); bar (Chief) = p95|d| <= 1.0 deg. Noise floor = ctrl vs ctrl, different seed, same model, same metrics."""
import json, os, sys
import numpy as np
W = os.path.expanduser("~/quack-core/hinton/torque_v2"); STEADY = slice(1000, None); BAR = 1.0
def errmed(run):
    hh = np.load(f"{run}/heading_hold.npy")[STEADY]
    return float(np.median(np.degrees(np.abs(hh[:, 1]))))
_cache = {}
def load(base, c, kind):
    key = (base, c, kind)
    if key not in _cache:
        d = f"{W}/{base}/{c}/{kind}"
        _cache[key] = {s: errmed(f"{d}/{s}") for s in sorted(os.listdir(d))}
    return _cache[key]
def paired(case, ref, kind):
    a, b = load(*case, kind), load(*ref, kind)
    keys = sorted(set(a) & set(b))
    assert len(keys) == len(a) == len(b), (case, ref, kind, len(a), len(b), len(keys))
    return np.array([a[k] - b[k] for k in keys])
def stats(d):
    p = lambda x, q: round(float(np.percentile(x, q)), 3)
    return dict(n=len(d), d_med=p(d, 50), d_p95_signed=p(d, 95), d_p95_abs=p(np.abs(d), 95), d_max=round(float(d.max()), 3),
                d_min=round(float(d.min()), 3), pass_signed=bool(np.percentile(d, 95) <= BAR), pass_abs=bool(np.percentile(np.abs(d), 95) <= BAR))
C = "out_ctl64"; P = (C, "P_ctrl"); PI = (C, "PI_y0")
jobs = []
for s in ("s1000", "s2000"):  # noise floor
    jobs += [("noise", (C, f"P_ctrl_{s}"), P), ("noise", (C, f"PI_y0_{s}"), PI)]
for c in ("P_r-5", "P_r-8", "P_woz412", "P_y+2", "P_y-2", "P_y+3", "P_y-3", "P_y+5", "P_y-5"):
    jobs.append(("ctl64", (C, c), P))
jobs.append(("ctl64", PI, P))
for y in ("y+2", "y-2", "y+3", "y-3", "y+5", "y-5"):
    jobs.append(("ctl64", (C, f"PI_{y}"), (C, f"P_{y}")))
for c in sorted(os.listdir(f"{W}/out_massf8")):
    if os.path.isdir(f"{W}/out_massf8/{c}"):
        jobs.append(("massf8", ("out_massf8", c), P if c.startswith("P_") else PI))
        if c.startswith("PI_"): jobs.append(("massf8", ("out_massf8", c), P))
for c in sorted(os.listdir(f"{W}/out_capf")):
    if os.path.isdir(f"{W}/out_capf/{c}"):
        y = c.split("_")[1]
        assert c[:4] in ("PI07", "PI08"), c
        refs = [PI, P] if y == "y0" else [(C, f"PI_{y}"), (C, f"P_{y}")]
        for r in refs: jobs.append(("capf", ("out_capf", c), r))
out = []
for grp, case, ref in jobs:
    for kind in ("dr", "nom"):
        if not os.path.isdir(f"{W}/{case[0]}/{case[1]}/{kind}"): continue
        out.append(dict(group=grp, case=case[1], ref=ref[1], kind=kind, **stats(paired(case, ref, kind))))
# pooled noise floor (dr): both seed offsets vs s0, plus s1000 vs s2000
for nm, base in (("P_ctrl", P), ("PI_y0", PI)):
    ds = [paired((C, f"{nm}_s1000"), base, "dr"), paired((C, f"{nm}_s2000"), base, "dr"), paired((C, f"{nm}_s2000"), (C, f"{nm}_s1000"), "dr")]
    out.append(dict(group="noise_pooled", case=nm, ref="3 seed pairs", kind="dr", **stats(np.concatenate(ds))))
os.makedirs(f"{W}/rescore", exist_ok=True)
json.dump(out, open(f"{W}/rescore/rescore_absp95.json", "w"), indent=1)
for r in out:
    print(f"{r['group']:12s} {r['case']:14s} vs {r['ref']:12s} {r['kind']:3s} n={r['n']:2d} med {r['d_med']:+.3f} p95s {r['d_p95_signed']:+.3f} p95|d| {r['d_p95_abs']:.3f} max {r['d_max']:+.3f} min {r['d_min']:+.3f} S={'P' if r['pass_signed'] else 'F'} A={'P' if r['pass_abs'] else 'F'}")
