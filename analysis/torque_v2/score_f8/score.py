# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
"""Score out_massf8 + out_capf (Chief 16:41 11-24) vs out_ctl64 refs, same metrics/gate as ctl64/score.py."""
import json, os, numpy as np
W=os.path.expanduser("~/quack-core/hinton/torque_v2"); C=f"{W}/out_ctl64"; STEADY=slice(1000,None); DT=0.02
def row(run, cap):
    g=json.load(open(f"{run}/gates.json")); hh=np.load(f"{run}/heading_hold.npy")[STEADY]
    err=np.degrees(np.abs(hh[:,1])); psi=np.degrees(np.unwrap(hh[:,0])); t=np.arange(len(psi))*DT
    r=dict(fell=bool(g["fell"]),body_vx=g["body_vx_steady"],errmed=float(np.median(err)),errmax=float(err.max()),
           serr=float(np.degrees(np.median(hh[:,1]))),sat=float(hh[:,3].mean()),yaw_rate=float(np.polyfit(t,psi,1)[0]))
    if hh.shape[1]>4 and cap: r["I_atcap"]=float((np.abs(hh[:,4])>=cap-1e-9).mean()); r["I_mean"]=float(hh[:,4].mean())
    return r
def load(base,c,cap):
    o={}
    for k in ("dr","nom"):
        d=f"{base}/{c}/{k}"
        if os.path.isdir(d):
            for s in sorted(os.listdir(d)): o[f"{k}/{s}"]=row(f"{d}/{s}",cap)
    return o
q=lambda x,p: round(float(np.percentile(x,p)),3)
refs={c:load(C,c,0.05 if c.startswith("PI") else None) for c in ("P_ctrl","PI_y0","PI_y+2","PI_y-2","P_y+2","P_y-2")}
jobs=[]
for c in sorted(os.listdir(f"{W}/out_massf8")):
    if os.path.isdir(f"{W}/out_massf8/{c}"): jobs.append((f"{W}/out_massf8",c,0.05 if c.startswith("PI") else None,["P_ctrl"] if c.startswith("P_") else ["PI_y0","P_ctrl"]))
for c in sorted(os.listdir(f"{W}/out_capf")):
    if os.path.isdir(f"{W}/out_capf/{c}"):
        cap=0.07 if c.startswith("PI07") else 0.08; y=c.split("_")[1]
        jobs.append((f"{W}/out_capf",c,cap,["PI_y0","P_ctrl"] if y=="y0" else [f"PI_{y}",f"P_{y}"]))
out={}
for base,c,cap,rl in jobs:
    res=load(base,c,cap)
    for kind in ("dr","nom"):
        r={k:v for k,v in res.items() if k.startswith(kind)}
        f=lambda key: np.array([r[k][key] for k in r])
        fails=(f("errmed")>3)|(f("errmax")>6)|(f("sat")>=0.05)
        s=dict(n=len(r),falls=int(f("fell").sum()),med=q(f("errmed"),50),p95=q(f("errmed"),95),worst=round(float(f("errmed").max()),3),
               errmax_p95=q(f("errmax"),95),sat=round(float(f("sat").mean()),3),fails=int(fails.sum()),fail_keys=[k.split("/")[1] for k,x in zip(r,fails) if x],
               serr_med=q(f("serr"),50))
        if cap: s.update(I_atcap=round(float(f("I_atcap").mean()),3),I_mean_med=q(f("I_mean"),50))
        for ref in rl:
            R=refs[ref]; keys=[k for k in r if k in R]
            d=np.array([r[k]["errmed"]-R[k]["errmed"] for k in keys]); dv=np.array([r[k]["body_vx"]/R[k]["body_vx"] for k in keys])
            s[f"vs_{ref}"]=dict(n=len(keys),d_med=q(d,50),d_p95=q(d,95),d_max=round(float(d.max()),3),vx_ratio=round(float(dv.mean()),3),vx_min=round(float(dv.min()),3))
        out[f"{c}/{kind}"]=s
json.dump(out,open(f"{W}/score_f8/score_f8.json","w"),indent=1)
for k,s in out.items(): print(k,json.dumps(s))
