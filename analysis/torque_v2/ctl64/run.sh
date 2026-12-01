#!/bin/bash
# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
# Chief 2026-11-24 15:45: (A) PI heading hold (Atlas: k 0.5, Ki 0.1/s, integral frozen on the 0.1 rad/s clamp, |I|<=0.05 rad/s, reset on stop/wz change, FF off)
#   walking head yaw 0/+-2/+-3/+-5 at roll 0, plus P-only at the same yaws for the paired delta;
# (B) P-only reruns at 64 paired DR draws: ctrl, roll -5, roll -8 (ADD overlay, obs 9-12 = 0), woz412 (412.7 g, w412/build.py);
# (C) ctrl-vs-ctrl seed spread: ctrl (P and PI) on the same 64 DR models with --seed 1000+k and 2000+k.
# DR k00-31 = head/dr/build_dr.py & w412/build.py, k32-63 = ctl64/build_dr64.py (same rng(20261124+k) method, byte-checked).
# MJCF 968b18de, ONNX 3c606f93, acc-offset 0, vx 0.15, 100 s, onset 5 s, harness quack-ml d9447dd. CPU only.
set -uo pipefail
W=$HOME/quack-core/hinton/torque_v2; SG=$HOME/quack-core/hinton/quack-ml-knee/servo_gate
PY=$HOME/quack-core/hinton/.venv-mj32/bin/python; X=$W/pg/playground/open_duck_mini_v2/xmls
ONNX=$W/odm/BEST_WALK_ONNX_2.onnx; SPEC=$W/specs_mj327/ref_playground.json; OUT=$W/out_ctl64
. $W/gng/log_guard.sh; refuse_existing "$OUT/*/*/*/stdout.txt" "$OUT/versions.txt"
mkdir -p $OUT; export PY SG OUT X ONNX SPEC W
{ echo "quack-ml $(git -C $SG rev-parse HEAD) $(git -C $SG branch --show-current) dirty=$(git -C $SG status --porcelain | wc -l)"
  sha256sum $ONNX $SPEC $SG/harness.py $SG/head_overlay.py $X/open_duck_mini_v2.xml $X/open_duck_mini_v2_woz412.xml $W/ctl64/build_dr64.py
  $PY -c "import mujoco,onnxruntime;print('mujoco',mujoco.__version__,'ort',onnxruntime.__version__)"; } > $OUT/versions.txt
echo "start $(date -Is)"
# case row head(deg: r<v>|y<v>|-) ctl(P|PI) seedoff(0|1000|2000) nom(1|0)
CASES="P_ctrl ctrl - P 0 1
P_r-5 ctrl r-5 P 0 1
P_r-8 ctrl r-8 P 0 1
P_woz412 woz412 - P 0 1
PI_y0 ctrl - PI 0 1
PI_y+2 ctrl y+2 PI 0 1
PI_y-2 ctrl y-2 PI 0 1
PI_y+3 ctrl y+3 PI 0 1
PI_y-3 ctrl y-3 PI 0 1
PI_y+5 ctrl y+5 PI 0 1
PI_y-5 ctrl y-5 PI 0 1
P_y+2 ctrl y+2 P 0 1
P_y-2 ctrl y-2 P 0 1
P_y+3 ctrl y+3 P 0 1
P_y-3 ctrl y-3 P 0 1
P_y+5 ctrl y+5 P 0 1
P_y-5 ctrl y-5 P 0 1
P_ctrl_s1000 ctrl - P 1000 0
P_ctrl_s2000 ctrl - P 2000 0
PI_y0_s1000 ctrl - PI 1000 0
PI_y0_s2000 ctrl - PI 2000 0"
{ echo "$CASES" | while read c row h ctl so nom; do
    for k in $(seq -w 0 63); do echo "$c $row $h $ctl $so dr $k"; done
    [ $nom = 1 ] && for s in none $(seq 0 14); do echo "$c $row $h $ctl $so nom $s"; done
  done; } | xargs -P 7 -L 1 bash -c 'c=$0; row=$1; h=$2; ctl=$3; so=$4; m=$5; s=$6
  HA=""; case $h in r*) HA="--head 0,0,0,$(python3 -c "print(${h:1}/60)") --onset-s 5";; y*) HA="--head 0,0,$(python3 -c "print(${h:1}/320)"),0 --onset-s 5";; esac
  HH="--heading-hold-k 0.5 --heading-hold-clamp 0.1 --wz-max 1.0"; [ $ctl = PI ] && HH="$HH --heading-hold-ki 0.1 --heading-hold-iclamp 0.05"
  if [ $m = dr ]; then M=$X/dr_scene_${row}_k$s.xml; SA="--seed $((10#$s + so))"; R=$OUT/$c/dr/k$s
  else if [ $row = ctrl ]; then M=$X/scene_flat_terrain.xml; else M=$X/scene_flat_terrain_$row.xml; fi; SA=""; [ $s = none ] || SA="--seed $s"; R=$OUT/$c/nom/s$s; fi
  mkdir -p $R; echo "$M $SA $HA $HH" > $R/args.txt
  (ulimit -v 3000000; $PY $SG/harness.py $M $ONNX $R --pg $W/pg --servo $SPEC --acc-offset 0 --vx 0.15 --wz 0 $SA $HH $HA && $PY $SG/analyze.py $R) > $R/stdout.txt 2>&1
  echo "$c $m $s exit $?"'
echo "ALLDONE $(date -Is)"
