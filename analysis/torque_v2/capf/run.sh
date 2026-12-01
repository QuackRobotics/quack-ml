#!/bin/bash
# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
# Chief 2026-11-24 16:41 (3b): PI integral cap sweep |I| <= 0.07 and 0.08 rad/s (k 0.5, Ki 0.1/s, clamp 0.1, FF off, d9447dd) at walking head yaw 0/+-2, roll 0,
# ADD overlay obs 9-12 = 0, 64 DR paired + 16 nominal. Refs: out_ctl64/PI_y* (cap 0.05) and out_ctl64/P_ctrl / P_y+-2 (P-only), same seeds. Starts after massf8 ALLDONE.
set -uo pipefail
W=$HOME/quack-core/hinton/torque_v2; SG=$HOME/quack-core/hinton/quack-ml-knee/servo_gate
PY=$HOME/quack-core/hinton/.venv-mj32/bin/python; X=$W/pg/playground/open_duck_mini_v2/xmls
ONNX=$W/odm/BEST_WALK_ONNX_2.onnx; SPEC=$W/specs_mj327/ref_playground.json; OUT=$W/out_capf
. $W/gng/log_guard.sh; refuse_existing "$OUT/*/*/*/stdout.txt" "$OUT/versions.txt"
mkdir -p $OUT; export PY SG OUT X ONNX SPEC W
{ echo "quack-ml $(git -C $SG rev-parse HEAD) $(git -C $SG branch --show-current) dirty=$(git -C $SG status --porcelain | wc -l)"
  sha256sum $ONNX $SPEC $SG/harness.py $SG/head_overlay.py $X/open_duck_mini_v2.xml
  $PY -c "import mujoco,onnxruntime;print('mujoco',mujoco.__version__,'ort',onnxruntime.__version__)"; } > $OUT/versions.txt
echo "start $(date -Is)"
# case row head(deg: r<v>|y<v>|-) ctl(P|PI) seedoff(0|1000|2000) nom(1|0)
CASES="PI07_y0 ctrl - PI07 0 1
PI07_y+2 ctrl y+2 PI07 0 1
PI07_y-2 ctrl y-2 PI07 0 1
PI08_y0 ctrl - PI08 0 1
PI08_y+2 ctrl y+2 PI08 0 1
PI08_y-2 ctrl y-2 PI08 0 1"
{ echo "$CASES" | while read c row h ctl so nom; do
    for k in $(seq -w 0 63); do echo "$c $row $h $ctl $so dr $k"; done
    [ $nom = 1 ] && for s in none $(seq 0 14); do echo "$c $row $h $ctl $so nom $s"; done
  done; } | xargs -P 7 -L 1 bash -c 'c=$0; row=$1; h=$2; ctl=$3; so=$4; m=$5; s=$6
  HA=""; case $h in r*) HA="--head 0,0,0,$(python3 -c "print(${h:1}/60)") --onset-s 5";; y*) HA="--head 0,0,$(python3 -c "print(${h:1}/320)"),0 --onset-s 5";; esac
  HH="--heading-hold-k 0.5 --heading-hold-clamp 0.1 --wz-max 1.0"; case $ctl in PI07) HH="$HH --heading-hold-ki 0.1 --heading-hold-iclamp 0.07";; PI08) HH="$HH --heading-hold-ki 0.1 --heading-hold-iclamp 0.08";; esac
  if [ $m = dr ]; then M=$X/dr_scene_${row}_k$s.xml; SA="--seed $((10#$s + so))"; R=$OUT/$c/dr/k$s
  else if [ $row = ctrl ]; then M=$X/scene_flat_terrain.xml; else M=$X/scene_flat_terrain_$row.xml; fi; SA=""; [ $s = none ] || SA="--seed $s"; R=$OUT/$c/nom/s$s; fi
  mkdir -p $R; echo "$M $SA $HA $HH" > $R/args.txt
  (ulimit -v 3000000; $PY $SG/harness.py $M $ONNX $R --pg $W/pg --servo $SPEC --acc-offset 0 --vx 0.15 --wz 0 $SA $HH $HA && $PY $SG/analyze.py $R) > $R/stdout.txt 2>&1
  echo "$c $m $s exit $?"'
echo "ALLDONE $(date -Is)"
