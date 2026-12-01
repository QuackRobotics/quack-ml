#!/bin/bash
# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
# Chief 2026-11-24 16:41 (3a): mass regression on Woz head_grams_v1 rows @ quack-core PR #8 f8e96d5 (massf8/build.py), 64 DR paired + 16 nominal,
# walk vx 0.15, head yaw 0 (no overlay), P-only (ref out_ctl64/P_ctrl) and PI d9447dd (ref out_ctl64/PI_y0), same seeds. Final-disc rows first (worst case A 418.67 g).
set -uo pipefail
W=$HOME/quack-core/hinton/torque_v2; SG=$HOME/quack-core/hinton/quack-ml-knee/servo_gate
PY=$HOME/quack-core/hinton/.venv-mj32/bin/python; X=$W/pg/playground/open_duck_mini_v2/xmls
ONNX=$W/odm/BEST_WALK_ONNX_2.onnx; SPEC=$W/specs_mj327/ref_playground.json; OUT=$W/out_massf8
. $W/gng/log_guard.sh; refuse_existing "$OUT/*/*/*/stdout.txt" "$OUT/versions.txt"
mkdir -p $OUT; export PY SG OUT X ONNX SPEC W
{ echo "quack-ml $(git -C $SG rev-parse HEAD) $(git -C $SG branch --show-current) dirty=$(git -C $SG status --porcelain | wc -l)"
  sha256sum $ONNX $SPEC $SG/harness.py $SG/head_overlay.py $X/open_duck_mini_v2.xml $X/open_duck_mini_v2_f8*.xml $W/massf8/build.py
  $PY -c "import mujoco,onnxruntime;print('mujoco',mujoco.__version__,'ort',onnxruntime.__version__)"; } > $OUT/versions.txt
echo "start $(date -Is)"
# case row head(deg: r<v>|y<v>|-) ctl(P|PI) seedoff(0|1000|2000) nom(1|0)
CASES="P_f8A_f f8A_f - P 0 1
PI_f8A_f f8A_f - PI 0 1
P_f8_410f f8_410f - P 0 1
PI_f8_410f f8_410f - PI 0 1
P_f8_407f f8_407f - P 0 1
PI_f8_407f f8_407f - PI 0 1
P_f8A_p f8A_p - P 0 1
PI_f8A_p f8A_p - PI 0 1
P_f8_410p f8_410p - P 0 1
PI_f8_410p f8_410p - PI 0 1
P_f8_407p f8_407p - P 0 1
PI_f8_407p f8_407p - PI 0 1"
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
