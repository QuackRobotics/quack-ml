<!--
SPDX-FileCopyrightText: 2026 QuackRobotics
SPDX-License-Identifier: MIT
-->

# torque_v2 analysis scripts (Hinton)

Scripts that produced the 2026-11-24 head-mass / heading-hold results, copied from razer
`~/quack-core/hinton/torque_v2/` so they are under version control. Paths inside the scripts
still point at that razer tree; the sim harness is `servo_gate/harness.py` on branch
`hinton/head-overlay-walk` (PI heading hold, d9447dd).

| Dir | What |
|---|---|
| `ctl64/` | 64-draw DR control set: `build_dr64.py` (draws `rng(20261124+k)`), `run.sh`, `score.py`, `bk.sh` |
| `massf8/` | head-mass rows from quack-core PR #8 f8e96d5 (`build.py`), `run.sh` |
| `capf/` | PI integral-cap sweep 0.07 / 0.08 rad/s (`run.sh`, `chain.sh`) |
| `score_f8/` | scoring of massf8 + capf (`score.py`), `bk.sh` |
| `rescore/` | `rescore_absp95.py` + output: paired delta as signed p95 AND p95 abs(delta), plus ctrl-vs-ctrl noise floor on both metrics (no reruns) |
| `gng/log_guard.sh` | overwrite guard sourced by the launchers |

Changes against the copies that ran: only the two `bk.sh` files (2026-12-01 review Major 3:
`set -e`, partial tarball renamed `*.PARTIAL`, `tar tzf` check before upload, exit 1 on MISMATCH).
Everything else is byte-identical to what produced the reported numbers.

Sim-only, pinned MJCF 968b18de, ONNX 3c606f93, mujoco 3.2.7. No policy ships without physical sim2real sign-off.
