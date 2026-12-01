# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
until grep -q ALLDONE ~/quack-core/hinton/torque_v2/massf8/run.log; do sleep 30; done
bash ~/quack-core/hinton/torque_v2/capf/run.sh > ~/quack-core/hinton/torque_v2/capf/run.log 2>&1
