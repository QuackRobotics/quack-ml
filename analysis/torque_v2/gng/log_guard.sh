# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
# Overwrite guard for launcher logs (Chief 12:1x, after the 12:07 incident).
# refuse_existing GLOB...: exit 3 before any work if a file matching a glob already exists.
refuse_existing() {
  local p f
  for p in "$@"; do
    for f in $p; do
      if [ -e "$f" ]; then echo "REFUSE: $f exists; move it or use a new OUT folder" >&2; exit 3; fi
    done
  done
}
