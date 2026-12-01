#!/bin/bash
# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
# Backup to the handoff bucket. Fixed 2026-12-01 (code review Major 3):
#  - set -e: a failed tar/cp stops the script before anything is uploaded or reported
#  - a partial tarball is renamed *.PARTIAL and never uploaded
#  - tar tzf integrity pass before upload; empty local crc32c counts as MISMATCH; exit 1 on any MISMATCH
set -euo pipefail
cd ~/quack-core/hinton/torque_v2; X=pg/playground/open_duck_mini_v2/xmls
T=bk/f8cap_1730.tgz; G=gs://lj495412-bot-handoff-20261108/quack/hinton/heading_pi_20261124
test ! -e $T || { echo REFUSE; exit 1; }
if ! tar czf $T out_massf8 out_capf massf8 capf score_f8/score.py score_f8/score_f8.json $(ls $X/*f8*.xml); then mv -f $T $T.PARTIAL 2>/dev/null || true; echo TARFAIL; exit 1; fi
echo TARDONE $(date -Is)
if ! tar tzf $T >/dev/null; then mv -f $T $T.PARTIAL; echo TARCHECK_FAIL; exit 1; fi
echo TARCHECK_OK $(date -Is)
gcloud storage cp $T score_f8/score_f8.json $G/
echo CPDONE $(date -Is)
rc=0
for f in $T score_f8/score_f8.json; do b=$(basename $f); s=$(stat -c %s $f); l=$(gcloud storage hash --skip-md5 $f | awk '/crc32c/{print $2}')
  bk=$(gcloud storage objects describe $G/$b --format='value(size,crc32c_hash)'); echo "$b local $s $l bucket $bk"
  if [ -n "$l" ] && [ "$(awk '{print $2}' <<<"$bk")" = "$l" ] && [ "$(awk '{print $1}' <<<"$bk")" = "$s" ]; then echo "MATCH $b"; else echo "MISMATCH $b"; rc=1; fi
done
echo BKDONE $(date -Is)
exit $rc
