#!/bin/bash
# Second copy of pod B's rescued data (single copy on A's /opt/podB) on /workspace, as stage17 packs (tar chunks with
# md5), then every chunk read back and checked. Restore: stage17.py unpack --stage <dir> --dst <dir>.
# Approved this backup on 2026-11-10. Progress: logs/backup_podB.log
R=/opt/keyframe-v12-20261106; cd $R; PY=/opt/omni-tide-20261102/.venv/bin/python; X=/workspace/keyframe_v12_20261106/backup_podB
mkdir -p $X
for d in e06 e06soup data16 data14 data13; do
  echo "$(date -u +%T) PACK $d"
  nice -n 10 $PY stage17.py pack --src /opt/podB/opt/$d --stage $X/$d --chunk-gb 4 --jobs 8 | tail -1
  nice -n 10 $PY runs17/verify_stage17.py $X/$d --jobs 8 | tail -2
done
echo "$(date -u +%T) BACKUP_PODB_DONE $(grep -c VERIFY_OK logs/backup_podB.log)/5 verified"
