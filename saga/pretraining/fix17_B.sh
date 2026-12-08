#!/bin/bash
# B: wait for A's new index (sha published after the copy), verify it, restart the 65K build
R=/opt/keyframe-v12-20261106; cd $R; PY=/opt/omni-tide-20261102/.venv/bin/python; W=/workspace/keyframe_v12_20261106/data17
OLD=$(sha256sum /opt/data17/reels65/_decon65_index.npy | cut -d' ' -f1)
until [ -s $W/_decon65_index.sha ] && [ "$(cat $W/_decon65_index.sha)" != "$OLD" ]; do sleep 20; done
for i in 1 2 3 4 5 6; do
  cp $W/_decon65_index.npy /opt/data17/reels65/_decon65_index.npy.tmp
  [ "$(sha256sum /opt/data17/reels65/_decon65_index.npy.tmp | cut -d' ' -f1)" = "$(cat $W/_decon65_index.sha)" ] && break; sleep 30
done
[ "$(sha256sum /opt/data17/reels65/_decon65_index.npy.tmp | cut -d' ' -f1)" = "$(cat $W/_decon65_index.sha)" ] || { echo INDEX_COPY_FAILED; exit 1; }
mv /opt/data17/reels65/_decon65_index.npy.tmp /opt/data17/reels65/_decon65_index.npy; echo "INDEX2 $(cat $W/_decon65_index.sha)"
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup nice -n 19 $PY rebuild17.py build --out /opt/data17/reels65 --workers 24 > /opt/data17/rebuild_build.log 2>&1 &
echo FIX17_B_STARTED
