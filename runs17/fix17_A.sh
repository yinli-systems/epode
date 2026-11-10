#!/bin/bash
# A: missing decon sets (fresh local HF cache) -> new 13-token index -> publish it for B -> restart the 65K build;
#    then rebuild the benchmark-format data with the robust loader.
R=/opt/keyframe-v12-20261106; cd $R; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=$R HF_HOME=/opt/hf17 HF_HUB_ENABLE_HF_TRANSFER=1; mkdir -p /opt/hf17
$PY fetch_decon17c.py > /opt/evals17/decon/fetch3.log 2>&1
RAYON_NUM_THREADS=8 OMP_NUM_THREADS=4 nice -n 10 $PY rebuild17.py index --out /opt/data17/reels65 > /opt/data17/rebuild_index2.log 2>&1 || exit 1
W=/workspace/keyframe_v12_20261106/data17; S=$(sha256sum /opt/data17/reels65/_decon65_index.npy | cut -d' ' -f1)
cp /opt/data17/reels65/_decon65_index.npy $W/_decon65_index.npy.tmp && mv $W/_decon65_index.npy.tmp $W/_decon65_index.npy && echo $S > $W/_decon65_index.sha
echo "INDEX2 $S"
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup nice -n 19 $PY rebuild17.py build --out /opt/data17/reels65 --workers 24 > /opt/data17/rebuild_build.log 2>&1 &
RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 15 $PY build_bench17.py --out /opt/data17/bench17 --cap 40000 > /opt/data17/bench17.log 2>&1
echo FIX17_A_DONE
