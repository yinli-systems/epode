#!/bin/bash
# usage: life29_run.sh <tag> <first> <last_excl> <procs>   -> /opt/t18/weak/life29/<tag>/r<k>/out/w{0,1}/life29/part_*.u16
TAG=$1; A=$2; B=$3; P=$4; PY=/opt/omni-tide-20261102/.venv/bin/python; O=/opt/t18/weak/life29/$TAG
export KF19_TOK=/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p $O
for k in $(seq 0 $((P-1))); do
  mkdir -p $O/r$k/hfhome; ln -sfn /opt/kfdecon $O/r$k/decon
  # HF_HOME of this pod is /workspace/.cache/huggingface (shared geesefs volume): 64 processes on its xet cache sat in
  # d_alloc_parallel at ~20 MB/s; each process gets a local cache instead
  HF_HOME=$O/r$k/hfhome HF_HUB_DISABLE_XET=1 LIFE29_SAMPLE=${LIFE29_SAMPLE:-0.0005} KF19_ROOT=$O/r$k nice -n 10 $PY /opt/t18/weak/life29.py $A $B $P $k > $O/r$k.log 2>&1 &
done
wait
n=0; for k in $(seq 0 $((P-1))); do grep -q BUILD29_DONE $O/r$k.log || { echo "FAILED r$k: $(tail -2 $O/r$k.log)"; n=1; }; done
echo LIFE29_RUN_DONE fail=$n $(date -u)
