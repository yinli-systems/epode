#!/bin/bash
# Evaluate a list of public models with eval_hf14.py, several at once on one GPU.
# usage: run_baselines14.sh <models.txt> <parallel> [part] [parts]
#   models.txt has one Hugging Face id per line; this pod takes lines where (line_no % parts) == part.
# Each model claims a directory with mkdir, so workers never run the same model; a finished JSON is never redone.
R=/opt/keyframe-v12-20261106; cd "$R"
LIST=$1; PAR=${2:-4}; PART=${3:-0}; PARTS=${4:-1}
OUT=$R/runs14/baselines; mkdir -p $OUT/claims $OUT/logs
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1
export KF_MEM_FRAC=${KF_MEM_FRAC:-$(python3 -c "print(round(0.92/$PAR,3))")} HF_HOME=/opt/hfcache14 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
PY=/opt/omni-tide-20261102/.venv/bin/python
mine=$(awk -v p=$PART -v n=$PARTS 'NF && $1 !~ /^#/ && (NR - 1) % n == p {print $1}' "$LIST")
worker() {
  for m in $mine; do
    tag=${m//\//__}
    [ -s $OUT/$tag.json ] && continue
    mkdir $OUT/claims/$tag 2>/dev/null || continue
    extra=""; [ -f $R/hf5/.ok ] && grep -qx "$m" $R/hf5/models.txt 2>/dev/null && extra=$R/hf5   # newer transformers for new architectures
    s=$(date +%s)
    PYTHONPATH=${extra:+$extra:}$PYTHONPATH timeout 5400 $PY eval_hf14.py "$m" $OUT/$tag.json > $OUT/logs/$tag.log 2>&1
    rc=$?
    if [ -s $OUT/$tag.json ]; then echo "DONE $m $(( $(date +%s) - s ))s"; else echo "FAILED $m rc=$rc $(grep -E 'Error|error' $OUT/logs/$tag.log | tail -1 | cut -c1-160)"; fi
  done
}
for i in $(seq 1 $PAR); do worker & sleep 20; done
wait
echo ALL_DONE $(date -u +%H:%M:%S)
