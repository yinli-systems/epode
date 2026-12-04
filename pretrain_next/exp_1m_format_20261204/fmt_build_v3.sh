#!/bin/bash
# fmt_build_v3.sh (experiment pod, CPU; 2026-12-04 22:10 Dubai): MATH train per subject (the files share one name), the math eval sets
# added to the decontamination pool (read only from the evalsuite backup, probe first), then build_format_data_v3.py -> /opt/exp/fmt/v3.
set -u; F=/opt/exp/fmt; L=$F/build_v3.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { echo "probe slow $ms ms, abort" >> $L; exit 1; }
R=/workspace/flagship_data_1t_20261130/raw/extra/EleutherAI__hendrycks_math; rm -f $F/raw/math/train-00000-of-00001.parquet
for d in $R/*/; do s=$(basename $d); [ -f $d/train-00000-of-00001.parquet ] && cp $d/train-00000-of-00001.parquet $F/raw/math/$s.parquet; done
E=/workspace/saga_backup_20261201/opt/evalsuite/raw
for n in gsm8k math math500 gsm1k gsm_symbolic mgsm mathqa; do
  [ -d $E/$n ] && (cd $E && find $n -name "*.parquet" -not -path "*/.cache/*" | while read p; do mkdir -p $F/decon_raw/$(dirname $p); cp $p $F/decon_raw/$p; done)
done
echo "$(date -u +%T) math files: $(ls $F/raw/math | tr '\n' ' ') decon files: $(find $F/decon_raw -name '*.parquet' | wc -l) (probe $ms ms)" >> $L
nice -n 10 /opt/omni-tide-20261102/.venv/bin/python $F/build_format_data_v3.py $F/v3 >> $L 2>&1
echo "$(date -u +%T) rc=$? FMT_V3_DONE" >> $L
