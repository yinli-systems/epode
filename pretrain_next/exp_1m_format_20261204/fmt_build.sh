#!/bin/bash
# fmt_build.sh (experiment pod, CPU; 2026-12-04): copies the eval sets used for decontamination from the 12-01 evalsuite backup
# (read only, probe first) and runs build_format_data.py -> /opt/exp/fmt/v2 (rows.u16, DATA_CARD.json, SAMPLES.md). Log /opt/exp/fmt/build.log.
set -u; F=/opt/exp/fmt; L=$F/build.log; mkdir -p $F/decon_raw
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { echo "probe slow $ms ms, abort" >> $L; exit 1; }
E=/workspace/saga_backup_20261201/opt/evalsuite/raw
for n in mmlu mmlu_pro mmlu_redux arc_challenge arc_easy openbookqa sciq hellaswag commonsense_qa race boolq piqa winogrande agieval agieval_en bbh logiqa truthfulqa_mc social_iqa gpqa_diamond; do
  [ -d $E/$n ] && (cd $E && find $n -name "*.parquet" -not -path "*/.cache/*" | while read p; do mkdir -p $F/decon_raw/$(dirname $p); cp $p $F/decon_raw/$p; done)
done
echo "$(date -u +%T) decon sets copied: $(find $F/decon_raw -name '*.parquet' | wc -l) files (probe $ms ms)" >> $L
nice -n 10 /opt/omni-tide-20261102/.venv/bin/python $F/build_format_data.py $F/v1 >> $L 2>&1
echo "$(date -u +%T) rc=$? FMT_BUILD_DONE" >> $L
