#!/bin/bash
# own 3-shot DROP (500 validation questions): Saga on GPU0, Qwen on GPU1, in parallel
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets HF_HUB_ENABLE_HF_TRANSFER=0
B=/opt/pretrain_next/evalsci/nlu_bench; M=/opt/pretrain_next/evalsci/models; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$B/drop3_own.log; R=$B/results/drop3own
mkdir -p $R; cd /opt/tmp
lane(){ gpu=$1; shift; for mp in "$@"; do n=${mp%%:*}; p=${mp#*:}
  CUDA_VISIBLE_DEVICES=$gpu $PY $B/drop3_own.py $n $p $R/$n.json --n 500 > $B/logs/drop3own_$n.log 2>&1
  echo "$(date -u +%T) rc=$? $n $(grep DROP3 $B/logs/drop3own_$n.log | cut -c1-120)" >> $L; done; }
lane 0 saga7b_base:$M/saga7b_base saga7b_instruct:/opt/saga_math/init/Saga-7B-Instruct_mix07 &
lane 1 qwen25_1.5B:$M/Qwen2.5-1.5B qwen25_3B:$M/Qwen2.5-3B qwen25_7B:$M/Qwen2.5-7B &
wait; echo DROP3OWN_DONE >> $L
