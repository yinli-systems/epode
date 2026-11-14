#!/bin/bash
# Eval pod: memorization probe (probe_mem.py) for our six-step average and the 7B baselines in models7b.txt, each under
# /opt/t18/gpu.lock (shared with evalpod_avg8.sh and base7b.sh); our published checkpoints keep priority.
# Results /opt/t18/probe/<tag>.json. usage: probe_all.sh models7b.txt
LIST=$1; O=/opt/t18/probe; mkdir -p $O; cd /opt/keyframe-v12-20261106 || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1
pending() { for s in $(seq 27000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { ( flock 9; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done; "$@" ) 9> /opt/t18/gpu.lock; }
run() { t=$1; shift; [ -s $O/$t.json ] && return; while pending; do sleep 60; done
        gpu $PY /opt/t18/probe_mem.py "$@" --out $O/$t.json > $O/$t.log 2>&1; echo "$(date -u +%T) PROBE $t $(grep -a PROBE_DONE $O/$t.log | cut -c1-600 || tail -1 $O/$t.log)"; }
run ours_soup6 --ckpt /opt/t18/xw23/soup6_21500_26000.f16.pt --label "Epode Saga 7B soup6"
for m in $(grep -v '^#' $LIST | awk 'NF {print $1}'); do [ -e /opt/t18/base7b/dl_${m//\//__}.ok ] && run ${m//\//__} --model $m; done
echo "$(date -u +%T) PROBE_ALL_DONE"
