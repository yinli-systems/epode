#!/bin/bash
# Eval pod: is our GSM8K score real reasoning or GSM8K-format familiarity? Every model is scored on GSM8K (5-shot,
# "#### N") and on held-out variants scored the same way: GSM-Symbolic main / P1 / P2 (instances 0-9 of every template)
# and GSM-Plus testmini without "critical thinking". A smaller drop from GSM8K to the variants than the public models
# show = real reasoning. GPU work holds /opt/t18/gpu.lock; our published checkpoints keep priority.
# Results /opt/t18/heldmath/<tag>/, summary /opt/t18/heldmath/summary.jsonl. usage: heldmath.sh <models.txt>
LIST=$1; O=/opt/t18/heldmath; mkdir -p $O; cd /opt/keyframe-v12-20261106 || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EPODE_MOE_GROUPED=1
SPECS="gsm8k:5:64 gsm_symbolic_1k:5:64 gsm_symbolic_p1_1k:5:64 gsm_symbolic_p2_1k:5:64 gsm_plus_nct:5:64"
pending() { for s in $(seq 27000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { ( flock 9; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done; "$@" ) 9> /opt/t18/gpu.lock; }
summ() { python3 - $O/$1 $1 <<'PY' >> $O/summary.jsonl
import json, glob, os, sys
o, tag = sys.argv[1], sys.argv[2]; row = dict(model=tag)
for f in glob.glob(f'{o}/*.json'):
    if f.endswith('summary.json'): continue
    for t, m in json.load(open(f))['results'].items():
        if 'exact_match,strict-match' in m: row[t] = round(100 * m['exact_match,strict-match'], 2); row[t + '_flex'] = round(100 * m.get('exact_match,flexible-extract', 0), 2)
if 'gsm8k' in row:
    for t in ('gsm_symbolic_1k', 'gsm_symbolic_p1_1k', 'gsm_symbolic_p2_1k', 'gsm_plus_nct'):
        if t in row: row['drop_' + t] = round(row['gsm8k'] - row[t], 2)
print(json.dumps(row))
PY
echo "$(date -u +%T) HELDMATH $1 $(tail -1 $O/summary.jsonl | cut -c1-400)"; }
run() { tag=$1; shift; grep -q "\"model\": \"$tag\"" $O/summary.jsonl 2>/dev/null && return; while pending; do sleep 60; done
        gpu "$@" --out $O/$tag --mem-frac 0.9 --specs $SPECS > $O/$tag.log 2>&1; summ $tag; }
run ours_soup6 env EPODE_FAST_GEN=1 $PY runs17/fulleval7b.py --ckpt /opt/t18/xw23/soup6_21500_26000.f16.pt
for m in $(grep -v '^#' $LIST | awk 'NF {print $1}'); do [ -e /opt/t18/base7b/dl_${m//\//__}.ok ] && run ${m//\//__} $PY /opt/t18/fulleval_hf.py --model $m; done
echo "$(date -u +%T) HELDMATH_DONE"
