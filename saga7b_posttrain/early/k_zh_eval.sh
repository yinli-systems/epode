#!/bin/bash
# Pod K (2026-11-26: measure C-Eval / CMMLU of KFAST2 step 4000 vs x24q now, low GPU memory):
# the same harness and spec as ev_base.sh (fulleval7b, cmmlu,ceval-valid 5-shot) with the memory capped at 10% of the GPU
# (--mem-frac 0.10, ~27 GB) and batch 16. Runs x24q then step 4000, one at a time; waits until 35 GB are free so it never pushes
# the erag jobs. Appends one 'KZH' line per model to kfast2_gate.log.
D=/opt/k1eval; LG=$D/kfast2_gate.log
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/keyframe-v12-20261106
export PYTHONPATH=/opt/t18/mathlibs:$R:$R/runs17/chat:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace \
       HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_DATASETS_TRUST_REMOTE_CODE=1   # cmmlu is a script dataset
room() { until [ $(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )) -ge $1 ]; do sleep 30; done; }
cd $R
for P in "x24q /opt/t18ev/final27/ckpt/x24q.f16.pt" "kfast2_4000 $D/kfast2_4000.pt"; do
  set -- $P; N=$1; CK=$2; O=$D/zh_$N; mkdir -p $O
  room 35
  [ -f $O/gen/summary.json ] || EPODE_FAST_GEN=1 HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY $R/runs17/fulleval7b.py --ckpt $CK --out $O/gen --mem-frac 0.10 \
      --specs cmmlu,ceval-valid:5:16 > $O/gen.log 2>&1 < /dev/null
  $PY - "$O" "$N" <<'PY' | tee -a $LG
import json, sys, time
O, N = sys.argv[1:]; r = {}
try:
    g = json.load(open(f'{O}/gen/summary.json'))
    for _, sub in g.items():
        for t in ('cmmlu', 'ceval-valid'):
            if isinstance(sub, dict) and t in sub and isinstance(sub[t], dict):
                for k, v in sub[t].items():
                    if k.startswith('acc,') and isinstance(v, (int, float)): r[t] = round(100 * v, 2)
except Exception as e: r['err'] = str(e)[:80]
print(time.strftime('%H:%M:%S', time.gmtime()), 'KZH', N, json.dumps(r))
PY
done
