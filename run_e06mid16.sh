#!/bin/bash
# E06 3.3B mid-training v16 on pod B (single worker; pod A's GPU is used by Pika). Training (~74 GiB) and evaluation
# (~86 GiB) cannot share the GPU with Pika's ~182 GB, so they alternate: train to the next 500-step mark, stop,
# evaluate that checkpoint with eval_e06.py (same protocol as the baseline), resume.
# Guards, checked after every eval against runs14/e06_eval/baseline.json:
#   HumanEval raw < 25 (baseline 34.15) -> stop: the format trap that hit the 1B at its step 500
#   avg8 < 63.5 (baseline 65.29)       -> stop: broad regression
# Also stops before starting a segment if the GPU lacks 80 GiB free (Pika grew).
# 3000 steps x micro 4 x accum 64 x 4096 = 3.1B tokens; LR 3e-4 peak, warmup 100, linear to 0 (train_e06_mid defaults).
set -u
R=/opt/keyframe-v12-20261106; cd $R; source e06_mid16.env; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/e06/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1
OUT=runs14/e06mid16; EV=runs14/e06mid16_eval; mkdir -p $OUT $EV
free_gib() { nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' '{print int(($1-$2)/1024)}'; }
for s in 500 1000 1500 2000 2500 3000; do
  P=$(printf '%07d' $s)
  if [ ! -s $OUT/step_$P.pt ] && [ ! -s $OUT/model_$P.pt ]; then
    f=$(free_gib); [ "$f" -lt 80 ] && { echo "STOP gpu_free_${f}GiB before step $s"; exit 3; }
    RES=; ls $OUT/step_*.pt >/dev/null 2>&1 && RES=--resume
    $PY train_e06_mid.py --init /opt/e06/final.pt --out $OUT --reels /opt/data16/reels_cl16 --mix "$MIX" --steps 3000 --stop-step $s \
        --micro 4 --accum 64 --save-every 500 --share-gpu $RES >> $OUT/train.out 2>&1
    [ -s $OUT/step_$P.pt ] || { echo "STOP train_failed_at_$s"; tail -5 $OUT/train.out; exit 4; }
  fi
  if [ ! -s $EV/step_$s.json ]; then
    timeout 3600 $PY eval_e06.py --ckpt $OUT/step_$P.pt --out $EV/step_$s.json --tasks mc,bpb,gsm8k,mbpp,humaneval_raw,humaneval_rstrip \
        --mc 100000 --docs 300 --gsm 400 --mbpp 200 > $EV/step_$s.log 2>&1
  fi
  $PY - $EV/step_$s.json $s <<'PYX' || exit 5
import json, sys
r, b = json.load(open(sys.argv[1])), json.load(open('runs14/e06_eval/baseline.json'))
m, bm = r['mc'], b['mc']
keys = ['avg8', 'hellaswag', 'winogrande', 'piqa', 'mmlu', 'arc_challenge', 'boolq', 'openbookqa']
print('EVAL', sys.argv[2], ' '.join(f"{k}={m[k]}({m[k]-bm[k]:+.2f})" for k in keys),
      f"gsm8k={r['gsm8k']}({r['gsm8k']-b['gsm8k']:+.1f}) mbpp={r['mbpp']}({r['mbpp']-b['mbpp']:+.1f}) he={r['humaneval_raw']}({r['humaneval_raw']-b['humaneval_raw']:+.1f})", flush=True)
if r['humaneval_raw'] < 25:
    print('STOP humaneval_collapse'); sys.exit(1)
if m['avg8'] < 63.5:
    print('STOP avg8_regression'); sys.exit(1)
PYX
  # model-only copy of every evaluated step (~13 GB, same keys as E06 final.pt); full checkpoints with optimizer state
  # (~50 GB) are kept only for the newest two steps
  [ -s $OUT/model_$P.pt ] || $PY -c "import torch,sys; d=torch.load(sys.argv[1],map_location='cpu',weights_only=False,mmap=True); torch.save({k:d[k] for k in ('model','cfg','rope','step','mode')}, sys.argv[2]+'.tmp')" $OUT/step_$P.pt $OUT/model_$P.pt && mv $OUT/model_$P.pt.tmp $OUT/model_$P.pt
  ls -1 $OUT/step_*.pt | head -n -2 | xargs -r rm -f
done
echo E06MID16_DONE $(date -u +%H:%M)
