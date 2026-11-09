#!/bin/bash
# E06 3.3B mid-training v16 on BOTH pods (DiLoCo, 2 workers): pod B = worker 0, pod A = worker 1. Pika is stopped on both.
# Each worker: 2000 steps x micro 8 x accum 32 x 4096 = 2.1B tokens (4.2B in all, the size of the 1B's mid15), its own
# half of the data (/opt/data16/reels_cl16 was re-tokenized per pod from that pod's shards), outer sync every 250 steps
# through /workspace. LR 3e-4 peak, warmup 100, linear to 0 (train_e06_mid defaults).
# Pod B also runs the eval watcher: every saved step (500/1000/1500/2000) is evaluated with eval_e06.py (same protocol as
# runs14/e06_eval/baseline.json) while training continues (Pika is gone, so both fit on the GPU).
# Guards after each eval: max(HumanEval raw, rstrip) < 18 or avg8 < 63.5 (baseline 65.29) -> STOP file on /workspace,
# which the stop watcher on each pod turns into a SIGTERM to its trainer.
# usage: run_e06mid16x2.sh A|B
set -u
POD=$1; W=$([ "$POD" = B ] && echo 0 || echo 1)
ulimit -n 524288            # the reel loader keeps one mmap per file it has touched (thousands); the default 1024 crashed run 1
R=/opt/keyframe-v12-20261106; cd $R; source e06_mid16.env; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/e06/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1
OUT=runs14/e06mid16x2; EV=runs14/e06mid16x2_eval; OD=/workspace/keyframe_v12_20261106/outer/e06mid16x2
STOP=$OD/STOP; STEPS=2000; mkdir -p $OUT $EV $OD

# stop watcher: guard failure on pod B -> stop this pod's trainer too
( while sleep 30; do [ -e $STOP ] && { pkill -TERM -f "train_e06_mid.py.*$OUT" ; echo "STOPPED_BY_GUARD $(cat $STOP)" >> $OUT/train.out; break; }; done ) &
SW=$!

# eval watcher (pod B only)
if [ "$POD" = B ]; then (
  for s in 500 1000 1500 2000; do P=$(printf '%07d' $s)
    until [ -s $OUT/step_$P.pt ] || [ -e $STOP ]; do sleep 60; done; [ -e $STOP ] && exit 0; sleep 60
    [ -s $OUT/model_$P.pt ] || { $PY -c "import torch,sys; d=torch.load(sys.argv[1],map_location='cpu',weights_only=False,mmap=True); torch.save({k:d[k] for k in ('model','cfg','rope','step','mode')}, sys.argv[2]+'.tmp')" $OUT/step_$P.pt $OUT/model_$P.pt && mv $OUT/model_$P.pt.tmp $OUT/model_$P.pt; }
    [ -s $EV/step_$s.json ] || timeout 3600 $PY eval_e06.py --ckpt $OUT/model_$P.pt --out $EV/step_$s.json --tasks mc,bpb,gsm8k,mbpp,humaneval_raw,humaneval_rstrip \
        --mc 100000 --docs 300 --gsm 400 --mbpp 200 > $EV/step_$s.log 2>&1
    $PY - $EV/step_$s.json $s $STOP <<'PYX'
import json, sys
r, b = json.load(open(sys.argv[1])), json.load(open('runs14/e06_eval/baseline.json'))
m, bm = r['mc'], b['mc']
keys = ['avg8', 'hellaswag', 'winogrande', 'piqa', 'mmlu', 'arc_challenge', 'boolq', 'openbookqa']
line = 'EVAL %s ' % sys.argv[2] + ' '.join(f"{k}={m[k]}({m[k]-bm[k]:+.2f})" for k in keys) + \
       f" gsm8k={r['gsm8k']}({r['gsm8k']-b['gsm8k']:+.1f}) mbpp={r['mbpp']}({r['mbpp']-b['mbpp']:+.1f}) he={r['humaneval_raw']}({r['humaneval_raw']-b['humaneval_raw']:+.1f})"
print(line, flush=True); open('runs14/e06mid16x2_eval/summary.txt', 'a').write(line + '\n')
# E06 (an SFT checkpoint) is very sensitive to the prompt's trailing whitespace (baseline raw 34.15 vs rstrip 7.32), and
# mid-training shifts that sensitivity (step 500: raw 22.56, rstrip 15.85, mean nearly unchanged). A real format collapse
# (the 1B fell to ~2 on both) shows on BOTH variants, so the guard uses the better of the two.
he = max(r['humaneval_raw'], r['humaneval_rstrip'])
why = 'humaneval_collapse' if he < 18 else 'avg8_regression' if m['avg8'] < 63.5 else ''
if why:
    open(sys.argv[3], 'w').write(f'{why} at step {sys.argv[2]}\n'); print('GUARD', why)
PYX
  done
  # final model: back up to /workspace with a SHA-256 read-back
  F=$OUT/model_0002000.pt; BK=/workspace/keyframe_v12_20261106/e06mid16x2; mkdir -p $BK
  if [ -s $F ] && [ ! -e $STOP ]; then a=$(sha256sum $F | cut -d' ' -f1); cp $F $BK/model_0002000.pt.part && mv $BK/model_0002000.pt.part $BK/model_0002000.pt
    b=$(sha256sum $BK/model_0002000.pt | cut -d' ' -f1); [ "$a" = "$b" ] && echo $a > $BK/model_0002000.pt.verified && echo "BACKUP_VERIFIED $a" >> $EV/summary.txt; fi
) > $EV/watcher.out 2>&1 & fi

# trainer (resumes from its own newest checkpoint if restarted)
RES=; ls $OUT/step_*.pt >/dev/null 2>&1 && RES=--resume
$PY train_e06_mid.py --init /opt/e06/final.pt --out $OUT --reels /opt/data16/reels_cl16 --mix "$MIX" --steps $STEPS \
    --micro 8 --accum 32 --save-every 500 --outer-every 250 --outer-dir $OD --worker-id $W --num-workers 2 --share-gpu $RES >> $OUT/train.out 2>&1
echo "TRAIN_EXIT $? $(date -u +%H:%M)" >> $OUT/train.out
kill $SW 2>/dev/null
# keep the newest two full checkpoints (optimizer state, ~50 GB each); model-only copies stay on pod B
ls -1 $OUT/step_*.pt 2>/dev/null | head -n -2 | xargs -r rm -f
wait
