#!/bin/bash
# R16 restart after audit: drop r16_amb_chat (third-person contexts answered as if the user were the character + flowery style), repack, train from L2, eval
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
python3 - <<'PY'
import json
src = '/opt/saga_loop/data/big/r16_sem.jsonl'; n = k = 0
with open('/opt/saga_loop/data/big/r16_sem_v2.jsonl', 'w') as g:
    for l in open(src):
        n += 1
        if json.loads(l)['src'] == 'r16_amb_chat': continue
        g.write(l); k += 1
s = json.load(open('/opt/saga_loop/code/src_r16.json'))
s = [[a, ('/opt/saga_loop/data/big/r16_sem_v2.jsonl' if a == 'r16_sem' else p), kd, c, w, x] for a, p, kd, c, w, x in s]
json.dump(s, open('/opt/saga_loop/code/src_r16.json', 'w'), indent=0); print('R16_V2', n, '->', k)
PY
rm -rf $L/data/pack_r16_16k $L/data/pack_r16_16k_val $L/runs/r16_sem
$PY_TRAIN $L/code/lpack3.py $L/code/src_r16.json $L/data/pack_r16_16k --seq 16384 --workers 32 > $L/logs/pack_r16.log 2>&1
logmd "R16_PACKED_V2 $(grep PACKED $L/logs/pack_r16.log | head -1 | cut -c1-200)"
INIT=$(ls -t $L/runs/l2_64k/step_*.pt | head -1); N=r16_sem; logmd "TRAIN_START $N init=$INIT steps=180 lr=1e-5 (v2 data)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=8 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $INIT --data $L/data/pack_r16_16k --out $L/runs/$N --steps 180 \
  --micro 1 --accum 16 --lr 1e-5 --emb-lr 5e-6 --warmup 20 --no-reinit-special --val-every 100 --save-every 100000 > $L/logs/train_$N.log 2>&1
CK=$(ls -t $L/runs/$N/step_*.pt 2>/dev/null | head -1)
[ -z "$CK" ] && { logmd "TRAIN_FAIL $N $(grep -m1 -A3 Traceback $L/logs/train_$N.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
logmd "TRAIN_DONE $N $CK"
EV_THETA_G=4000000 EV_MAXSEQ=131072 bash $L/code/ev4.sh $N $CK > $L/logs/ev_$N.log 2>&1
logmd "R16_DONE"
