#!/bin/bash
# In-run held-out check (KF_VAL_EVERY) in the real trainer on a tiny MoE beside the 7B: the same 40 steps twice from
# one seed, without and with the check. The check must not change training (same losses) and must log finite,
# falling BPB per domain. Result: runs17/val17_itest.txt
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288; . $R/mix7b.env
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_CACHE_DIR=$R/.ind_opt17
PY=/opt/omni-tide-20261102/.venv/bin/python; B=runs17/val17_it
ARGS="--reels /opt/data17/sub65 --cfg runs17/cfg_tiny65.json --steps 40 --micro 4 --accum 2 --lr 3e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 10 --decay-steps 8 --save-every 40 --seed 17 --share-gpu"
rm -rf ${B}_*
nice -n 5 $PY train_text13.py --out ${B}_plain $ARGS --mix "$KF_MIX" > ${B}_plain.log 2>&1 || { echo VAL_ITEST_PLAIN_FAILED; tail -5 ${B}_plain.log | cut -c1-300; }
KF_VAL_EVERY=10 KF_VAL_DOCS=20 nice -n 5 $PY train_text13.py --out ${B}_val $ARGS --mix "$KF_MIX" > ${B}_val.log 2>&1 || { echo VAL_ITEST_VAL_FAILED; tail -8 ${B}_val.log | cut -c1-300; }
$PY - <<'PY' | tee runs17/val17_itest.txt
import json
L = {v: [json.loads(l) for l in open(f'runs17/val17_it_{v}/log.jsonl')] for v in ('plain', 'val')}
loss = {v: {r['step']: r['loss'] for r in L[v] if 'loss' in r and 'event' not in r} for v in L}
print('step  loss_plain  loss_with_val')
for s in sorted(loss['plain']):
    print(f'{s:4d}  {loss["plain"][s]:.4f}  {loss["val"].get(s, float("nan")):.4f}')
print('max |loss diff| %.4f' % max(abs(loss['plain'][s] - loss['val'][s]) for s in loss['plain'] if s in loss['val']))
for e in L['val']:
    if e.get('event', '').startswith('val'):
        print(e['event'], e.get('step'), e.get('mean'), e.get('seconds'), json.dumps(e.get('bpb', e.get('error', e.get('reason')))))
print('VAL_ITEST_DONE', 'val events', sum(1 for e in L['val'] if e.get('event') == 'val'))
PY
