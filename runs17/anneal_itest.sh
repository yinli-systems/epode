#!/bin/bash
# End-to-end check of --flat-lr / --flat-wd / --anneal-to in the real trainer on a tiny MoE (<4 GB): train 20 steps, then resume
# that checkpoint (a) unchanged and (b) with the new options, to step 80, and compare the logged LR and loss.
# usage: anneal_itest.sh [trainer.py]      result: runs17/anneal_itest.txt
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288; . $R/mix7b.env; T=${1:-train_text13.py}
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_CACHE_DIR=$R/.ind_opt17
PY=/opt/omni-tide-20261102/.venv/bin/python; B=runs17/anneal_it
ARGS="--reels /opt/data17/sub65 --cfg runs17/cfg_tiny65.json --steps 80 --micro 4 --accum 2 --lr 2.4e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 10 --decay-steps 16 --save-every 20 --seed 17 --share-gpu"
rm -rf ${B}_*
nice -n 5 $PY $T --out ${B}_base $ARGS --stop-step 20 --mix "$KF_MIX" > ${B}_base.log 2>&1 || { echo ITEST_BASE_FAILED; tail -5 ${B}_base.log; exit 1; }
for v in plain new; do
  mkdir -p ${B}_$v; cp ${B}_base/step_0000020.pt ${B}_base/log.jsonl ${B}_$v/
  case $v in new) X="--flat-lr 3e-4 --flat-wd 0.05 --anneal-start 20 --anneal-to 6e-4" ;; *) X="" ;; esac
  KF_LR_DEBUG=1 nice -n 5 $PY $T --out ${B}_$v $ARGS $X --resume --mix "$KF_MIX" > ${B}_$v.log 2>&1 || { echo "ITEST_FAILED $v"; tail -6 ${B}_$v.log | cut -c1-300; }
  grep -a opt_groups ${B}_$v.log | cut -c1-400; grep -a lr_debug ${B}_$v.log | cut -c1-200
done
$PY - <<'PY' | tee runs17/anneal_itest.txt
import json
def rows(v):
    return {r['step']: r for r in (json.loads(l) for l in open(f'runs17/anneal_it_{v}/log.jsonl')) if 'loss' in r}
R = {v: rows(v) for v in ('plain', 'new')}
print('step  lr_plain   lr_new    expected_new  loss_plain loss_new')
bad = 0
for s in sorted(s for s in R['plain'] if s >= 18):
    a, b = R['plain'][s], R['new'].get(s)
    if b is None: continue
    st = s - 1 if 'lr_step_is_prev' in a else s
    print(f"{s:4d}  {a['lr']:.7f}  {b['lr']:.7f}  {a['lr'] * (1 - 0.75 * min(1, max(0, (s - 20) / 44))):.7f}  {a['loss']:.4f}  {b['loss']:.4f}")
print('ITEST_DONE last step', {v: max(R[v]) for v in R})
PY
