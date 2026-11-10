#!/bin/bash
# End-to-end check of KF_OPT17 in the real trainer, small enough to run beside the 7B (tiny MoE, <4 GB): train 20 steps
# with the current optimizer, then resume that checkpoint four ways to step 80 and compare the logged losses:
#   old_a, old_b  current optimizer twice (run-to-run noise floor)     opt1  fused update     opt2  fused update + NS17
# It also proves an existing NorMuon state loads into NorMuon17. Result: runs17/opt17_itest.txt
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288; . $R/mix7b.env
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_CACHE_DIR=$R/.ind_opt17
PY=/opt/omni-tide-20261102/.venv/bin/python; B=runs17/opt17_it
ARGS="--reels /opt/data17/sub65 --cfg runs17/cfg_tiny65.json --steps 80 --micro 4 --accum 2 --lr 3e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 10 --decay-steps 16 --save-every 20 --seed 17 --share-gpu"
rm -rf ${B}_*; 
nice -n 5 $PY train_text13.py --out ${B}_base $ARGS --stop-step 20 --mix "$KF_MIX" > ${B}_base.log 2>&1 || { echo ITEST_BASE_FAILED; tail -5 ${B}_base.log; exit 1; }
for v in old_a old_b opt1 opt2; do
  mkdir -p ${B}_$v; cp ${B}_base/step_0000020.pt ${B}_base/log.jsonl ${B}_$v/
  case $v in opt1) E="KF_OPT17=1" ;; opt2) E="KF_OPT17=2" ;; *) E="KF_OPT17=" ;; esac
  env $E nice -n 5 $PY train_text13.py --out ${B}_$v $ARGS --resume --mix "$KF_MIX" > ${B}_$v.log 2>&1 || { echo "ITEST_FAILED $v"; tail -6 ${B}_$v.log | cut -c1-300; }
done
$PY - <<'PY' | tee runs17/opt17_itest.txt
import json
def rows(v):
    return {r['step']: r for r in (json.loads(l) for l in open(f'runs17/opt17_it_{v}/log.jsonl')) if 'loss' in r}
R = {v: rows(v) for v in ('old_a', 'old_b', 'opt1', 'opt2')}
steps = sorted(s for s in R['old_a'] if s > 20)
print('step   old_a    old_b    opt1     opt2    | gnorm old_a opt1 opt2')
for s in steps:
    g = lambda v, k: R[v].get(s, {}).get(k, float('nan'))
    print(f'{s:4d}  {g("old_a","loss"):.4f}  {g("old_b","loss"):.4f}  {g("opt1","loss"):.4f}  {g("opt2","loss"):.4f}  |  {g("old_a","gnorm")}  {g("opt1","gnorm")}  {g("opt2","gnorm")}')
d = lambda a, b: max(abs(R[a][s]['loss'] - R[b][s]['loss']) for s in steps if s in R[a] and s in R[b]) if steps else float('nan')
print('max |loss diff| vs old_a:  old_b %.4f   opt1 %.4f   opt2 %.4f' % (d('old_a', 'old_b'), d('old_a', 'opt1'), d('old_a', 'opt2')))
print('ITEST_DONE steps', len(steps), 'last step', {v: max(R[v]) for v in R})
PY
