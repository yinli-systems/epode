#!/bin/bash
# The new parts of the v6 restart, end to end on two tiny MoE trainers (beside the 7B, like sync18_itest.sh), with the
# trainer staged for the restart (/opt/t18/stage_v6/train_text13.py), the real relay, attach script, xw20.py and make_start21.py:
#   1 worker 0 starts with KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5 and logs outer_cfg with momentum 0.5, gain 1.4
#   2 worker 1 attaches: rounds with equal theta signatures
#   3 both stop; the mean of worker 0's last two checkpoints + the last checkpoint's optimizer/data state -> start checkpoint
#   4 worker 0 resumes from it at the same step, loss close to the loss before the stop, no skipped steps
#   5 worker 1 attaches to the restarted worker 0: rounds with equal theta signatures again
# Uses its own folder /opt/t21_itest (never /opt/t18). Result: /opt/t21_itest/result.txt   RUN ONLY AFTER THE USER'S GO-AHEAD.
R=/opt/keyframe-v12-20261106; cd $R || exit 1; ulimit -n 524288; . $R/mix7b.env
export PYTHONPATH=/opt/t21_itest/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TORCHINDUCTOR_CACHE_DIR=$R/.ind_opt17 KF_SYNC18=1 KF_SYNC18_GRACE=120 KF_SYNC18_STALE=45 KF_SYNC18_JOIN=120 KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5
PY=/opt/omni-tide-20261102/.venv/bin/python; T=/opt/t21_itest; OUT=$T/result.txt
[ -s /opt/t18/stage_v6/train_text13.py ] && [ -s /opt/t18/stage_v6/make_start21.py ] || { echo "REFUSED: /opt/t18/stage_v6 is not staged"; exit 1; }
pkill -f "[o]uter-dir /opt/t21_itest/" 2>/dev/null; pkill -f "[r]elay18.py --root /opt/t21_itest/" 2>/dev/null; sleep 1
[ -d /opt/t21_itest ] && mv /opt/t21_itest /opt/t21_itest.old_$(date -u +%H%M%S)
mkdir -p $T/w0 $T/w1 $T/store $T/run0 $T/run1 $T/code $T/xw; : > $OUT
cp /opt/t18/stage_v6/train_text13.py $T/code/train_text13.py      # the staged trainer, run from its own folder: the live one is untouched
ARGS="--reels /opt/data17/sub65 --cfg runs17/cfg_tiny65.json --steps 100000 --micro 4 --accum 2 --lr 3e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 10 --decay-steps 16 --save-every 100 --seed 17 --share-gpu --outer-every 20 --outer-overlap 4 --num-workers 2"
TR="$PY $T/code/train_text13.py"
relays() { for w in 0 1; do nohup $PY relay18.py --root $T/w$w --store $T/store --me $w --run $T/run$w --poll 0.5 --par 4 --bucket 3 >> $T/relay$w.log 2>&1 & done; }
step() { local v; v=$(grep '"loss"' $T/run$1/log.jsonl 2>/dev/null | tail -1 | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['step'])" 2>/dev/null); echo ${v:-0}; }
loss() { grep '"loss"' $T/run$1/log.jsonl 2>/dev/null | tail -${2:-1} | python3 -c "import sys,json; v=[json.loads(l)['loss'] for l in sys.stdin]; print(round(sum(v)/len(v),4))" 2>/dev/null; }
count() { local c; c=$(grep -c "\"event\": \"$2\"" $T/run$1/log.jsonl 2>/dev/null); echo ${c:-0}; }
wait_for() { local d=$1; shift; for i in $(seq $d); do eval "$*" && return 0; sleep 2; done; return 1; }
say() { echo "$(date -u +%T) $*" | tee -a $OUT; }
tpid() { ps -eo pid,args | grep "[t]rain_text13.py.*--out $T/run$1" | awk '{print $1}' | head -1; }
check_sigs() { $PY - $1 <<PYCHK
import json, sys
k = int(sys.argv[1]); sig = {}
for w in (0, 1):
    cur = {}
    for l in open('$T/run%d/log.jsonl' % w):
        if '"outer18_attached"' in l or '"outer18_joined"' in l: cur = {}
        elif '"outer17"' in l:
            e = json.loads(l); cur[e['round']] = e['theta_sig']
    sig[w] = cur
common = sorted(set(sig[0]) & set(sig[1])); ok = len(common) >= k and all(sig[0][r] == sig[1][r] for r in common)
print('sigs', 'equal' if ok else 'DIFFER', 'on rounds', common); sys.exit(0 if ok else 1)
PYCHK
}
attach1() { KF18_ROOT=$T/w1 KF18_STORE=$T/store KF18_RUN=$T/run1 KF18_PAR=4 KF18_LAUNCH="$TR $ARGS --worker-id 1 --outer-dir $T/w1 --out $T/run1 --resume --mix $KF_MIX" nohup bash runs17/attach18.sh 1 >> $T/attach1.log 2>&1 & }
finish() { pkill -f "[o]uter-dir /opt/t21_itest/"; pkill -f "[r]elay18.py --root /opt/t21_itest/"; pkill -f "KF18_ROOT=/opt/t21_itest" 2>/dev/null; say "ITEST_V6_DONE fails: $(grep -c ' FAIL ' $OUT)"; exit 0; }
relays
nohup $TR $ARGS --worker-id 0 --outer-dir $T/w0 --out $T/run0 --mix "$KF_MIX" > $T/train0.log 2>&1 &
wait_for 240 '[ $(step 0) -ge 30 ]' || { say "1 FAIL worker 0 did not start"; tail -5 $T/train0.log | tee -a $OUT; finish; }
CFG=$(grep -h '"outer_cfg"' $T/run0/log.jsonl | tail -1)
echo "$CFG" | grep -q '"mom": 0.5' && echo "$CFG" | grep -q '"gain": 1.4' && say "1 PASS outer settings: $CFG" || say "1 FAIL outer settings: $CFG"
attach1
wait_for 300 '[ $(count 1 outer17) -ge 4 ] && [ $(count 0 outer17) -ge 4 ]' && check_sigs 3 >> $OUT 2>&1 && say "2 PASS attached: rounds w0=$(count 0 outer17) w1=$(count 1 outer17)" || { say "2 FAIL attach"; tail -3 $T/attach1.log | tee -a $OUT; finish; }
wait_for 300 '[ $(ls $T/run0/step_*.pt 2>/dev/null | wc -l) -ge 2 ]' || { say "3 FAIL fewer than two checkpoints"; finish; }
kill $(tpid 1) 2>/dev/null; pkill -f "KF18_ROOT=/opt/t21_itest" 2>/dev/null; kill $(tpid 0); wait_for 60 '[ -z "$(tpid 0)" ]'; L0=$(loss 0 10); S0=$(step 0)
A=$(ls $T/run0/step_*.pt | tail -2 | head -1); B=$(ls $T/run0/step_*.pt | tail -1); BS=$(basename $B)
$PY xw20.py export $A $T/xw/a.f16.pt > $T/xw.log 2>&1 && $PY xw20.py export $B $T/xw/b.f16.pt >> $T/xw.log 2>&1 && $PY xw20.py mean $T/xw/avg.f16.pt $T/xw/a.f16.pt $T/xw/b.f16.pt >> $T/xw.log 2>&1 \
  && $PY /opt/t18/stage_v6/make_start21.py $B $T/xw/avg.f16.pt $T/xw/$BS >> $T/xw.log 2>&1 && grep -q MAKE_START21 $T/xw.log \
  && say "3 PASS start checkpoint from the mean of $(basename $A) and $BS: $(grep MAKE_START21 $T/xw.log | cut -c1-200)" || { say "3 FAIL start checkpoint"; tail -5 $T/xw.log | tee -a $OUT; finish; }
mkdir -p $T/run0_abandoned; mv $B $T/run0_abandoned/; mv $T/xw/$BS $T/run0/$BS; SB=$((10#$(echo $BS | tr -dc 0-9)))
sleep 50                                                        # the heartbeats go stale (KF_SYNC18_STALE=45)
k0=$(count 0 step_skipped); nohup $TR $ARGS --worker-id 0 --outer-dir $T/w0 --out $T/run0 --resume --mix "$KF_MIX" >> $T/train0.log 2>&1 &
wait_for 240 "[ \$(step 0) -ge $((SB + 30)) ] && [ \$(step 0) -lt $((SB + 400)) ]" || { say "4 FAIL worker 0 did not resume from step $SB (now $(step 0))"; tail -5 $T/train0.log | tee -a $OUT; finish; }
L1=$(loss 0 10); $PY -c "import sys; a, b = float(sys.argv[1]), float(sys.argv[2]); sys.exit(0 if abs(a - b) < 0.5 else 1)" $L0 $L1 && [ $(count 0 step_skipped) -eq $k0 ] \
  && say "4 PASS resumed from the averaged start at step $SB (stopped at $S0): loss $L0 before, $L1 after, no skipped steps" || say "4 FAIL loss $L0 before, $L1 after, skipped $(( $(count 0 step_skipped) - k0 ))"
r0=$(count 0 outer17); attach1
wait_for 300 "[ \$(count 0 outer17) -ge $((r0 + 4)) ] && [ \$(count 1 outer18_joined) -ge 2 ]" && check_sigs 3 >> $OUT 2>&1 && say "5 PASS worker 1 attached to the restarted worker 0: rounds w0=$(count 0 outer17)" || { say "5 FAIL attach after the restart"; tail -3 $T/attach1.log | tee -a $OUT; }
finish
