#!/bin/bash
# Sync v6 end to end with the real trainer, the real relay and the real attach script: two tiny MoE trainers on one GPU
# (beside the 7B), each with its own local exchange root, a local directory standing in for /workspace.
#   1 worker 0 trains alone and listens      2 worker 1 attaches: rounds with equal theta signatures
#   3 worker 1 is killed: worker 0 detaches and keeps training   4 worker 1 attaches again: rounds resume
#   5 both relays stop (transport outage): both detach, keep training; relays return, worker 1 attaches a third time
# Result: runs17/sync18_itest.txt (PASS/FAIL per stage)
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288; . $R/mix7b.env
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_OPT17=2
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TORCHINDUCTOR_CACHE_DIR=$R/.ind_opt17 KF_SYNC18=1 KF_SYNC18_GRACE=120 KF_SYNC18_STALE=45 KF_SYNC18_JOIN=120
PY=/opt/omni-tide-20261102/.venv/bin/python; T=${T18:-/opt/t18}; OUT=${OUT18:-runs17/sync18_itest.txt}
pkill -f "[o]uter-dir $T/" 2>/dev/null; pkill -f "[r]elay18.py --root $T/" 2>/dev/null; sleep 1; rm -rf $T; mkdir -p $T/w0 $T/w1 $T/store $T/run0 $T/run1; : > $OUT
ARGS="--reels /opt/data17/sub65 --cfg runs17/cfg_tiny65.json --steps 100000 --micro 4 --accum 2 --lr 3e-3 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 10 --decay-steps 16 --save-every 100 --seed 17 --share-gpu --outer-every 20 --outer-overlap 4 --num-workers 2"
relays() { for w in 0 1; do nohup $PY relay18.py --root $T/w$w --store $T/store --me $w --run $T/run$w --poll 0.5 --par 4 --bucket 3 >> $T/relay$w.log 2>&1 & done; }
step() { local v; v=$(grep '"loss"' $T/run$1/log.jsonl 2>/dev/null | tail -1 | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['step'])" 2>/dev/null); echo ${v:-0}; }
count() { local c; c=$(grep -c "\"event\": \"$2\"" $T/run$1/log.jsonl 2>/dev/null); echo ${c:-0}; }
wait_for() { local d=$1; shift; for i in $(seq $d); do eval "$*" && return 0; sleep 2; done; return 1; }
say() { echo "$(date -u +%T) $*" | tee -a $OUT; }
tpid() { ps -eo pid,args | grep "[t]rain_text13.py.*--out $T/run$1" | awk '{print $1}' | head -1; }
check_sigs() {   # since the latest attach: at least $1 rounds logged by both workers, and every such round has the same theta signature
  $PY - $1 <<PYCHK
import json, sys
k = int(sys.argv[1]); sig = {}
for w in (0, 1):
    cur = {}
    for l in open('$T/run%d/log.jsonl' % w):
        if '"outer18_attached"' in l or '"outer18_joined"' in l:
            cur = {}
        elif '"outer17"' in l:
            e = json.loads(l); cur[e['round']] = e['theta_sig']
    sig[w] = cur
common = sorted(set(sig[0]) & set(sig[1]))
ok = len(common) >= k and all(sig[0][r] == sig[1][r] for r in common)
print('sigs', 'equal' if ok else 'DIFFER', 'on rounds', common, [(r, sig[0][r], sig[1][r]) for r in common if sig[0][r] != sig[1][r]][:2]); sys.exit(0 if ok else 1)
PYCHK
}
attach1() { KF18_ROOT=$T/w1 KF18_STORE=$T/store KF18_RUN=$T/run1 KF18_PAR=4 KF18_LAUNCH="$PY train_text13.py $ARGS --worker-id 1 --outer-dir $T/w1 --out $T/run1 --resume --mix $KF_MIX" nohup bash runs17/attach18.sh 1 >> $T/attach1.log 2>&1 & }
relays
nohup $PY train_text13.py $ARGS --worker-id 0 --outer-dir $T/w0 --out $T/run0 --mix "$KF_MIX" > $T/train0.log 2>&1 &
wait_for 240 '[ $(step 0) -ge 30 ]' && say "1 PASS worker 0 alone at step $(step 0), listening: $(count 0 outer18_listening)" || { say "1 FAIL worker 0 did not start"; tail -5 $T/train0.log | tee -a $OUT; exit 1; }
attach1
wait_for 300 '[ $(count 1 outer17) -ge 4 ] && [ $(count 0 outer17) -ge 4 ]' && check_sigs 3 >> $OUT 2>&1 && say "2 PASS attached: rounds w0=$(count 0 outer17) w1=$(count 1 outer17), worker 0 never restarted (starts: $(count 0 start))" || { say "2 FAIL first attach"; tail -3 $T/attach1.log $T/train1.log 2>/dev/null | cut -c1-300 | tee -a $OUT; }
r0=$(count 0 outer17); kill -9 $(tpid 1); s0=$(step 0)
wait_for 120 '[ $(count 0 outer_detached) -ge 1 ]' && wait_for 60 "[ \$(step 0) -ge $((s0 + 40)) ]" && say "3 PASS peer killed: worker 0 detached and kept training ($s0 -> $(step 0))" || say "3 FAIL no detach / stalled: step $(step 0), detached $(count 0 outer_detached)"
attach1
wait_for 300 "[ \$(count 0 outer17) -ge $((r0 + 4)) ] && [ \$(count 1 outer18_joined) -ge 2 ]" && check_sigs 3 >> $OUT 2>&1 && say "4 PASS re-attached: rounds w0=$(count 0 outer17), attaches served by worker 0: $(count 0 outer18_attached)" || { say "4 FAIL second attach"; tail -3 $T/attach1.log | cut -c1-300 | tee -a $OUT; }
pkill -f "[r]elay18.py --root $T/"; d0=$(count 0 outer_detached); d1=$(count 1 outer_detached); s0=$(step 0); s1=$(step 1)
wait_for 150 "[ \$(count 0 outer_detached) -gt $d0 ] && [ \$(count 1 outer_detached) -gt $d1 ]" && wait_for 60 "[ \$(step 0) -ge $((s0 + 60)) ] && [ \$(step 1) -ge $((s1 + 60)) ]" && say "5a PASS transport outage: both detached and kept training (w0 $s0 -> $(step 0), w1 $s1 -> $(step 1))" || say "5a FAIL outage handling: detached w0 $(count 0 outer_detached) w1 $(count 1 outer_detached), steps $(step 0) $(step 1)"
relays; r0=$(count 0 outer17); kill $(tpid 1); sleep 3; attach1
wait_for 300 "[ \$(count 0 outer17) -ge $((r0 + 4)) ] && [ \$(count 1 outer18_joined) -ge 3 ]" && check_sigs 3 >> $OUT 2>&1 && say "5b PASS transport back: worker 1 attached a third time, rounds w0=$(count 0 outer17)" || { say "5b FAIL third attach"; tail -3 $T/attach1.log | cut -c1-300 | tee -a $OUT; }
say "pacing w0: paced $(count 0 outer18_paced) [$(grep -h outer18_paced $T/run0/log.jsonl | tail -2 | cut -c30-150 | tr '\n' ' ')] late rounds $(count 0 outer18_late), last 4 lateness: $(grep -h outer18_late $T/run0/log.jsonl | tail -4 | grep -o 'steps_late[^}]*' | tr '\n' ' ') | w1: paced $(count 1 outer18_paced) late $(count 1 outer18_late)"
say "events w0: start $(count 0 start) listening $(count 0 outer18_listening) attached $(count 0 outer18_attached) detached $(count 0 outer_detached) late $(count 0 outer18_late) skipped $(count 0 step_skipped) | w1: joined $(count 1 outer18_joined) detached $(count 1 outer_detached)"
grep -h '"loss"' $T/run0/log.jsonl | tail -1 | cut -c1-110 | tee -a $OUT
pkill -f "[o]uter-dir $T/"; pkill -f "[r]elay18.py --root $T/"; pkill -f "[r]uns17/attach18.sh"
say "SYNC18_ITEST_DONE fails: $(grep -c ' FAIL ' $OUT)"
