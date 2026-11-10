#!/bin/bash
# Two-pod end-to-end smoke of the real 7B launcher (sync v4, checkpoint + outer state, crash, resume), on the 49K data.
#   phase 1: train to step >= 270 (rounds at 125 and 250; checkpoint + outer state at 250), then kill (simulated crash)
#   phase 2: relaunch: resumes from step 250, re-runs that round, trains to 400 with per-phase timing from step 300
# Pass criteria (printed): no Traceback, outer17_resume at 250, theta_sig of every round equal on both pods (sig files).
# usage: smoke7b.sh <worker>      (start on both pods within a minute of each other)
R=/opt/keyframe-v12-20261106; cd $R; W=$1
export KF_WORKER=$W KF_LR=2e-3 KF_REELS=$R/reels_7b KF_CFG=kf7b_d2_cfg.json KF_OUT=runs17/smoke7b KF_OUTER_TAG=smoke17 \
       KF_SAVE_EVERY=250 KF_STOP=400 KF_NO_KEEPER=1 KF_OUTER_STATE=$R/runs17/smoke7b_state
L=runs17/smoke7b.train.log
step() { python3 -c "
import json,sys
s=0
for l in open('$KF_OUT/log.jsonl'):
    try: d=json.loads(l); s=max(s, d.get('step', 0)) if 'loss' in d else s
    except Exception: pass
print(s)" 2>/dev/null || echo 0; }
bash launch_7b.sh stable > $L 2>&1 & P=$!
until [ "$(step)" -ge 270 ]; do sleep 10; kill -0 $P 2>/dev/null || { echo "SMOKE_FAIL phase1 exited"; tail -5 $L; exit 1; }; done
pkill -f "train_text13.py.*runs17/smoke7b"; wait $P 2>/dev/null; echo "SMOKE killed at step $(step)"
ls $KF_OUT/step_*.pt*; ls $KF_OUTER_STATE
sleep 30
KF_TIMING_AT=300 bash launch_7b.sh stable > runs17/smoke7b.resume.log 2>&1 || { echo "SMOKE_FAIL phase2"; tail -5 runs17/smoke7b.resume.log; exit 1; }
grep -h "outer17_resume\|outer_fresh_start\|resume_older" $KF_OUT/log.jsonl | cut -c1-200
grep -h '"event": "outer17"' $KF_OUT/log.jsonl | python3 -c "
import sys, json
for l in sys.stdin:
    d=json.loads(l); print('ROUND', d['round'], d['step'], d['theta_sig'], 'blocked', round(d['copy_s']+d['join_wait_s']+d['apply_s'],2), 'round_s', d['round_s'], 'save_s', d['save_s'])"
grep -h '"event": "timing"' $KF_OUT/log.jsonl | tail -3 | cut -c1-250
grep -h '"loss"' $KF_OUT/log.jsonl | python3 -c "
import sys, json
for l in sys.stdin:
    d=json.loads(l)
    if d['step'] % 50 == 0: print('STEPLOG', d['step'], d['loss'], d['tok_s'], d.get('router_cv'), d.get('dead'), d.get('peak_gib'))"
cat /workspace/keyframe_v12_20261106/outer/smoke17/sig_w0.json; echo; cat /workspace/keyframe_v12_20261106/outer/smoke17/sig_w1.json; echo
grep -c Traceback $L runs17/smoke7b.resume.log
echo SMOKE_DONE
