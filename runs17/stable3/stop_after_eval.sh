#!/bin/bash
# 2026-11-18,. Waits until auto_eval.sh has scored s6000 and a6000 (and has started
# the supervisor, which now exits at once because runs17/stable3/HOLD exists), then stops auto_eval.sh so it does not
# wait for step 8,000. Training checkpoints and f16 exports are left as they are.
R=/opt/keyframe-v12-20261106; cd $R; O=/opt/t18ev/stable3_eval
say() { echo "$(date -u +%T) S3STOP $*" | tee -a $O/run.log; }
until grep -q "S3AUTO step 6000: done" $O/run.log; do sleep 30; done
sleep 30
ae=$(ps -eo pid,args | awk '/bash runs17\/stable3\/auto_eval.sh/ && !/awk/ {print $1}')
[ -n "$ae" ] && kill $ae
tr=$(ps -eo pid,args | awk '/python train_text13.py/ && /runs7b\/stable3/ && !/awk/ {print $1}')
sup=$(ps -eo pid,args | awk '/bash runs17\/stable3\/run_stable3.sh/ && !/awk/ {print $1}')
say "after the step-6000 eval: auto_eval stopped (pid ${ae:-none}); trainer ${tr:-not running}; supervisor ${sup:-not running}; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
[ -n "$tr$sup" ] && say "WARNING: training is running although HOLD exists"
