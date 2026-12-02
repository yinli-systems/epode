#!/bin/bash
# decay_relaunch.sh (2026-12-02 16:45Z): the 16:37 decay start OOMed (the step-3750 auto-eval took 66 GB on GPU1 at the same moment);
# decay_final.sh read the failed run as finished. Relaunch the same decay segment: resume from step 3750, steps 5050, decay 1300, same
# snapshot (reels_decayfinal / mix_decayfinal.txt). Start only when no other job is on the GPUs AND no eval process is running, and verify
# that training is actually stepping; then run the final evaluations on the last checkpoint.
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b_cont; L=$D/autoadd.log; say(){ echo "$(date -u +%FT%TZ) decay_relaunch: $*" >> $L; }
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w 37504 | grep -q . || pgrep -f "score_valsuite.py|lm_eval17.py|rep_monitor.py" > /dev/null; do sleep 10; done
say "GPUs idle, no evals running: relaunching the decay (steps 5050, decay 1300, resume from step 3750)"
( flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b_cont 5050 32 4 REELS=$D/reels_decayfinal MIXFILE=$D/mix_decayfinal.txt \
    SEED=20261203 LR=6e-4 WARMUP=300 DECAY=1300 KF_OPT17=2 KF_GUARD=4 SAVE_EVERY=250 RESUME=1; echo "$(date -u +%FT%TZ) decay_relaunch: run_dense1b exited rc=$?" >> $L ) &
for i in $(seq 1 40); do sleep 15; s=$(tail -1 $OUT/log.jsonl | grep -o '"step": [0-9]*' | tr -dc 0-9); [ -n "$s" ] && [ "$s" -gt 3755 ] && break; done
say "training stepping: $(tail -1 $OUT/log.jsonl | cut -c1-120)"
wait
last=$(ls $OUT/step_*.pt | sort | tail -1); F=$(basename $last .pt | tr -dc 0-9); say "decay segment finished; last checkpoint $last"
grep -q '"step": 5050\|"step": 5040' $OUT/log.jsonl || say "WARNING: log does not reach step 5050"
while pgrep -f "score_valsuite.py" > /dev/null; do sleep 15; done
ln -f $last $D/eval_ckpts/cont_step_$F.pt 2>/dev/null
CKPT=$D/eval_ckpts/cont_step_$F.pt NAMEP=dense1b_final_s bash $D/eval_ckpt.sh $((10#$F)) &
bash $D/avg8_fast.sh $((10#$F)) > $D/avg8/fast_final.out 2>&1
mkdir -p $D/rep; bash $D/rep_monitor_run.sh $((10#$F)) > $D/rep/run_final.out 2>&1
wait; say "final evals done: $(cat $D/avg8/cont_step_$F.txt 2>/dev/null) | $(grep -h '^REP' $D/rep/run_final.out | head -1)"
