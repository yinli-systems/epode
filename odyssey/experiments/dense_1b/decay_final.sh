#!/bin/bash
# decay_final.sh: final WSD learning-rate decay of the 1B before the flagship needs the GPUs.
# At START (UTC, default 16:30): stop the auto-add watcher (edu_autoadd.stop), take the newest data snapshot with the English-education-heavy
# 1B shares (cont_prep.sh decayfinal), stop the run at the next checkpoint by exact PID, resume with --steps = current + N and
# --decay-steps = N (linear WSD decay over the last N steps), N = 1300 (~1.37B tokens, ~75 min). Then score main_v2 + avg8 on the result.
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b_cont; L=$D/autoadd.log; N=${N:-1300}; START=${START:-16:30}
say(){ echo "$(date -u +%FT%TZ) decay_final: $*" >> $L; }
say "armed: start $START UTC, N=$N"
until [ "$(date -u +%H:%M)" \> "$START" ] || [ "$(date -u +%H:%M)" = "$START" ]; do sleep 30; done
touch $D/edu_autoadd.stop; say "auto-add stopped (edu_autoadd.stop)"
while pgrep -f "bash $D/edu_autoadd.sh" > /dev/null; do sleep 10; done            # let a restart that is in flight finish first
until pgrep -f "$D/train_dense1b.py" > /dev/null; do sleep 10; done
T0=$(date +%s)
while :; do ck=$(ls -t $OUT/step_*.pt | head -1); [ $(stat -c %Y $ck) -gt $T0 ] && [ $(( $(date +%s) - $(stat -c %Y $ck) )) -gt 30 ] && break; sleep 15; done
cur=$(basename $ck .pt | tr -dc 0-9 | sed 's/^0*//'); TOT=$((cur + N)); say "checkpoint $ck (step $cur) -> decay to step $TOT"
bash $D/cont_prep.sh decayfinal >> $L 2>&1
P=$(pgrep -f "torchrun --standalone --nproc_per_node=2 $D/train_dense1b.py --out $OUT" | head -1)
say "stopping torchrun PID $P"; echo "$(date -u +%FT%TZ) decay_final: torchrun PID $P stopped for the final decay" >> $D/KILL_LOG.txt
[ -n "$P" ] && kill -TERM $P
for i in $(seq 1 60); do pgrep -f "$D/train_dense1b.py" > /dev/null || break; sleep 5; done; sleep 5
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v -w 37504 | grep -q .; do sleep 15; done
echo decayfinal > $D/current_tag; say "resuming with decay: steps $TOT decay $N"
flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b_cont $TOT 32 4 REELS=$D/reels_decayfinal MIXFILE=$D/mix_decayfinal.txt \
  SEED=20261203 LR=6e-4 WARMUP=300 DECAY=$N KF_OPT17=2 KF_GUARD=4 SAVE_EVERY=250 RESUME=1
say "decay run ended rc=$?"
F=$(printf %07d $TOT); [ -f $OUT/step_$F.pt ] || F=$(basename $(ls -t $OUT/step_*.pt | head -1) .pt | tr -dc 0-9)
mkdir -p $D/eval_ckpts; ln -f $OUT/step_$F.pt $D/eval_ckpts/cont_step_$F.pt 2>/dev/null
CKPT=$D/eval_ckpts/cont_step_$F.pt NAMEP=dense1b_final_s bash $D/eval_ckpt.sh $((10#$F)) &
bash $D/avg8_fast.sh $((10#$F)) > $D/avg8/fast_final.out 2>&1
wait; say "final evals done: $(cat $D/avg8/cont_step_$F.txt 2>/dev/null)"
