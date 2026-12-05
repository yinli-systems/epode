#!/bin/bash
# emo_requeue10.sh (peer-eval pod; 2026-12-05 ~22:02 Dubai): Emo_1b14b_1T used up its 3 start attempts while Preanneal BPB engine
# held the memory (old run_one_vn_tf.sh). When its gated_run (1876950) has ended, requeue it once with the new runner (waits for 38 GB
# free before each of 6 attempts), on the EMO lock, need 44.
cd /opt/peer_eval
while kill -0 1876950 2>/dev/null; do sleep 10; done
n=$(ls results/allenai__Emo_1b14b_1T/*.json 2>/dev/null | grep -v bpb.json | wc -l)
[ $n -ge 23 ] && exit 0
export GATE_LOCK=/opt/peer_eval/hf_start_emo.lock; m=allenai__Emo_1b14b_1T
echo "$(date -u +%T) requeue $m groups (runner waits for memory, need 44, own lock)" >> logs/ckpt_series.log
GPU_UTIL=0.13 exec bash gated_run.sh 44 $m logs/run_vn_$m.log bash run_one_vn_tf.sh peer_$m models/$m results/$m all
