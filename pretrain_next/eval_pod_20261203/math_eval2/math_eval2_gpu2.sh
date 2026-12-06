#!/bin/bash
# math_eval2_gpu2.sh: run the math evals on OUR reserved GPU 2 now instead of queueing on GPU 1.
# Uses the run_step_eval.sh take protocol: mkdir reserve/take_2, stop the reserve holder (exact PID from reserve/2.hold), keep gpu_lock/2,
# hold 0.9 GiB for ourselves; on exit release (rmdir gpu_lock/2 + reserve/take_2) so reserve_gpu.sh re-reserves a GPU.
# Also stops the superseded GPU-1 queue (math_eval2_queue.sh, exact PID 1870014), logged in KILL_LOG.
D=/opt/flag_eval; cd $D/math_eval2
if ps -o args= -p 1870014 | grep -q math_eval2_queue.sh; then kill 1870014; echo "$(date -u +%FT%TZ) killed 1870014 math_eval2_queue.sh (superseded by math_eval2_gpu2.sh on reserved GPU 2)" >> $D/KILL_LOG; fi
mkdir $D/reserve/take_2 || { echo "TAKE_FAILED"; exit 1; }
hp=$(cat $D/reserve/2.hold); rm -f $D/reserve/2.hold
ps -o args= -p $hp | grep -q gpu_hold.py && kill $hp && echo "$(date -u +%FT%TZ) stopped reserve hold $hp on GPU 2 (take protocol, math_eval2)" >> $D/KILL_LOG
sleep 2
PY=/opt/omni-tide-20261102/.venv/bin/python
CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> me2_hold.log 2>&1 & myhold=$!
source $D/multipl_e/a40_fast_env.sh
export HF_HOME=/opt/hf_home HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=2
$PY math_eval2.py $D/ckpt/step_0015000.pt $D/results/math_eval2_15000.json > me2_15000.log 2>&1
CFG=$D/saga_kf7b65.json $PY math_eval2.py $D/ckpt/saga_x24q.f16.pt $D/results/math_eval2_saga_x24q.json > me2_saga.log 2>&1
CFG=$D/saga_kf7b65.json $PY math_probe_cfg.py $D/ckpt/saga_x24q.f16.pt $D/results/math_probe_saga_x24q.json > mp_saga.log 2>&1
kill $myhold; rmdir $D/gpu_lock/2; rmdir $D/reserve/take_2; echo MATH_EVAL2_DONE
