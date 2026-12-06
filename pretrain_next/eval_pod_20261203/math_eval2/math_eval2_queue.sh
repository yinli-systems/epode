#!/bin/bash
# math_eval2_queue.sh: on GPU 1 after math_verify_queue.sh.
# 15000 + Saga x24q: MATH 500 (Minerva 4-shot) + Ape210K zh 400; Saga also gets the format-free math_probe (CFG patched copy).
cd /opt/flag_eval/math_eval2
until grep -q MATH_VERIFY_DONE /opt/flag_eval/data_hunt/kb/math_verify_queue.out 2>/dev/null; do sleep 30; done
until mkdir /opt/flag_eval/gpu_lock/1 2>/dev/null; do sleep 20; done
source /opt/flag_eval/multipl_e/a40_fast_env.sh
PY=/opt/omni-tide-20261102/.venv/bin/python; export HF_HOME=/opt/hf_home HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=1
$PY math_eval2.py /opt/flag_eval/ckpt/step_0015000.pt /opt/flag_eval/results/math_eval2_15000.json > me2_15000.log 2>&1
CFG=/opt/flag_eval/saga_kf7b65.json $PY math_eval2.py /opt/flag_eval/ckpt/saga_x24q.f16.pt /opt/flag_eval/results/math_eval2_saga_x24q.json > me2_saga.log 2>&1
CFG=/opt/flag_eval/saga_kf7b65.json $PY math_probe_cfg.py /opt/flag_eval/ckpt/saga_x24q.f16.pt /opt/flag_eval/results/math_probe_saga_x24q.json > mp_saga.log 2>&1
rmdir /opt/flag_eval/gpu_lock/1; echo MATH_EVAL2_DONE
