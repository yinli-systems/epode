#!/bin/bash
# Epode: e5-base quality scoring loop over finished decon shards (qs_emb/*.eqs.npy), under our GPU lock, nice 10.
export HF_HOME=/opt/fd1t_e/hf_anon HF_TOKEN_PATH=/opt/fd1t_e/no_token PYTHONPATH=/opt/pretrain_next/data1t_v2/pylib
while [ ! -f /opt/fd1t_e/logs/emb_stop ]; do
  flock /opt/pretrain_next/.epode_gpu_lock_data nice -n 10 /opt/vllm-venv/bin/python /opt/pretrain_next/data1t_v2/code/emb_score.py --root /opt/fd1t_e --head /opt/pretrain_next/data1t_v2/emb/head_e5b.pkl --model intfloat/multilingual-e5-base --max-len 512 --bs 512
  sleep 300
done
