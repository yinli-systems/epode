#!/bin/bash
# Epode: score shipped norm shards (norm_s_in/norm/<g>/<s>/...) with e5 -> /opt/fd1t_e/qs_norm; delete each norm file after its score exists.
export HF_HOME=/opt/fd1t_e/hf_anon HF_TOKEN_PATH=/opt/fd1t_e/no_token PYTHONPATH=/opt/pretrain_next/data1t_v2/pylib
cd /opt/fd1t_e; mkdir -p norm_s_in/norm qs_norm
while [ ! -f logs/normemb_stop ]; do
  flock /opt/pretrain_next/.epode_gpu_lock_data nice -n 10 /opt/vllm-venv/bin/python /opt/pretrain_next/data1t_v2/code/emb_score.py --root /opt/fd1t_e/norm_s_in \
     --in-dir norm --out-dir ../qs_norm --head /opt/pretrain_next/data1t_v2/emb/head_e5b.pkl --model intfloat/multilingual-e5-base --max-len 512 --bs 512 --workers 6
  for f in norm_s_in/norm/*/*/part-*.jsonl.zst; do [ -f "$f" ] || continue; g=$(echo $f | cut -d/ -f3); s=$(echo $f | cut -d/ -f4); b=$(basename $f)
    [ -f qs_norm/${g}__${s}__$b.eqs.npy ] && rm -f $f; done
  sleep 120
done
