#!/bin/bash
cd /workspace/keyframe/video_model_data_v3
echo "=== start (xet disabled) $(date -u)" >> reel_stable_v3_n1.log
HF_HUB_DISABLE_XET=1 HF_TOKEN_PATH=/root/.cache/huggingface/token PYTHONHASHSEED=0 nohup python keyframe_darkroom.py scale --out /workspace/keyframe/video_model_data_v3/reel_stable_v3_n1 --node_rank 1 --n_nodes 2 --pin seed_n0/storyboard.json --seed_dedup seed_n0/dedup --bench /workspace/keyframe/video_model_data_v3/benchmark_ngrams_r3.pkl --budget_gb 140 --reserve_gb 150 --shard_tokens 250000000 --procs 100 >> reel_stable_v3_n1.log 2>&1 &
echo started $!
