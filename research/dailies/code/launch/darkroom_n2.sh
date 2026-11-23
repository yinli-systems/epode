#!/bin/bash
cd /root/keyframe/video_model_data_v3
echo "=== start (xet disabled) $(date -u)" >> reel_stable_v3_n2.log
HF_HUB_DISABLE_XET=1 HF_TOKEN_PATH=/root/.cache/huggingface/token PYTHONHASHSEED=0 nohup /root/keyframe/.venv/bin/python keyframe_darkroom.py scale --out /root/keyframe/video_model_data_v3/reel_stable_v3_n2 --resume_from seed_n0/state.json --pin seed_n0/storyboard.json --seed_dedup seed_n0/dedup,seed_n1/dedup --bench /root/keyframe/video_model_data_v3/benchmark_ngrams_r3.pkl --budget_gb 130 --reserve_gb 150 --shard_tokens 250000000 --procs 120 >> reel_stable_v3_n2.log 2>&1 &
echo started $!
