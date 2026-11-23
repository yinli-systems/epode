#!/bin/bash
# node0 = fywkt2k9y54iaf (2x H100 NVL): workers 0,1 (one per GPU), take4. Args: T0 FP8
T0=$1; FP8=$2
cd /workspace/keyframe
R=/workspace/keyframe/video_model_data_v3/reel_stable_v3
O=/workspace/keyframe/runs/keyframe_take4; X=/workspace/keyframe/runs/keyframe_take4_splice
mkdir -p $O $X
for W in 0 1; do
CUDA_VISIBLE_DEVICES=$W PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup torchrun --nproc_per_node 1 --master_port $((29900+W)) keyframe_train_take4.py \
  --out $O --data $R --val $R/val_clean --xdir $X --worker_id $W --n_workers 6 --node_id 0 --n_nodes 3 --node_workers 0,1 \
  --node_lead $((1-W)) --n_local_workers 2 --data_rank $W --data_world 2 --save_outer 0 --ckpt_replace 1 --micro_bs 4 --accum 32 \
  --t0 $T0 --sync_min 60 --ratio_init 9 --total_tokens 60e9 --ckpt_rounds 1 --outer_lr 1.0 --outer_mom 0.0 --eval_every 250 --fp8 "$FP8" > $O/w$W.out 2>&1 &
done
sleep 3; ps aux | grep -c "[k]eyframe_train.py --out $O"
