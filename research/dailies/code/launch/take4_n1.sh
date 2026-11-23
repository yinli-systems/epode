#!/bin/bash
# node1 = jzdgga4wsrlcu0 (3x H100 NVL): workers 2,3,4 (one per GPU), take4. Args: T0 FP8
T0=$1; FP8=$2
cd /workspace/keyframe
R=/workspace/keyframe/video_model_data_v3/reel_stable_v3_n1
V=/workspace/keyframe/video_model_data_v3/seed_n0/val_clean
O=/workspace/keyframe/runs/keyframe_take4; X=/workspace/keyframe/runs/keyframe_take4_splice
mkdir -p $O $X
for G in 0 1 2; do W=$((G+2)); L=$([ $G = 0 ] && echo 1 || echo 0)
CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup torchrun --nproc_per_node 1 --master_port $((29900+G)) keyframe_train_take4.py \
  --out $O --data $R --val $V --xdir $X --worker_id $W --n_workers 6 --node_id 1 --n_nodes 3 --node_workers 2,3,4 \
  --node_lead $L --n_local_workers 3 --data_rank $G --data_world 3 --save_outer $L --micro_bs 4 --accum 32 \
  --t0 $T0 --sync_min 60 --ratio_init 9 --total_tokens 60e9 --ckpt_rounds 1 --outer_lr 1.0 --outer_mom 0.0 --eval_every 250 --fp8 "$FP8" > $O/w$W.out 2>&1 &
done
sleep 3; ps aux | grep -c "[k]eyframe_train.py --out $O"
