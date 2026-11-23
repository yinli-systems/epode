#!/bin/bash
# node2 = phigzay7e1ldsb (4x H100 SXM, NVLink): one 4-GPU DDP worker (id 5) + the splice hub. Args: T0 FP8
T0=$1; FP8=$2
cd /root/keyframe
PY=/root/keyframe/.venv/bin/python
R=/root/keyframe/video_model_data_v3/reel_stable_v3_n2
V=/root/keyframe/video_model_data_v3/seed_n0/val_clean
O=/workspace/keyframe/runs/keyframe_take4; X=/workspace/keyframe/runs/keyframe_take4_splice
mkdir -p $O $X
TORCH_NCCL_TRACE_BUFFER_SIZE=4000 TORCH_NCCL_DUMP_ON_TIMEOUT=1 TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/root/keyframe/nccl_trace_w5_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup $PY -m torch.distributed.run --nproc_per_node 4 --master_port 29900 keyframe_train_take4.py \
  --out $O --data $R --val $V --xdir $X --worker_id 5 --n_workers 6 --node_id 2 --n_nodes 3 --node_workers 5 \
  --node_lead 1 --n_local_workers 1 --data_rank 0 --data_world 4 --save_outer 1 --micro_bs 3 --accum 11 \
  --t0 $T0 --sync_min 60 --ratio_init 1.6 --total_tokens 60e9 --ckpt_rounds 1 --outer_lr 1.0 --outer_mom 0.0 --eval_every 250 --fp8 "$FP8" > $O/w5.out 2>&1 &
nohup $PY /root/keyframe/splice_hub.py --xdir $X --hub_node 2 --remote 0=<POD_IP>:38537 --remote 1=<POD_IP>:19916 > $O/splice_hub.out 2>&1 &
sleep 3; ps aux | grep -c "[k]eyframe_train.py --out $O"; ps aux | grep -c "[s]plice_hub.py"
