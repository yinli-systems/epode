#!/bin/bash
# take5 on node2 (phig): worker 5 = 4-GPU DDP, GPU benchmark eval after every merge.
# Supervisor: on any exit (e.g. watchdog) wait 60s and resume from the newest checkpoint; stops when the run finishes.
# While the newest checkpoint is still legacy (take4) format, every attempt passes the audited migration metadata.
T0=1793207524
cd /root/keyframe
PY=/root/keyframe/.venv/bin/python
R=/root/keyframe/video_model_data_v3/reel_stable_v3_n2
V=/root/keyframe/video_model_data_v3/seed_n0/val_clean
O=/workspace/keyframe/runs/keyframe_take4; X=/workspace/keyframe/runs/keyframe_take4_splice
FIRST=0
for attempt in $(seq 1 30); do
  MIG=""
  [ "$($PY ckpt_schema.py $O 5)" = "0" ] && MIG="--resume_metadata /root/keyframe/resume_w5_r12.json --reset_residual 1"
  echo "$(date -u +%FT%TZ) take5 w5 start attempt $attempt ${MIG:+(legacy migration)}" >> $O/w5.out
  TORCH_FR_BUFFER_SIZE=4000 TORCH_NCCL_DUMP_ON_TIMEOUT=1 TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/root/keyframe/nccl_trace_w5_ \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 4 --master_port 29900 keyframe_train_take5.py \
    --out $O --data $R --val $V --xdir $X --worker_id 5 --n_workers 6 --node_id 2 --n_nodes 3 --node_workers 5 \
    --node_lead 1 --n_local_workers 1 --data_rank 0 --data_world 4 --save_outer 1 --micro_bs 2 --accum 16 \
    --t0 $T0 --sync_min 60 --ratio_init 1.6 --total_tokens 60e9 --ckpt_rounds 1 --outer_lr 1.0 --outer_mom 0.0 --eval_every 250 --fp8 "" \
    --ce_backend pregrad_triton --ce_chunk 4096 --route_kernels --pinned_loader --mapped_outer_io --async_outer_publish --async_checkpoint \
    --evalset /root/keyframe/keyframe_evalset.json --bench_every 1 --bench_at_start $FIRST --watchdog_min 20 $MIG >> $O/w5.out 2>&1
  rc=$?; FIRST=0
  echo "$(date -u +%FT%TZ) take5 w5 exited rc=$rc" >> $O/w5.out
  [ -f $O/keyframe_final.pt ] && break
  sleep 60
done
