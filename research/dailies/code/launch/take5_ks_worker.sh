#!/bin/bash
# take5 supervisor for one single-GPU worker on a KS node (fywk / jzdg).
# Usage: take5_ks_worker.sh WORKER GPU NODE_ID NODE_WORKERS NODE_LEAD DATA_RANK DATA_WORLD SAVE_OUTER DATA_DIR [VAL_PER_SOURCE]
W=$1; G=$2; NID=$3; NW=$4; LEAD=$5; DR=$6; DW=$7; SO=$8; R=$9; VPS=${10:-2}
T0=1793207524
cd /workspace/keyframe
V=/workspace/keyframe/video_model_data_v3/seed_n0/val_clean
[ -d /workspace/keyframe/video_model_data_v3/reel_stable_v3/val_clean ] && [ "$NID" = 0 ] && V=/workspace/keyframe/video_model_data_v3/reel_stable_v3/val_clean
O=/workspace/keyframe/runs/keyframe_take4; X=/workspace/keyframe/runs/keyframe_take4_splice
NL=$(echo $NW | tr ',' '\n' | wc -l)
for attempt in $(seq 1 30); do
  MIG=""
  if [ "$(python ckpt_schema.py $O $W)" = "0" ]; then
    MIG="--resume_metadata /workspace/keyframe/resume_w$W.json"; [ "$LEAD" = 1 ] && MIG="$MIG --reset_residual 1"
  fi
  echo "$(date -u +%FT%TZ) take5 w$W start attempt $attempt ${MIG:+(legacy migration)}" >> $O/w$W.take5.out
  CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node 1 --master_port $((29900+G)) keyframe_train_take5.py \
    --out $O --data $R --val $V --xdir $X --worker_id $W --n_workers 6 --node_id $NID --n_nodes 3 --node_workers $NW \
    --node_lead $LEAD --n_local_workers $NL --data_rank $DR --data_world $DW --save_outer $SO --micro_bs 4 --accum 32 \
    --t0 $T0 --sync_min 60 --ratio_init 9 --total_tokens 60e9 --ckpt_rounds 1 --outer_lr 1.0 --outer_mom 0.0 --eval_every 250 --fp8 "" \
    --val_per_source $VPS --ce_backend pregrad_triton --ce_chunk 4096 --route_kernels --pinned_loader --zero_grad_none \
    --mapped_outer_io --async_outer_publish --async_checkpoint --watchdog_min 20 $MIG >> $O/w$W.take5.out 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) take5 w$W exited rc=$rc" >> $O/w$W.take5.out
  [ -f $O/keyframe_final.pt ] && break
  sleep 60
done
