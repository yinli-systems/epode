#!/usr/bin/env bash
set -euo pipefail
# Controlled branch B: continue exactly from optimizer+sampler checkpoint step64 to step128.
# This does NOT restart anneal; trainer auto-resumes latest post_s*.pt in OUT.
# Run only after evaluating B step64 and confirming available GPU/disk capacity.
cd /root/keyframe
SRC=/root/keyframe/lc_1m_r84_20261102_anneal_seed_lc64.pt
OUT=/root/keyframe/lc_1m_r84_20261102_anneal_avg8_v2_long10
test -s "$SRC"
test -s "$OUT/post_s000064.pt"
test ! -e "$OUT/post_s000128.pt"
test -s /root/keyframe/lc_1m_r84_20261102_quality_pack_local/long.bin
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=/root/keyframe:/root/keyframe/runs/deploy78
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=/root/keyframe/lc_inductor_r84
exec /root/keyframe/.venv/bin/python -m torch.distributed.run \
 --standalone --nproc_per_node 4 \
 /root/keyframe/lc_1m_r84_20261102_video_model_post_quality_v3.py \
 --mode lc --init "$SRC" --out "$OUT" \
 --seq 32768 --rope_theta_global 1000000 \
 --long /root/keyframe/lc_1m_r84_20261102_quality_pack_local/long.bin \
 --short /workspace/video-model/keyframe/reel_mid90_p0_held \
 --long_frac 0.10 --long_start_frac 0.17 \
 --tokens 603979776 --accum 12 \
 --lr 0.000018 --warmup 12 --decay_frac 1.0 \
 --max_steps 128 --ckpt_every 64 \
 --ce_backend pregrad_triton --route_kernels --route_tiled --cross_doc_attention
