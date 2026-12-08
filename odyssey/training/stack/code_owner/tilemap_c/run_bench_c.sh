#!/bin/bash
# epic15a19: run the C tile-map microbenchmark on both GPUs (micro 12 on GPU0, micro 8 on GPU1) inside the GPU lock.
# Env/PYTHONPATH = the owner stack (run_owner_generic.sh) so the same frozen moe_fp8 / quack_rowscale / tilemap_adapter are used.
E=/opt/pretrain_next/epic15a19_20261129; D=$E/code_owner/tilemap_c; OUT=$E/results/tilemap_c; mkdir -p $OUT
flock /opt/pretrain_next/.gpu_lock bash -c '
  E=/opt/pretrain_next/epic15a19_20261129; D=$E/code_owner/tilemap_c; OUT=$E/results/tilemap_c
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU process, abort"; exit 3; }
  echo "$(date -u +%FT%TZ) got-lock [epic15a19 tilemap_c bench]"
  source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
  source /opt/pretrain_next/deps/dg_env.sh
  export EPIC_QUACK_TILE=1cta_128x256 OMP_NUM_THREADS=4 KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP=
  W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
  export PYTHONPATH="/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:${PYTHONPATH:-}"
  export TRITON_CACHE_DIR=$E/code_owner/cache/triton_te
  ( CUDA_VISIBLE_DEVICES=0 timeout 1200 taskset -c 0-15 /opt/te-venv/bin/python $D/bench_c_tilemap.py --micro 12 --out $OUT/bench_micro12.json > $OUT/bench_micro12.log 2>&1; echo "micro12 rc=$?" ) &
  ( CUDA_VISIBLE_DEVICES=1 timeout 1200 taskset -c 32-47 /opt/te-venv/bin/python $D/bench_c_tilemap.py --micro 8 --out $OUT/bench_micro8.json > $OUT/bench_micro8.log 2>&1; echo "micro8 rc=$?" ) &
  wait
  echo "$(date -u +%FT%TZ) release [epic15a19 tilemap_c bench]"'
