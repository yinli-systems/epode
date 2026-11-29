#!/bin/bash
# deepopt: run a python unit test in the trainer's environment (production.env + DeepGEMM/TE env + FA4 overlay), one GPU.
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
export FA_CLC=1 CUDA_VISIBLE_DEVICES=${DP_GPU:-0}
export PYTHONPATH="/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/deps/te_overlay:$PYTHONPATH"
export TRITON_CACHE_DIR=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/cache/triton_unit
export TORCHINDUCTOR_CACHE_DIR=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/cache/inductor_unit
cd /opt/keyframe-v12-20261106
exec /opt/te-venv/bin/python "$@"
