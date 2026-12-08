#!/bin/bash
# deepopt: FA4 backward knob benchmark (tools/bench_fa4_bwd.py) in the trainer's environment; arg 1 = FA_DISABLE_2CTA value.
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
export FA_CLC=1 FA_DISABLE_2CTA=${1:-0} CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="/opt/pretrain_next/deps/te_overlay:$PYTHONPATH"
export TRITON_CACHE_DIR=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/cache/triton_unit
cd /opt/pretrain_next/epic15a19_20261129/deepopt
exec /opt/te-venv/bin/python tools/bench_fa4_bwd.py 2cta_off_${1:-0}
