#!/bin/bash
# CPU-only tests (no CUDA): original owner tests as controls + the same tests adapted to the generic files.
# usage: taskset -c 64-127 bash run_cpu_tests.sh     (writes code_owner/validation/*.json, refuses existing)
set -euo pipefail
CO=/opt/pretrain_next/epic15a19_20261129/code_owner
W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
V=$CO/validation; mkdir -p $V
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
export FA_CLC=1 EPIC_QUACK_TILE=1cta_128x256 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=$CO/cache/inductor_te TRITON_CACHE_DIR=$CO/cache/triton_te
TAIL="/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:$PYTHONPATH:/opt/pretrain_next/deps/te_overlay"
PY=/opt/te-venv/bin/python
TS=$(date -u +%Y%m%dT%H%M%SZ)
cd /opt/keyframe-v12-20261106
echo "== control: original test_cpu_owner.py, original PYTHONPATH (no code_owner)"
PYTHONPATH="$TAIL" $PY $W/test_cpu_owner.py $V/orig_test_cpu_owner_$TS.json
echo "== generic: test_cpu_owner_generic.py (shim OIC + generic backend)"
PYTHONPATH="$CO:$TAIL" $PY $CO/test_cpu_owner_generic.py $V/test_cpu_owner_generic_$TS.json
echo "== control: original owner_cache v4 test_cpu_contracts.py on original backend"
PYTHONPATH="$TAIL" timeout 120 $PY /opt/pretrain_next/epic_owner_cache_20261129/versions/v4/test_cpu_contracts.py --report $V/orig_test_cpu_contracts_$TS.json && echo ok
echo "== generic: same v4 test on owner_cache_backend_generic.py"
PYTHONPATH="$CO:$TAIL" timeout 120 $PY $CO/test_cpu_contracts_generic.py --report $V/test_cpu_contracts_generic_$TS.json && echo ok
