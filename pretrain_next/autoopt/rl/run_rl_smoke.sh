#!/bin/bash
# usage: run_rl_smoke.sh <tag> <gpu> <model> [args...]
t=$1; g=$2; m=$3; shift 3
. /opt/autoopt/env.sh
export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
cd /opt/autoopt
nice -n 5 /opt/autoopt/evenv/bin/python rl/grpo_smoke.py --model models/${m}_np2 --out rl/$t.json "$@" > rl/$t.log 2>&1
