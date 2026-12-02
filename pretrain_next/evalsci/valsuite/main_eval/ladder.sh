#!/bin/bash
# main 12-01: rank-validation ladder for the main eval set. GPU1 only, under the new-pod GPU lock. usage: ladder.sh SUITE
export SUITE=$1 PY=/opt/omni-tide-20261102/.venv/bin/python GPU=1; S=/opt/pretrain_next/evalsci/valsuite/main_eval/score_main_eval.sh
M=/opt/pretrain_next/evalsci/models; SG=/opt/saga_math/init/Saga-7B-Instruct_mix07; L=/opt/pretrain_next/evalsci/valsuite/${SUITE}_ladder.log
EP="--hf-code $SG --eot-token <|eot|> --end-token <|reserved_0|>"
r(){ echo "$(date -u +%T) $1" >> $L; flock /opt/pretrain_next/.gpu_lock bash $S "$@" >> $L 2>&1; echo "$(date -u +%T) rc=$? $1" >> $L; }
r lyric135m $M/Lyric-135M
r prelude1b $M/Prelude-1B-Base
for q in 0.5B 1.5B 3B 7B; do r qwen25_$q $M/Qwen2.5-$q; done
r saga7b_mix07 $SG $EP
r saga7b_coderl1 /opt/saga_coder/runs/coderl1_saga/hf $EP
r qwen3_30b_a3b_fp8 /opt/saga_chat/models/qwen3_30b_fp8
echo LADDER_DONE >> $L
