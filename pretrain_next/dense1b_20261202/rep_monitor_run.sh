#!/bin/bash
# rep_monitor_run.sh STEP: repetition metrics for the 1B continuation checkpoint STEP and (once) for Prelude-1B-Base, GPU0 (shared).
D=/opt/pretrain_next/dense1b_20261202; S=$(printf %07d $1); mkdir -p $D/rep
C=$D/eval_ckpts/cont_step_$S.pt; [ -f $C ] || ln $D/runs/main1b_cont/step_$S.pt $C
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py
CUDA_VISIBLE_DEVICES=0 $PY $R $D/rep_monitor.py ours $C $D/cfg_dense1b.json $D/rep/ours_s$S.json > $D/rep/ours_s$S.log 2>&1
[ -f $D/rep/prelude.json ] || CUDA_VISIBLE_DEVICES=0 $PY $R $D/rep_monitor.py hf /opt/pretrain_next/evalsci/models/Prelude-1B-Base $D/rep/prelude.json > $D/rep/prelude.log 2>&1
grep -h "^REP" $D/rep/ours_s$S.log $D/rep/prelude.log
