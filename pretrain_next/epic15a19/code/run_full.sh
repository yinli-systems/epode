#!/bin/bash
# epic15a19: full-size 2-GPU pair run (copy of /opt/pretrain_next/bench/run_pair_fast.sh; outputs only in our dir).
# Must be called inside flock /opt/pretrain_next/.gpu_lock by queue scripts.
# usage: run_full.sh NAME CFG MICRO ACCUM STOP [VAR=VAL ...]   (VAR: SAVE=1 SAVE_EVERY=N RESUME=1 TRAINER=... MIX=... REELS=...)
set -u
NAME=$1 CFG=$2 MICRO=$3 ACC=$4 STOP=$5; shift 5
W=/opt/pretrain_next/epic15a19_20261129; R=/opt/keyframe-v12-20261106
. /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
. /opt/pretrain_next/deps/dg_env.sh
unset KF_MICRO KF_MICRO_SCHEDULE; export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT= KF_TE=1 KF_DG_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1 \
       MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4 KF_STEP_AUDIT=1 KF_LOG_EVERY=10
export PYTHONPATH=$W/code:/opt/pretrain_next/code:$PYTHONPATH:/opt/pretrain_next/deps/te_overlay TORCHINDUCTOR_CACHE_DIR=$W/.inductor_te TRITON_CACHE_DIR=$W/.triton_te \
       CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN
for kv in "$@"; do export "$kv"; done
OUT=$W/runs/$NAME
EXTRA=--no-save; [ "${SAVE:-}" = 1 ] && EXTRA="--save-every ${SAVE_EVERY:-200}"
if [ "${RESUME:-}" = 1 ]; then EXTRA="$EXTRA --resume"; else [ -e $OUT ] && { echo "refuse existing $OUT"; exit 73; }; fi
mkdir -p $W/logs
cd $R
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > $W/logs/$NAME.gpucheck 2>&1
echo "EPIC15A19 $NAME full pair2 cfg=$CFG micro=$MICRO accum=$ACC stop=$STOP extra=$* $(date -u +%FT%TZ)" >> $W/logs/$NAME.log
exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 ${TRAINER:-$W/code/train_text13_epic.py} \
  --out $OUT --reels ${REELS:-/opt/pretrain_next/bench/reels} --mix "${MIX:-real=1}" --cfg $CFG --steps ${STEPS:-100000} --stop-step $STOP --micro $MICRO --accum $ACC \
  --lr ${LR:-4e-4} --emb-lr ${EMB_LR:-3e-4} --router-bias-lr ${RB_LR:-3e-3} --warmup ${WARMUP:-100} --seed ${SEED:-20261106} ${DECAY_STEPS:+--decay-steps $DECAY_STEPS} $EXTRA --share-gpu >> $W/logs/$NAME.log 2>&1
