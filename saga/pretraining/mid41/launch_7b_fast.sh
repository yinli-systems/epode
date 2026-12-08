#!/bin/bash
# Epode Saga 7B MoE pretraining from scratch on two DiLoCo workers (pod B = worker 0, pod A = worker 1), whole model per GPU.
# Model: kf7b65_cfg.json (d2048, 24 layers: 2 dense + 22 MoE of 44 experts x ff1024 top-4 + shared ff2048, GQA 16/4, window 1024 + global
# every 4, tied 65K embedding): 6.93B total, 1.39B active with head. Layer 1 is dense (v17): as an MoE layer it routed by
# token identity and fell out of balance (load CV 0.5-1.0, dead experts) while every deeper layer stayed at 0.1-0.25.
# v17 decisions (reports/v17_decisions.md):
#   tokenizer  bpe65536_r1 (tok17/): -4.4% tokens for the same text, better held-out BPB on 6 of 7 domains (zh -6.2%)
#   data       /opt/data17/reels65: exact global dedup + 13-token decontamination against every base-model test set
#   sync       outer_sync17 (int8 + error feedback, 32-part I/O, fully overlapped): ~1.3 s blocked per round instead of
#              103-163 s; H=125 inner steps, the outer update lands 24 steps after its round starts
#   speed      micro 16 (126.8K tok/s, 48.9% MFU on one B300), fused SwiGLU, bf16 residual, perf17 grad add
#   MTP / LR   KF_MTP / KF_LR from the proxy + full-shape checks (pass them explicitly)
# Checkpoints every 1000 steps; keep7b.py (started below) backs up every 5000th to /workspace with sha256 read-back and
# prunes old local ones only under the retention rule (workers agree, verified backup exists, newest 3 kept).
# usage: KF_WORKER=0|1 KF_LR=... [KF_MTP=lam] launch_7b.sh stable|decay [micro]
# smoke/test overrides: KF_REELS=<dir with every mix domain> KF_CFG=<cfg> KF_OUT=<run dir> KF_OUTER_TAG=<exchange subdir>
#                       KF_SAVE_EVERY=<steps> KF_STOP=<stop step> KF_NO_KEEPER=1
#        KF_OUTER_ROOT=<dir>: exchange dir root (default /workspace/keyframe_v12_20261106/outer)
#        KF_NO_SAVE=1: no checkpoints or outer state (speed tests)   KF_INIT=<ckpt>: start from its weights (speed tests)
#        KF_SYNC18=1: sync v6 (outer_sync18.py): the trainer listens for / joins a peer through the local dir KF_OUTER_ROOT
#                     (default /opt/outer18) that relay18.py mirrors; KF_ATTACH_NONCE + KF_ATTACH_SHA when joining
#        KF_SOLO=1: this worker trains alone (no outer sync), e.g. while the other pod's /workspace is down; the other
#                   worker rejoins later from one of this worker's checkpoints (fresh outer loop from shared weights)
set -u
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
# fast variant (runs17/mid41/launch_7b_fast.sh): PYTHONPATH / inductor cache / trainer come from the release profile
[ -n "${KF_TRAINER:-}" ] || { echo 'KF_TRAINER (release trainer) required'; exit 2; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 KF_OUTER_STATE=${KF_OUTER_STATE:-$R/runs7b/outer_state}
export KF_FUSED_SWIGLU=${KF_FUSED_SWIGLU:-1} KF_BF16_RESID=${KF_BF16_RESID:-1} KF_PERF17=${KF_PERF17:-1}
export KF_GUARD=${KF_GUARD:-5}             # spike guard: skip an update whose grad norm is 5x its running mean (train_text13)
export KF_PROFILE_AT=${KF_PROFILE_AT:-60}   # top kernels + trace of steps 60-63 on a fresh start (real data); resumes never hit it
[ -n "${KF_MTP:-}" ] && export KF_MTP
PY=/opt/omni-tide-20261102/.venv/bin/python
[ -n "${KF_LR:-}" ] || { echo "set KF_LR (decided from the LR checks)"; exit 2; }
KF_MIX_ENV=${KF_MIX_ENV:-$R/mix7b.env}; . "$KF_MIX_ENV"
M=${KF_REELS:-$R/reels_7b65}; mkdir -p $M
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do
  [ -e $M/$d ] && continue
  if [ -d /opt/data17/reels65/$d ] && ls /opt/data17/reels65/$d/*.u16 >/dev/null 2>&1; then ln -s /opt/data17/reels65/$d $M/$d; fi
  [ -e $M/$d ] || { echo "missing domain $d in $M"; exit 3; }
done
# 100B tokens per worker: 96000 steps x 256 rows x 4096 = 1.05M tokens per step; decay over the last 20%
STEPS=${KF_STEPS:-96000}; DECAY=${KF_DECAY_STEPS:-$((STEPS / 5))}; END=$((STEPS - DECAY)); W=${KF_WORKER:-0}; MICRO=${2:-16}; ACC=$((256 / MICRO))
C="--reels $M --cfg $R/${KF_CFG:-kf7b65_cfg.json} --steps $STEPS --micro $MICRO --accum $ACC --lr $KF_LR --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 2000 --decay-steps $DECAY --save-every ${KF_SAVE_EVERY:-1000}"
# optional (unset = unchanged): vector/scalar AdamW LR and weight decay, linear stable-phase anneal
[ -n "${KF_FLAT_LR:-}" ] && C="$C --flat-lr $KF_FLAT_LR"; [ -n "${KF_FLAT_WD:-}" ] && C="$C --flat-wd $KF_FLAT_WD"
[ -n "${KF_ANNEAL_TO:-}" ] && C="$C --anneal-start ${KF_ANNEAL_START:-0} --anneal-to $KF_ANNEAL_TO"
# sync interval / landing delay in steps: KF_OUTER_EVERY / KF_OUTER_OVERLAP (default 125 / 24; 50 / 12 from step 16500, run18_v5.sh). Both workers must use the same values.
O="--outer-every ${KF_OUTER_EVERY:-125} --outer-overlap ${KF_OUTER_OVERLAP:-24} --worker-id $W --num-workers 2"; OD=${KF_OUTER_ROOT:-/workspace/keyframe_v12_20261106/outer}
[ -n "${KF_NO_SAVE:-}" ] && O="$O --no-save"
RUN=${KF_OUT:-runs7b/main}; TAG=${KF_OUTER_TAG:-7b17}; STOP=${KF_STOP:-$END}
SOLO=""; [ -n "${KF_SOLO:-}" ] && { O="--worker-id $W --num-workers 1"; SOLO="--solo"; }
[ -n "${KF_SYNC18:-}" ] && { OD=${KF_OUTER_ROOT:-/opt/outer18}; SOLO="--solo"; export KF_SYNC18; }   # v6 (outer_sync18): local exchange root carried by relay18.py; the keeper needs no peer agreement
INIT=""; [ -n "${KF_INIT:-}" ] && INIT="--init $KF_INIT"   # speed tests: weights of a checkpoint, fresh optimizer, step 0
mkdir -p $RUN logs
keeper() {   # $1 = exchange dir of this phase
  [ -n "${KF_NO_KEEPER:-}" ] && return
  pgrep -f "keep7b.py --run $RUN" >/dev/null || nohup $PY keep7b.py --run $RUN --worker $W --backup /workspace/keyframe_v12_20261106/ckpt7b \
      --outer-dir "$1" --every 5000 --keep 3 $SOLO >> logs/keep7b.log 2>&1 &
}
case "$1" in
  stable) X=""; ls $RUN/step_*.pt >/dev/null 2>&1 && X=--resume; keeper $OD/$TAG
          if [ -n "${KF_SOLO:-}" ]; then OUTER=""; elif [ -n "${KF_SYNC18:-}" ]; then OUTER="--outer-dir $OD"; else OUTER="--outer-dir $OD/$TAG"; fi
          exec $PY "$KF_TRAINER" $C $O $OUTER $X $INIT --mix "$($PY mix13.py $M "$KF_MIX")" --stop-step $STOP --out $RUN ${KF_EXTRA:-} ;;
  decay)  keeper $OD/${TAG}_decay
          exec $PY "$KF_TRAINER" $C $O --outer-dir $OD/${TAG}_decay --resume --mix "$($PY mix13.py $M "$KF_DECAY_MIX")" --out $RUN ;;
  *) echo "usage: launch_7b.sh stable|decay [micro]"; exit 2 ;;
esac
