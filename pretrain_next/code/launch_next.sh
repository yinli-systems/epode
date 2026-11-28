#!/bin/bash
# Epode flagship 15.6B MoE pretraining (pretrain_next copy of runs17/stable3/launch_7b_x.sh, the launcher mid41 used).
# Model: configs/cfg_flagship15b6_s{1,2,3}_*.json (d3072, 26 layers: 2 dense + 24 MoE of 44 experts x ff1408 top-4 + shared
# ff3072, GQA 24/4, window 1024 + global every 4, tied 65K embedding (tok17/bpe65536_r1), global-layer RoPE base 1e6 from
# step 0): 15.57B total, 3.11B active with head. Everything not listed below is the original launcher unchanged:
#   phases   s1_stable (4k) -> s2_mid (8k) -> s3_anneal (16k): one WSD schedule (KF_STEPS / KF_DECAY_STEPS are the same in every
#            phase), each phase resumes the previous state with its own cfg, mix and --stop-step (KF_STAGE names it)
#   tokens   constant tokens per step across phases: rows per step = KF_TOKENS_PER_STEP / seq, accum = rows / micro
#   mix      MIX13_STRICT=1: a missing domain is an error, never a silent renormalization
#   guards   KF_GO=1 required (nothing starts by accident); CPU preflight (checks/run_preflight.sh) on the exact reels and
#            recipe of the phase; disk preflight: free space >= KF_MIN_FREE_GB (default 4 full states of ~97 GB)
#   trainer  pretrain_next/code/train_text13_next.py (RoPE base from cfg, special-row norms, ckpt meta + index)
# usage: KF_GO=1 KF_WORKER=0|1 KF_LR=... launch_next.sh s1_stable|s2_mid|s3_anneal [micro]
# required per phase: KF_STOP (stop step of this phase); s2/s3: KF_MIX_ENV=<mix_next.py output env>
# The original overrides still work: KF_REELS KF_CFG KF_OUT KF_OUTER_TAG KF_SAVE_EVERY KF_NO_KEEPER KF_OUTER_ROOT KF_NO_SAVE
#   KF_INIT KF_SYNC18 KF_SOLO KF_FLAT_LR KF_FLAT_WD KF_ANNEAL_START KF_ANNEAL_TO KF_EXTRA
set -u
[ "${KF_GO:-}" = 1 ] || { echo "refusing to start: set KF_GO=1 (training starts only on an explicit OK)"; exit 2; }
R=/opt/keyframe-v12-20261106; cd "$R"
PN=${KF_NEXT_DIR:-/opt/pretrain_next}        # this folder, deployed as a NEW directory (never over existing ones)
ulimit -n 524288
export PYTHONPATH=$PN/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 \
       TORCHINDUCTOR_CACHE_DIR=$R/.inductor15b6 OMP_NUM_THREADS=8 KF_OUTER_STATE=${KF_OUTER_STATE:-$R/runs15b6/outer_state}
export KF_FUSED_SWIGLU=${KF_FUSED_SWIGLU:-1} KF_BF16_RESID=${KF_BF16_RESID:-1} KF_PERF17=${KF_PERF17:-1}
export KF_GUARD=${KF_GUARD:-5}             # spike guard: skip an update whose grad norm is 5x its running mean (train_text13)
export KF_PROFILE_AT=${KF_PROFILE_AT:-60}   # top kernels + trace of steps 60-63 on a fresh start (real data); resumes never hit it
export KF_VAL_EVERY=${KF_VAL_EVERY:-500} MIX13_STRICT=1 KF_CKPT_LAYERS=${KF_CKPT_LAYERS:-0}   # set from the memory bench
[ -n "${KF_MTP:-}" ] && export KF_MTP
PY=/opt/omni-tide-20261102/.venv/bin/python
[ -n "${KF_LR:-}" ] || { echo "set KF_LR (decided from the LR checks)"; exit 2; }
PHASE=${1:-}; case "$PHASE" in
  s1_stable) CFG_DEF=cfg_flagship15b6_s1_stable_4k.json;  MIX_DEF=$PN/recipe/mix_flagship15b6_s1_stable.env ;;
  s2_mid)    CFG_DEF=cfg_flagship15b6_s2_mid_8k.json;     MIX_DEF= ;;
  s3_anneal) CFG_DEF=cfg_flagship15b6_s3_anneal_16k.json; MIX_DEF= ;;
  *) echo "usage: launch_next.sh s1_stable|s2_mid|s3_anneal [micro]"; exit 2 ;;
esac
export KF_STAGE=flagship15b6_$PHASE
CFG=${KF_CFG:-$PN/configs/$CFG_DEF}
SEQ=$($PY -c "import json;print(json.load(open('$CFG'))['seq'])")
KF_MIX_ENV=${KF_MIX_ENV:-$MIX_DEF}; [ -s "$KF_MIX_ENV" ] || { echo "no mix env for $PHASE (run code/mix_next.py first)"; exit 2; }; . "$KF_MIX_ENV"
M=${KF_REELS:-${KF_REELS_PHASE:-$R/reels_15b6}}; mkdir -p $M
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do
  [ -e $M/$d ] || { echo "missing domain $d in $M"; exit 3; }
done
# disk: a full training state of the 15.6B is ~97 GB (7B: 43 GB); keep7b keeps the newest 3, plus the one being written
NEED=${KF_MIN_FREE_GB:-400}; FREE=$(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge "$NEED" ] || { echo "disk preflight: ${FREE} GB free < ${NEED} GB needed"; exit 4; }
# CPU checks on exactly what this phase will read (EOT closure, chat ids, recipe bans / shares); KF_SKIP_CHECKS=1 to skip
if [ -z "${KF_SKIP_CHECKS:-}" ]; then
  bash $PN/checks/run_preflight.sh "$M" "$KF_MIX" "$PN/recipe/recipe_flagship15b6.json" "$PHASE" || { echo "preflight checks failed"; exit 5; }
fi
# 1.05M tokens per step in every phase (the 7B's 256 rows x 4096): rows = TPS / seq, accum = rows / micro
TPS=${KF_TOKENS_PER_STEP:-1048576}; ROWS=$((TPS / SEQ)); MICRO=${2:-$(( 8 * 4096 / SEQ > 0 ? 8 * 4096 / SEQ : 1 ))}; ACC=$((ROWS / MICRO))
[ $((ROWS % MICRO)) = 0 ] || { echo "rows per step $ROWS not divisible by micro $MICRO"; exit 2; }
# 400B tokens stable + 40B mid + 10B anneal per worker by default (recipe tokens_b): steps = tokens / TPS
STEPS=${KF_STEPS:-429153}; DECAY=${KF_DECAY_STEPS:-$((STEPS / 10))}; W=${KF_WORKER:-0}; STOP=${KF_STOP:?set KF_STOP (stop step of this phase)}
C="--reels $M --cfg $CFG --steps $STEPS --micro $MICRO --accum $ACC --lr $KF_LR --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 2000 --decay-steps $DECAY --save-every ${KF_SAVE_EVERY:-1000}"
[ -n "${KF_FLAT_LR:-}" ] && C="$C --flat-lr $KF_FLAT_LR"; [ -n "${KF_FLAT_WD:-}" ] && C="$C --flat-wd $KF_FLAT_WD"
[ -n "${KF_ANNEAL_TO:-}" ] && C="$C --anneal-start ${KF_ANNEAL_START:-0} --anneal-to $KF_ANNEAL_TO"
O="--outer-every ${KF_OUTER_EVERY:-125} --outer-overlap ${KF_OUTER_OVERLAP:-24} --worker-id $W --num-workers 2"; OD=${KF_OUTER_ROOT:-/workspace/flagship15b6/outer}
[ -n "${KF_NO_SAVE:-}" ] && O="$O --no-save"
RUN=${KF_OUT:-runs15b6/main}; TAG=${KF_OUTER_TAG:-15b6}_$PHASE
SOLO=""; [ -n "${KF_SOLO:-}" ] && { O="--worker-id $W --num-workers 1"; SOLO="--solo"; }
[ -n "${KF_SYNC18:-}" ] && { OD=${KF_OUTER_ROOT:-/opt/outer18}; SOLO="--solo"; export KF_SYNC18; }
INIT=""; [ -n "${KF_INIT:-}" ] && INIT="--init $KF_INIT"
mkdir -p $RUN logs
keeper() {
  [ -n "${KF_NO_KEEPER:-}" ] && return
  pgrep -f "keep7b.py --run $RUN" >/dev/null || nohup $PY keep7b.py --run $RUN --worker $W --backup /workspace/flagship15b6/ckpt \
      --outer-dir "$1" --every 5000 --keep 3 $SOLO >> logs/keep15b6.log 2>&1 &
}
X=""; ls $RUN/step_*.pt >/dev/null 2>&1 && X=--resume
[ "$PHASE" != s1_stable ] && [ -z "$X" ] && { echo "$PHASE resumes the previous phase: no checkpoint in $RUN"; exit 2; }
keeper $OD/$TAG
if [ -n "${KF_SOLO:-}" ]; then OUTER=""; elif [ -n "${KF_SYNC18:-}" ]; then OUTER="--outer-dir $OD"; else OUTER="--outer-dir $OD/$TAG"; fi
MIXARG=$($PY $PN/code/mix13_next.py $M "$KF_MIX") || { echo "mix13 strict: a domain of the mix has no data"; exit 3; }
exec $PY $PN/code/train_text13_next.py $C $O $OUTER $X $INIT --mix "$MIXARG" --stop-step $STOP --out $RUN ${KF_EXTRA:-}
