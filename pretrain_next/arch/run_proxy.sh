#!/bin/bash
# arch 工作线：一次代理训练（一张 GPU），用 arch/code/train_text13_arch.py（train_text13_next.py 的副本 + 监控 / 范数控制补丁）。
# 必须由 queue_proxy.sh 在 GPU 锁里调用（本脚本自己不拿锁）。数据：/opt/pretrain_next/arch/data/sub65（7B stable 配方的 65K 子集，
# 和 v17 的 arch17 代理同一份；实际只用到其中 15 个域，md5 冻结在 data/sub65_MD5SUMS_frozen.txt）。held-out BPB：/opt/keyframe-v12-20261106/tok/heldout（7 域）。
# usage: run_proxy.sh NAME GPU CFG LR STEPS DECAY STOP [BRANCH_FROM=<run>/step_N.pt] [VAR=VAL ...]
#   STEPS/DECAY 定义 WSD（warmup 200，decay 最后 DECAY 步线性降到 10%）；STOP=停在这一步（可续跑）。
#   BRANCH_FROM：把别的 run 的检查点硬链接进来，从那一步续跑（用来在同一条 stable 上分出不同长度的 decay）。
set -u
NAME=$1 GPU=$2 CFG=$3 LR=$4 STEPS=$5 DECAY=$6 STOP=$7; shift 7
A=/opt/pretrain_next/arch; R=/opt/keyframe-v12-20261106; mkdir -p $A/logs $A/runs
OUT=$A/runs/$NAME; mkdir -p $OUT
PY=/opt/omni-tide-20261102/.venv/bin/python
. $R/mix7b.env
# 只有 15 个数据域拷到了新 pod（Mac 中转的上行太慢，见 README §4.1）：用 mix7b.env 的 KF_MIX 权重，限制在这 15 个域上（训练器会归一化）。
KF_MIX="fwedu13=.09,dclm16f=.12,cosmo13=.008,cc_top=.015,stem_crawl=.01,swallow_code=.04,code=.03,infimath13=.03,wiki_rcqa=.02,flan=.01,sci_mmlu=.0045,zh_edu=.02,edu_zh=.01,gen_reason=.01,tulu_sft=.004"
export PYTHONPATH=$A/code:/opt/pretrain_next/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 \
       KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_OPT17=2 KF_GUARD=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       KF_PROFILE_AT=0 KF_REQUIRE_CHAT=0 KF_VAL_EVERY=${KF_VAL_EVERY:-500} KF_VAL_DOCS=${KF_VAL_DOCS:-100} KF_MON_EVERY=${KF_MON_EVERY:-100} \
       TORCHINDUCTOR_CACHE_DIR=$A/.inductor TRITON_CACHE_DIR=$A/.triton CUDA_VISIBLE_DEVICES=$GPU
BR=""
for kv in "$@"; do case "$kv" in BRANCH_FROM=*) BR=${kv#BRANCH_FROM=};; *) export "$kv";; esac; done
if [ -n "$BR" ] && ! ls $OUT/step_*.pt >/dev/null 2>&1; then ln $A/runs/$BR $OUT/ && ln $A/runs/$BR.meta.json $OUT/ 2>/dev/null; fi
RES=""; ls $OUT/step_*.pt >/dev/null 2>&1 && RES=--resume
cd $R
echo "ARCH $NAME gpu=$GPU cfg=$CFG lr=$LR steps=$STEPS decay=$DECAY stop=$STOP branch=$BR extra=$* $(date -u +%FT%TZ)" >> $A/logs/$NAME.log
taskset -c $((GPU*32))-$((GPU*32+31)) $PY $A/code/train_text13_arch.py --out $OUT --reels $A/data/sub65 --mix "$KF_MIX" --cfg $CFG --steps $STEPS --decay-steps $DECAY --stop-step $STOP \
  --micro ${KF_MICRO:-32} --accum ${KF_ACCUM:-2} --lr $LR --emb-lr ${KF_EMB_LR:-3e-4} --router-bias-lr 3e-3 --warmup ${KF_WARMUP:-200} \
  --save-every ${KF_SAVE_EVERY:-400} --seed ${KF_SEED:-17} --share-gpu $RES >> $A/logs/$NAME.log 2>&1
echo "ARCH_EXIT $NAME rc=$? $(date -u +%FT%TZ)" >> $A/logs/$NAME.log
