#!/bin/bash
# arch 工作线（第 2 版，2026-11-29 08:40 UTC 起）：一次代理训练。和 run_proxy.sh 的区别（旧文件保留，台账里的旧 run 用它）：
#   1) 默认数据配比 = epic_lab 的 10 域"干净"配比（去掉 wiki_rcqa / flan / sci_mmlu / gen_reason / tulu_sft 这 5 个像 benchmark / 指令的域），
#      和 /opt/pretrain_next/epic_lab_20261129 的 control / norm 代理完全同一份数据，可直接对照；
#   2) CPU 核由队列指定（CORES=…；一张 GPU 上并行两个代理时各 16 核），不再按 GPU 号固定 32 核；
#   3) 存检查点间隔默认 800（磁盘：1.26B 参数的代理一个检查点 ~8 GB）。
# 必须由 queue_proxy2.sh 在 GPU 锁里调用（本脚本自己不拿锁）。
# usage: run_proxy2.sh NAME GPU CFG LR STEPS DECAY STOP [BRANCH_FROM=<run>/step_N.pt] [VAR=VAL ...]
set -u
NAME=$1 GPU=$2 CFG=$3 LR=$4 STEPS=$5 DECAY=$6 STOP=$7; shift 7
A=/opt/pretrain_next/arch; R=/opt/keyframe-v12-20261106; mkdir -p $A/logs $A/runs
OUT=$A/runs/$NAME; mkdir -p $OUT
PY=/opt/omni-tide-20261102/.venv/bin/python
MIX_DEFAULT="fwedu13=.09,dclm16f=.12,cosmo13=.008,cc_top=.015,stem_crawl=.01,swallow_code=.04,code=.03,infimath13=.03,zh_edu=.02,edu_zh=.01"
export PYTHONPATH=$A/code:/opt/pretrain_next/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 \
       MKL_NUM_THREADS=4 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 \
       KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_OPT17=2 KF_GUARD=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       KF_PROFILE_AT=0 KF_REQUIRE_CHAT=0 KF_VAL_EVERY=${KF_VAL_EVERY:-200} KF_VAL_DOCS=${KF_VAL_DOCS:-100} KF_MON_EVERY=${KF_MON_EVERY:-100} \
       TORCHINDUCTOR_CACHE_DIR=$A/.inductor TRITON_CACHE_DIR=$A/.triton CUDA_VISIBLE_DEVICES=$GPU
BR=""; MIX=$MIX_DEFAULT
for kv in "$@"; do case "$kv" in BRANCH_FROM=*) BR=${kv#BRANCH_FROM=};; MIX=*) MIX=${kv#MIX=};; *) export "$kv";; esac; done
if [ -n "$BR" ] && ! ls $OUT/step_*.pt >/dev/null 2>&1; then ln $A/runs/$BR $OUT/ && ln $A/runs/$BR.meta.json $OUT/ 2>/dev/null; fi
RES=""; ls $OUT/step_*.pt >/dev/null 2>&1 && RES=--resume
cd $R
echo "ARCH2 $NAME gpu=$GPU cores=${CORES:-auto} cfg=$CFG lr=$LR steps=$STEPS decay=$DECAY stop=$STOP branch=$BR extra=$* $(date -u +%FT%TZ)" >> $A/logs/$NAME.log
taskset -c ${CORES:-$((GPU*32))-$((GPU*32+31))} $PY $A/code/train_text13_arch.py --out $OUT --reels $A/data/sub65 --mix "$MIX" --cfg $CFG --steps $STEPS --decay-steps $DECAY --stop-step $STOP \
  --micro ${KF_MICRO:-32} --accum ${KF_ACCUM:-2} --lr $LR --emb-lr ${KF_EMB_LR:-3e-4} --router-bias-lr 3e-3 --warmup ${KF_WARMUP:-200} \
  --save-every ${KF_SAVE_EVERY:-800} --seed ${KF_SEED:-17} --share-gpu $RES >> $A/logs/$NAME.log 2>&1
echo "ARCH_EXIT $NAME rc=$? $(date -u +%FT%TZ)" >> $A/logs/$NAME.log
