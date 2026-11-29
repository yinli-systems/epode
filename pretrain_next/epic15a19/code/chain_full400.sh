#!/bin/bash
# epic15a19 Phase 3/4: full-size 400-step quality+stability run on the SAME data/seed/batch/LR as the baseline tangent long400
# (arch sub65 10-domain clean mix, micro 8 x accum 32, seed 20261106, LR 4e-4, emb 3e-4, router bias 3e-3, warmup 100, val every 50 / 64 docs).
# CKPT=1: seg1 = NAME 0->220 continuous, checkpoint only at 200 (KF_NO_STOP_SAVE=1);
#         seg2 = NAME_r (hard links to NAME's step-200 shards) --resume 200->400, no save. Steps 201..220 = resume-equivalence test.
# CKPT=0: one 400-step no-save run (two locks not needed: ~45 min).
# usage: chain_full400.sh NAME CFG CKPT
W=/opt/pretrain_next/epic15a19_20261129; NAME=$1; CFG=$2; CKPT=${3:-1}
MIX="fwedu13=.09,dclm16f=.12,cosmo13=.008,cc_top=.015,stem_crawl=.01,swallow_code=.04,code=.03,infimath13=.03,zh_edu=.02,edu_zh=.01"
COMMON=(REELS=/opt/pretrain_next/arch/data/sub65 MIX=$MIX KF_VAL_EVERY=50 KF_VAL_DOCS=64 KF_TE_FUSE_WGRAD=1 KF_NO_STOP_SAVE=1)
if [ "$CKPT" = 0 ]; then
  bash $W/code/queue_full.sh $NAME $CFG 8 32 400 3300 "${COMMON[@]}"
else
  bash $W/code/queue_full.sh $NAME $CFG 8 32 220 2100 "${COMMON[@]}" SAVE=1 SAVE_EVERY=200
  ls $W/runs/$NAME/step_0000200.pt.rank1.pt >/dev/null 2>&1 || { echo "no step200 checkpoint, stop"; exit 1; }
  mkdir -p $W/runs/${NAME}_r && ln $W/runs/$NAME/step_0000200.pt.rank0.pt $W/runs/$NAME/step_0000200.pt.rank1.pt $W/runs/${NAME}_r/
  for f in $W/runs/$NAME/step_0000200.pt*.json; do [ -e "$f" ] && ln "$f" $W/runs/${NAME}_r/; done
  bash $W/code/queue_full.sh ${NAME}_r $CFG 8 32 400 2100 "${COMMON[@]}" RESUME=1
fi
echo "CHAIN_DONE $NAME $(date -u +%FT%TZ)"
