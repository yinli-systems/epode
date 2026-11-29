#!/bin/bash
# epic15a19: one no-save full-size run of STOP steps on the baseline-identical data/seed/batch/LR (see chain_full400.sh).
# usage: chain_full_n.sh NAME CFG STOP TIMEOUT [VAR=VAL ...]
W=/opt/pretrain_next/epic15a19_20261129; NAME=$1; CFG=$2; STOP=$3; TO=$4; shift 4
MIX="fwedu13=.09,dclm16f=.12,cosmo13=.008,cc_top=.015,stem_crawl=.01,swallow_code=.04,code=.03,infimath13=.03,zh_edu=.02,edu_zh=.01"
bash $W/code/queue_full.sh $NAME $CFG 8 32 $STOP $TO REELS=/opt/pretrain_next/arch/data/sub65 MIX=$MIX KF_VAL_EVERY=50 KF_VAL_DOCS=64 KF_TE_FUSE_WGRAD=1 KF_NO_STOP_SAVE=1 "$@"
echo "CHAIN_DONE $NAME $(date -u +%FT%TZ)"
