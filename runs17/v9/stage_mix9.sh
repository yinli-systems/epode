#!/bin/bash
# Mix v9: link this worker's half of the fix sets (/opt/data30/out/w<W>/<name>, copied md5-checked by pull30.sh) into
# /opt/data17/reels65, check mix7b65_v9.env (written once by mix_v9.py from both workers' counts and copied here, md5
# given), open both mixes with the trainer's own reader on the CPU, and write run18_v12.sh = run18_v11.sh with the new
# mix file. The trainer keeps running: nothing it reads changes (new names only, no existing link is touched).
# usage: stage_mix9.sh <worker 0|1> <start step> <md5 of mix7b65_v9.env>
W=$1; ST=$2; MD5=$3; R=/opt/keyframe-v12-20261106; cd $R || exit 1; T=/opt/data17/reels65; D=/opt/data30/out/w$W
[ -n "$MD5" ] && [ "$(md5sum mix7b65_v9.env 2>/dev/null | cut -c1-32)" = "$MD5" ] || { echo "REFUSED: mix7b65_v9.env missing or md5 differs"; exit 1; }
grep -q PULL30_DONE /opt/t18/stage_v9/pull30.log || { echo "REFUSED: pull30.sh has not finished"; exit 1; }
lnk() { p=$1; d=$(basename $p)
        ls $p/*.u16 > /dev/null 2>&1 || { echo "MISSING files in $p"; exit 1; }
        [ -e $T/$d ] && [ "$(readlink $T/$d)" != "$p" ] && { echo "REFUSED: $T/$d exists and points elsewhere"; exit 1; }
        ln -sfn $p $T/$d; }
for p in $D/*/; do lnk ${p%/}; done
. ./mix7b65_v9.env; miss=0
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls $T/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING DOMAIN $d"; miss=1; }; done; [ $miss = 0 ] || exit 1
for M in "$KF_MIX" "$KF_DECAY_MIX"; do
  CUDA_VISIBLE_DEVICES= nice -n 19 /opt/omni-tide-20261102/.venv/bin/python -c "
import sys; sys.path.insert(0, '$R'); from kf12_reels import MixedReels
r = MixedReels('$T', sys.argv[1], 4096, 1); x = r.next(4)
print('reader ok:', len(r.domains), 'domains', round(r.tokens / 1e9, 2), 'B tokens; sample batch', tuple(x.shape))" "$M" || { echo "REFUSED: reader failed"; exit 1; }
done
sed -e "s#mix7b65_v8.env#mix7b65_v9.env#g" \
    -e "2s/.*/# From step $ST: data mix v9 (mix_v9.py: weakness-fix sets life29, law29, med30, rev30, long30, aqua30, dis30, moral30, yn30, var30; replaced AQuA \/ MedMCQA \/ msol16o_gsm format sets; repeat cap 4 for 150B). Matrix LR 1.0e-3 at 26000 linear to 6e-4 at 57200; 71500 steps: unchanged./" \
    runs17/run18_v11.sh > runs17/run18_v12.sh
bash -n runs17/run18_v12.sh && [ "$(grep -c 'KF_MIX_ENV=$R/mix7b65_v9.env' runs17/run18_v12.sh)" = 1 ] && [ "$(diff runs17/run18_v11.sh runs17/run18_v12.sh | grep -c '^[<>]')" = 4 ] || { echo "REFUSED: run18_v12.sh check failed"; exit 1; }
grep -q "KF_STEPS=71500 KF_LR=1.0e-3" runs17/run18_v12.sh || { echo "REFUSED: run18_v12.sh lost the LR / steps settings"; exit 1; }
echo "$(md5sum mix7b65_v9.env runs17/run18_v12.sh | cut -c1-10 | tr '\n' ' ') STAGE_MIX9_DONE worker $W start $ST"
