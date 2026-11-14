#!/bin/bash
# Mix v8: link this worker's repaired domains (/opt/data28/out/<base>_v8, build28.py) and its half of the new sets
# (/opt/data27/out/w<W>/<name>: fwedu4b_28, pg19_28) into /opt/data17/reels65, check mix7b65_v8.env (written once by
# mix_v8.py from both workers' counts and copied here, md5 given), open every domain with the trainer's own reader on the
# CPU, and write run18_v11.sh = run18_v10.sh with the new mix file. The trainer keeps running: nothing it reads changes.
# usage: stage_mix8.sh <worker 0|1> <start step> <md5 of mix7b65_v8.env>
W=$1; ST=$2; MD5=$3; R=/opt/keyframe-v12-20261106; cd $R || exit 1; T=/opt/data17/reels65; D=/opt/data28/out
[ -n "$MD5" ] && [ "$(md5sum mix7b65_v8.env 2>/dev/null | cut -c1-32)" = "$MD5" ] || { echo "REFUSED: mix7b65_v8.env missing or md5 differs"; exit 1; }
lnk() { p=$1; d=$(basename $p); case $d in _*) return 0;; esac
        ls $p/*.u16 > /dev/null 2>&1 || { echo "MISSING files in $p"; exit 1; }
        [ -e $T/$d ] && [ "$(readlink $T/$d)" != "$p" ] && { echo "REFUSED: $T/$d exists and points elsewhere"; exit 1; }
        ln -sfn $p $T/$d; }
for p in $D/*_v8; do lnk $p; done
for n in fwedu4b_28 pg19_28; do [ -d /opt/data27/out/w$W/$n ] && lnk /opt/data27/out/w$W/$n; done
. ./mix7b65_v8.env; miss=0
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls $T/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING DOMAIN $d"; miss=1; }; done; [ $miss = 0 ] || exit 1
for M in "$KF_MIX" "$KF_DECAY_MIX"; do
  CUDA_VISIBLE_DEVICES= nice -n 19 /opt/omni-tide-20261102/.venv/bin/python -c "
import sys; sys.path.insert(0, '$R'); from kf12_reels import MixedReels
r = MixedReels('$T', sys.argv[1], 4096, 1); x = r.next(4)
print('reader ok:', len(r.domains), 'domains', round(r.tokens / 1e9, 2), 'B tokens; sample batch', tuple(x.shape))" "$M" || { echo "REFUSED: reader failed"; exit 1; }
done
sed -e "s#mix7b65_v7.env#mix7b65_v8.env#g" \
    -e "2s/.*/# From step $ST: data mix v8 (mix_v8.py: audit-27 repairs - mojibake and binary blocks, wiki tables, RACE-passage decontamination, boxed prompt lines, degenerate documents; FineWeb-Edu 4+ 9%, books, more verified code and reading; repeat cap 4 for 150B). Matrix LR 1.0e-3 at 26000 linear to 6e-4 at 57200; 71500 steps: unchanged./" \
    runs17/run18_v10.sh > runs17/run18_v11.sh
bash -n runs17/run18_v11.sh && [ "$(grep -c 'KF_MIX_ENV=$R/mix7b65_v8.env' runs17/run18_v11.sh)" = 1 ] && [ "$(diff runs17/run18_v10.sh runs17/run18_v11.sh | grep -c '^[<>]')" = 4 ] || { echo "REFUSED: run18_v11.sh check failed"; exit 1; }
grep -q "KF_STEPS=71500 KF_LR=1.0e-3" runs17/run18_v11.sh || { echo "REFUSED: run18_v11.sh lost the LR / steps settings"; exit 1; }
echo "$(md5sum mix7b65_v8.env runs17/run18_v11.sh | cut -c1-10 | tr '\n' ' ') STAGE_MIX8_DONE worker $W start $ST"
