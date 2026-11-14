#!/bin/bash
# Mix v7: link this worker's repaired domains (/opt/data26/out/<d>_v7, built by build26.py) and its half of the new
# reading / educational sets (/opt/data27/out/w<W>/<d>, build27.py) into /opt/data17/reels65,
# check mix7b65_v7.env (written once by mix_v7.py from both workers' counts and copied here, md5 given), open every
# domain with the trainer's own reader on the CPU, and write run18_v10.sh = run18_v9.sh with the new mix.
# The trainer keeps running: nothing that it reads is changed here. Existing names are never replaced.
# usage: stage_mix7.sh <worker 0|1> <start step> <md5 of mix7b65_v7.env>
W=$1; ST=$2; MD5=$3; R=/opt/keyframe-v12-20261106; cd $R || exit 1; T=/opt/data17/reels65; D=/opt/data26/out
[ -n "$MD5" ] && [ "$(md5sum mix7b65_v7.env 2>/dev/null | cut -c1-32)" = "$MD5" ] || { echo "REFUSED: mix7b65_v7.env missing or md5 differs"; exit 1; }
for p in $D/*_v7; do
  d=$(basename $p); case $d in _*) continue;; esac                    # _samples_v7 etc.: audit samples, not a domain
  ls $p/*.u16 > /dev/null 2>&1 || { echo "MISSING files in $p"; exit 1; }
  [ -e $T/$d ] && [ "$(readlink $T/$d)" != "$p" ] && { echo "REFUSED: $T/$d exists and points elsewhere"; exit 1; }
  ln -sfn $p $T/$d
done
for p in /opt/data27/out/w$W/*; do                                   # new sets (build27.py), this worker's half
  [ -d $p ] || continue; d=$(basename $p); case $d in _*) continue;; esac; ls $p/*.u16 > /dev/null 2>&1 || { echo "MISSING files in $p"; exit 1; }
  [ -e $T/$d ] && [ "$(readlink $T/$d)" != "$p" ] && { echo "REFUSED: $T/$d exists and points elsewhere"; exit 1; }
  ln -sfn $p $T/$d
done
. ./mix7b65_v7.env; miss=0
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls $T/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING DOMAIN $d"; miss=1; }; done; [ $miss = 0 ] || exit 1
for M in "$KF_MIX" "$KF_DECAY_MIX"; do
  CUDA_VISIBLE_DEVICES= nice -n 19 /opt/omni-tide-20261102/.venv/bin/python -c "
import sys; sys.path.insert(0, '$R'); from kf12_reels import MixedReels
r = MixedReels('$T', sys.argv[1], 4096, 1); x = r.next(4)
print('reader ok:', len(r.domains), 'domains', round(r.tokens / 1e9, 2), 'B tokens; sample batch', tuple(x.shape))" "$M" || { echo "REFUSED: reader failed"; exit 1; }
done
sed -e "s#mix7b65_v6.env#mix7b65_v7.env#g" \
    -e "2s/.*/# From step $ST: data mix v7 (mix_v7.py: FIM-permuted code restored, canned refusals and contamination-blocklisted documents removed, label and format repairs; new FineWeb-Edu 4+, reading comprehension with evidence, execution-verified code; repeat cap 4). Sync 50 \/ 24, outer momentum 0.5, matrix LR 1.8e-3 at 16500 linear to 6e-4 at 76800: unchanged./" \
    runs17/run18_v9.sh > runs17/run18_v10.sh
bash -n runs17/run18_v10.sh && [ "$(grep -c 'KF_MIX_ENV=$R/mix7b65_v7.env' runs17/run18_v10.sh)" = 1 ] && [ "$(diff runs17/run18_v9.sh runs17/run18_v10.sh | grep -c '^[<>]')" = 4 ] || { echo "REFUSED: run18_v10.sh check failed"; exit 1; }
echo "$(md5sum mix7b65_v7.env runs17/run18_v10.sh | cut -c1-10 | tr '\n' ' ') STAGE_MIX7_DONE worker $W start $ST"
