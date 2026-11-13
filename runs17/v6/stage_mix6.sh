#!/bin/bash
# Mix v6: link this worker's half of the four data23 domains into /opt/data17/reels65/<name>, write their token counts,
# generate mix7b65_v6.env with mix_v6.py and run18_v9.sh = run18_v8.sh with the new mix (nothing else changes).
# The trainer keeps running: nothing that it reads is changed here. Existing names are never replaced.
# usage: stage_mix6.sh <worker 0|1> <start step>
W=$1; ST=$2; R=/opt/keyframe-v12-20261106; cd $R || exit 1; T=/opt/data17/reels65; D=/opt/data23
for d in obqa23 arcx23 phys23 mmlux23; do
  [ -e $T/$d ] && [ "$(readlink $T/$d)" != "$D/out/w$W/$d" ] && { echo "REFUSED: $T/$d exists and points elsewhere"; exit 1; }
  ls $D/out/w$W/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING: $D/out/w$W/$d"; exit 1; }; ln -sfn $D/out/w$W/$d $T/$d
done
python3 - obqa23 arcx23 phys23 mmlux23 > /opt/t18/sizes_v6.json <<'PY'
import glob, json, os, sys
print(json.dumps({d: sum(os.path.getsize(f) for f in glob.glob(f'/opt/data17/reels65/{d}/*.u16')) // 2 for d in sys.argv[1:]}))
PY
python3 $D/code/mix_v6.py mix7b65_v5.env mix7b65_v6.env $ST /opt/t18/sizes_v6.json || { echo "REFUSED: mix_v6.py failed"; exit 1; }
. ./mix7b65_v6.env; miss=0; for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls $T/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING DOMAIN $d"; miss=1; }; done; [ $miss = 0 ] || exit 1
python3 -c "
import sys; a=dict(x.split('=') for x in sys.argv[1].split(',')); print('stable domains', len(a), 'sum %.6f' % sum(map(float, a.values())), 'min share %.2e' % min(map(float, a.values())), 'qasc in mix:', 'b17_qasc_c' in a)" "$KF_MIX"
sed -e "s#mix7b65_v5.env#mix7b65_v6.env#g" \
    -e "2s/.*/# From step $ST: data mix v6 (mix_v6.py: OpenBookQA, ARC-layout science, physical and everyday reasoning, 59,500 more MMLU auxiliary questions; QASC removed). Sync 50 \/ 24, outer momentum 0.5, matrix LR 1.8e-3 at 16500 linear to 6e-4 at 76800: unchanged./" runs17/run18_v8.sh > runs17/run18_v9.sh
bash -n runs17/run18_v9.sh && [ "$(grep -c 'KF_OUTER_EVERY=50 KF_OUTER_OVERLAP=24 KF_LR=1.8e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=16500 KF_ANNEAL_TO=6e-4 KF_MIX_ENV=$R/mix7b65_v6.env' runs17/run18_v9.sh)" = 1 ] && [ "$(grep -c 'KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5' runs17/run18_v9.sh)" = 1 ] && [ "$(diff <(sed 2d runs17/run18_v8.sh | sed 's/mix7b65_v5/mix7b65_vX/g') <(sed 2d runs17/run18_v9.sh | sed 's/mix7b65_v6/mix7b65_vX/g') | wc -l)" = 0 ] || { echo "REFUSED: run18_v9.sh is not as expected"; exit 1; }
echo "$(md5sum mix7b65_v6.env runs17/run18_v9.sh | cut -c1-10 | tr '\n' ' ') STAGE_MIX6_DONE worker $W start $ST"
