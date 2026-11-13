#!/bin/bash
# Mix v5: link this worker's half of every new domain into /opt/data17/reels65/<name>
# (where launch_7b.sh looks), write the per-worker token counts, generate mix7b65_v5.env with mix_v5.py, and write
# run18_v8.sh = run18_v7.sh with the new mix and the landing delay of the sync widened from 12 to 24 steps (in most
# rounds at 50 / 12 the peer's update arrived 7-16 steps after the planned landing). The trainer keeps running: nothing
# that it reads is changed here. Existing names are never replaced. usage: stage_mix5.sh <worker 0|1> <start step>
W=$1; ST=$2; R=/opt/keyframe-v12-20261106; cd $R || exit 1; T=/opt/data17/reels65; D=/opt/data22; [ "$W" = 0 ] && P=N || P=M
link() { [ -e $T/$2 ] && [ "$(readlink $T/$2)" != "$1" ] && { echo "REFUSED: $T/$2 exists and points elsewhere"; exit 1; }
         ls $1/*.u16 > /dev/null 2>&1 || { echo "MISSING: $1"; exit 1; }; ln -sfn $1 $T/$2; }
NEW=""
for x in b17_mmlupro_style:4 b18_mcq10:4 b18_mcq4:3 b17_mmlu_aux:3 b17_medmcqa:3 b17_medqa:3 b17_aqua:3 b17_logic_mc:3 b17_race:3; do
  s=${x%:*}; k=${x#*:}; for v in $(seq 2 $k); do link $D/fmt/${s}_c$v ${s}_c$v; NEW="$NEW ${s}_c$v"; done; done
for s in b18_mcq4 b17_medmcqa b17_medqa b17_logic_mc b17_aqua b17_mmlu_aux b17_race b18_mcq10; do
  for k in 1 2; do link $D/pad4/$P/${s}_p$k ${s}_p$k; NEW="$NEW ${s}_p$k"; done; done
link $D/out/w$W/drill22 drill22
NEW="$NEW drill22 msol16o_gsm msol16o_sol b18_lcb code_he code15_comp"
python3 - $NEW > /opt/t18/sizes_v5.json <<'PY'
import glob, json, os, sys
print(json.dumps({d: sum(os.path.getsize(f) for f in glob.glob(f'/opt/data17/reels65/{d}/*.u16')) // 2 for d in sys.argv[1:]}))
PY
python3 /opt/data22/code/mix_v5.py mix7b65_v4.env mix7b65_v5.env $ST /opt/t18/sizes_v5.json | head -1 || { echo "REFUSED: mix_v5.py failed"; exit 1; }
. ./mix7b65_v5.env; miss=0; for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls $T/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING DOMAIN $d"; miss=1; }; done; [ $miss = 0 ] || exit 1
python3 -c "
import sys; a=dict(x.split('=') for x in sys.argv[1].split(',')); print('stable domains', len(a), 'sum %.6f' % sum(map(float, a.values())), 'min share %.2e' % min(map(float, a.values())))" "$KF_MIX"
sed -e "s#mix7b65_v4.env#mix7b65_v5.env#g" -e 's/KF_OUTER_OVERLAP=12 /KF_OUTER_OVERLAP=24 /' \
    -e "2s/.*/# From step $ST: data mix v5 (mix_v5.py: more option orders of the lettered format sets, MMLU-Pro-layout ten-option sets, drill22, more passes over verified solutions and formats) and landing delay of the sync 24 steps (was 12). Outer momentum 0.5, matrix LR 1.8e-3 at 16500 linear to 6e-4 at 76800: unchanged./" runs17/run18_v7.sh > runs17/run18_v8.sh
bash -n runs17/run18_v8.sh && [ "$(grep -c 'KF_OUTER_EVERY=50 KF_OUTER_OVERLAP=24 KF_LR=1.8e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=16500 KF_ANNEAL_TO=6e-4 KF_MIX_ENV=$R/mix7b65_v5.env' runs17/run18_v8.sh)" = 1 ] && [ "$(grep -c 'KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5' runs17/run18_v8.sh)" = 1 ] || { echo "REFUSED: run18_v8.sh is not as expected"; exit 1; }
echo "$(md5sum mix7b65_v5.env runs17/run18_v8.sh | cut -c1-10 | tr '\n' ' ') STAGE_MIX5_DONE worker $W start $ST"
