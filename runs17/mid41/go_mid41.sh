#!/bin/bash
# Starts mid41 as soon as (1) the mid40 eval is done (or mid40 gave up), (2) the five data41 sets are built and
# (3) mix_mid41.py reports MIX_OK; then arms the periodic eval (steps 15000 / 21000 / 27000). Log /opt/t18/go_mid41.log.
R=/opt/keyframe-v12-20261106; cd $R; L=/opt/t18/go_mid41.log; say() { echo "$(date -u +%FT%T) GO41 $*" >> $L; }
say "waiting for the mid40 eval and the data41 builds"
until grep -q "MID40_EVAL_DONE\|mid40 supervisor gave up" /opt/t18ev/stable3_eval/run.log; do sleep 120; done
for s in cosmo41 tgsm41 tulum41 metam41 mc2m41; do
  until grep -q "BUILD41_DONE $s" /opt/data41/build41_$s.log 2>/dev/null || grep -q "Traceback\|SystemExit" /opt/data41/build41_$s.log 2>/dev/null || grep -q CHAIN41_FAIL /opt/data41/chain41.log 2>/dev/null; do sleep 120; done
  grep -q "BUILD41_DONE $s" /opt/data41/build41_$s.log || { say "STOP: build $s failed"; exit 1; }
done
pgrep -f "python train_text13.py" >/dev/null && { say "STOP: a trainer is running"; exit 1; }
python3 runs17/mid41/mix_mid41.py ${MID41_D:-19000} 1048576 runs7b/mid41cfg > /opt/t18/mix_mid41.out 2>&1
grep -q MIX_OK /opt/t18/mix_mid41.out || { say "STOP: mix failed: $(tail -n 3 /opt/t18/mix_mid41.out | tr '\n' ' ')"; exit 1; }
say "mix ok ($(md5sum runs7b/mid41cfg/mix_mid41.env | cut -c1-8)); speed A/B bf16 vs FP8 experts"
if [ -s /opt/t18/speed40.json ]; then SJ=/opt/t18/speed40.json; say "reusing the speed A/B of mid40 ($(tr -d '\n ' < $SJ | cut -c1-300))"
else bash runs17/mid41/speedtest41.sh >> /opt/t18/speed41.out 2>&1; SJ=/opt/t18/speed41.json; fi
USE=$(python3 -c "import json;print(json.load(open('$SJ')).get('use',''))" 2>/dev/null); [ -n "$USE" ] && export $USE
say "starting mid41 (speed settings: '${USE:-bf16 as before}')"
(ulimit -n 524288; nohup setsid bash runs17/mid41/run_mid41.sh > /dev/null 2>&1 < /dev/null &)
sleep 30
(nohup setsid bash runs17/mid41/auto_eval_mid41.sh 15000 6000 >> /opt/t18ev/stable3_eval/auto_eval_mid41.out 2>&1 < /dev/null &)
say "GO41_STARTED"
