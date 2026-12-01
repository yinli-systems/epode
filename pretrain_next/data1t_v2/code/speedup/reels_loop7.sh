#!/bin/bash
# reels loop v7 (speedup agent 2026-12-01 ~14:50, main-approved takeover of loop6) = reels_loop6.sh + per-domain --max-shards for the FIRST
# en_web round only (FIRST_CAP, default nemohq=140 fwedu4=250 dclm=3000 shards ~= 12B tok each from measured tokens/shard: nemohq 87M,
# fwedu4 49M), so the first en_web CHUNK.json lands in ~40-60 min; afterwards uncapped as in v6. en_web first, RP 20.
# dedup_group.sh now runs with --par-cols 8 (identical keep/cluster, ~17x faster). Stop: touch logs/reels_loop7.stop
cd /opt/fd1t; source code/env.sh; CORES=${CORES:-214-235}; RP=${RP:-20}
FIRST_CAP=${FIRST_CAP:-"nemohq=140 fwedu4=250 dclm=3000"}; declare -A CAP; for kv in $FIRST_CAP; do CAP[${kv%=*}]=${kv#*=}; done
L=logs/reels_switch_v6.log
while pgrep -f "code/build_reels.py" > /dev/null; do sleep 20; done
declare -A DOMS=( [en_web]="nemohq dclm fwedu4 web_misc web_syn" [en_ref]="wiki sci ref_long se bench_train" [zh]="zh zh_ref zh_syn" [code]="code code_syn code_src" [math]="math_web math_syn synth_misc" [chat]="chat" [synth]="synth_v ifcons" )
round=0
while [ ! -f logs/reels_loop7.stop ]; do
  round=$((round+1))
  for G in en_web zh code math en_ref chat synth; do
    newest_sig=$(ls -t dedup/sig/${G}__* 2>/dev/null | head -1); [ -z "$newest_sig" ] && continue
    man=dedup_g/$G/DEDUP_MANIFEST.json
    if [ ! -f $man ] || { [ $newest_sig -nt $man ] && [ -n "$(find $man -mmin +180)" ]; }; then CORES=$CORES bash code/dedup_group.sh $G >> logs/dedup_$G.log 2>&1; fi
    for D in ${DOMS[$G]}; do
      [ -f logs/reels_loop7.stop ] && break 3
      n=$(ls -d reels_s1/${D}_c* 2>/dev/null | wc -l); chunk=$(printf "%s_c%03d" $D $n)
      MS=""; [ $round = 1 ] && [ $G = en_web ] && [ -n "${CAP[$D]}" ] && MS="--max-shards ${CAP[$D]}"
      echo "$(date -u +%T) loop7 round $round build $chunk $MS" >> $L
      nice -n 5 taskset -c $CORES $PY code/build_reels.py --domain $D --chunk $chunk --procs $RP $MS >> logs/reels_$D.log 2>&1
      t=$($PY -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))" 2>/dev/null || echo 0)
      echo "$(date -u +%T) loop7 done $chunk tokens $t" >> $L
      [ "$t" = "0" ] && rm -rf reels_s1/$chunk
    done
    $PY code/make_mix.py reels_s1 --planned-B 40 > reels_s1/MIX_s1.txt 2> logs/make_mix.log
  done
  sleep 120
done
echo "$(date -u +%T) loop7 stopped" >> $L
