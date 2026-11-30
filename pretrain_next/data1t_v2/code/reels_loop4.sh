#!/bin/bash
# reels loop v4 ( 2026-11-30 15:50): like reels_loop3 (+chat, +synth groups) but build_reels --procs $RP (default 12)
# and a 2-minute pause between rounds. Waits until no build_reels.py is running (a chunk of loop3 may still be finishing) so two
# builders never take the same shards. Stop: touch logs/reels_loop4.stop
cd /opt/fd1t; source code/env.sh; CORES=${CORES:-214-235}; RP=${RP:-12}
while pgrep -f "code/build_reels.py" > /dev/null; do sleep 20; done
declare -A DOMS=( [en_web]="nemohq dclm fwedu4 web_misc" [en_ref]="wiki sci ref_long se bench_train" [zh]="zh zh_ref" [code]="code code_syn" [math]="math_web math_syn synth_misc" [chat]="chat" [synth]="synth_v" )
while [ ! -f logs/reels_loop4.stop ]; do
  for G in en_web zh code math chat synth en_ref; do
    newest_sig=$(ls -t dedup/sig/${G}__* 2>/dev/null | head -1); [ -z "$newest_sig" ] && continue
    man=dedup_g/$G/DEDUP_MANIFEST.json
    if [ ! -f $man ] || [ $newest_sig -nt $man ]; then CORES=$CORES bash code/dedup_group.sh $G >> logs/dedup_$G.log 2>&1; fi
    for D in ${DOMS[$G]}; do
      [ -f logs/reels_loop4.stop ] && break 3
      n=$(ls -d reels_s1/${D}_c* 2>/dev/null | wc -l); chunk=$(printf "%s_c%03d" $D $n)
      nice -n 15 taskset -c $CORES $PY code/build_reels.py --domain $D --chunk $chunk --procs $RP >> logs/reels_$D.log 2>&1
      t=$($PY -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))" 2>/dev/null || echo 0)
      [ "$t" = "0" ] && rm -rf reels_s1/$chunk
    done
    $PY code/make_mix.py reels_s1 --planned-B 40 > reels_s1/MIX_s1.txt 2> logs/make_mix.log
  done
  sleep 120
done
