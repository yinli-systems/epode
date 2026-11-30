#!/bin/bash
# per data group: (re)cluster only if new signatures arrived since the last cluster, then immediately build one new reels chunk for each
# domain of that group; then make_mix. Loops every 30 min. Cores $CORES, nice 19.
cd /opt/fd1t; source code/env.sh; CORES=${CORES:-178-181}
declare -A DOMS=( [en_web]="nemohq dclm fwedu4 web_misc" [en_ref]="wiki sci ref_long se" [zh]="zh zh_ref" [code]="code code_syn" [math]="math_web math_syn synth_misc" )
while [ ! -f logs/reels_loop.stop ]; do
  for G in en_web zh code en_ref math; do
    newest_sig=$(ls -t dedup/sig/${G}__* 2>/dev/null | head -1); [ -z "$newest_sig" ] && continue
    man=dedup_g/$G/DEDUP_MANIFEST.json
    if [ ! -f $man ] || [ $newest_sig -nt $man ]; then CORES=$CORES bash code/dedup_group.sh $G >> logs/dedup_$G.log 2>&1; fi
    for D in ${DOMS[$G]}; do
      n=$(ls -d reels_s1/${D}_c* 2>/dev/null | wc -l); chunk=$(printf "%s_c%03d" $D $n)
      nice -n 19 taskset -c $CORES $PY code/build_reels.py --domain $D --chunk $chunk --procs 4 >> logs/reels_$D.log 2>&1
      t=$($PY -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))" 2>/dev/null || echo 0)
      [ "$t" = "0" ] && rm -rf reels_s1/$chunk
    done
    $PY code/make_mix.py reels_s1 --planned-B 40 > reels_s1/MIX_s1.txt 2> logs/make_mix.log
  done
  sleep 1800
done
