#!/bin/bash
# every 2 h: per data group global dedup (all signed shards), then one new reels chunk per domain with the newly available shards.
cd /opt/fd1t; source code/env.sh; CORES=${CORES:-178-181}
while [ ! -f logs/reels_loop.stop ]; do
  for G in en_web zh code math en_ref; do [ -n "$(ls dedup/sig/${G}__* 2>/dev/null | head -1)" ] && CORES=$CORES bash code/dedup_group.sh $G >> logs/dedup_$G.log 2>&1; done
  for D in nemohq dclm fwedu4 web_misc wiki sci ref_long se math_web math_syn code code_syn zh zh_ref synth_misc; do
    n=$(ls -d reels_s1/${D}_c* 2>/dev/null | wc -l); chunk=$(printf "%s_c%03d" $D $n)
    nice -n 19 taskset -c $CORES $PY code/build_reels.py --domain $D --chunk $chunk --procs 4 >> logs/reels_$D.log 2>&1
    [ -f reels_s1/$chunk/CHUNK.json ] && [ "$(python3 -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))")" = "0" ] && rm -rf reels_s1/$chunk
  done
  $PY code/make_mix.py reels_s1 --planned-B 40 > reels_s1/MIX_s1.txt 2> logs/make_mix.log
  sleep 7200
done
