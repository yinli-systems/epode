#!/bin/bash
cd /opt/fd1t
python3 code/fix_blockers/make_mix_1t.py reels_s1 --days-ahead 5 2>&1 | grep -E 'en_web' | head
echo "== en_web chunks (tokens, mtime)"
for d in reels_s1/nemohq_c0* reels_s1/dclm_c0* reels_s1/fwedu_c0* reels_s1/web_misc_c0*; do [ -f $d/CHUNK.json ] && python3 -c "import json,os,sys;j=json.load(open('$d/CHUNK.json'));print('$d',round(j.get('tokens',0)/1e9,2),'B',os.path.getmtime('$d/CHUNK.json'))"; done 2>/dev/null | sort -k4 -n | awk '{cmd="date -u -d @"int($4)" +%m-%d_%H:%M"; cmd|getline t; close(cmd); print $1,$2,$3,t}' | tail -14
echo "== laneA"; ls -t code/speedup/logs/ 2>/dev/null | head -3; tail -6 $(ls -t code/speedup/logs/*laneA* code/speedup/logs/*loop8* 2>/dev/null | head -1) 2>/dev/null
ps -eo pid,etime,args | grep build_reels | grep -v grep | grep -oE 'chunk [a-z_0-9]+' | sort | uniq -c
echo "== en_web filter backlog"
for s in nemotron_cc_hq nemohq dclm_hq2 dclm fineweb_edu; do n=$(ls norm/en_web/$s 2>/dev/null | wc -l); f=$(ls clean/en_web/$s/*.fdone 2>/dev/null | wc -l); g=$(ls dedup/sig/ 2>/dev/null | grep -c "en_web__$s"); echo "$s norm=$n filt=$f sig=$g"; done
ls clean/en_web/
