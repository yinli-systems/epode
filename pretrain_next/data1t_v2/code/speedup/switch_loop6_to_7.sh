#!/bin/bash
# speedup agent 2026-12-01 (main-approved): (1) md5-locked swap neardup_join.py -> par-cols version (default off) with backup;
# (2) stop reels_loop6: stop file + kill EXACTLY loop6 bash / its dedup_group bash / the cluster python (cmdlines verified first);
# (3) dedup_group.sh += --par-cols 8 (backup), run dedup_group.sh en_web once (frozen-used), check manifest; (4) start reels_loop7.
cd /opt/fd1t; L=logs/reels_switch_v6.log; log() { echo "$(date -u +%T) [speedup switch 6->7] $*" >> $L; }
P_LOOP=${P_LOOP:-2651579}; P_DG=${P_DG:-2651587}; P_PY=${P_PY:-2654039}
[ "$(md5sum code/pipeline/neardup_join.py | cut -c1-32)" = 1d5374db13df81d326578aa7999ccf5f ] || { log "ABORT neardup_join.py md5 changed"; exit 1; }
[ "$(md5sum code/dedup_group.sh | cut -c1-32)" = ca07ab42302f9716752672152cd9866d ] || { log "ABORT dedup_group.sh md5 changed"; exit 1; }
chk() { tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null | grep -q -- "$2"; }
chk $P_LOOP "code/reels_loop6.sh" && chk $P_DG "code/dedup_group.sh en_web" && chk $P_PY "neardup_join.py cluster --work dedup_g/en_web" || { log "ABORT pid/cmdline mismatch"; exit 1; }
cp -p code/pipeline/neardup_join.py code/pipeline/neardup_join.py.pre_parcols_20261201
cp code/pipeline/neardup_join_spd.py code/pipeline/neardup_join.py.tmp && mv code/pipeline/neardup_join.py.tmp code/pipeline/neardup_join.py
log "installed par-cols neardup_join.py md5 $(md5sum code/pipeline/neardup_join.py | cut -c1-32) (backup .pre_parcols_20261201)"
touch logs/reels_loop6.stop
kill $P_LOOP; sleep 1; kill $P_DG; sleep 1; kill $P_PY; sleep 3
for p in $P_LOOP $P_DG $P_PY; do ps -p $p > /dev/null && { log "pid $p still alive after TERM"; }; done
log "loop6 stopped (killed $P_LOOP $P_DG $P_PY), stop file set"
for i in $(seq 1 60); do pgrep -f "code/build_reels.py" > /dev/null || break; sleep 10; done
pgrep -f "code/build_reels.py" > /dev/null && { log "ABORT a build_reels is running"; exit 1; }
pgrep -f "neardup_join.py cluster --work dedup_g/en_web" > /dev/null && { log "ABORT another en_web cluster is running"; exit 1; }
cp -p code/dedup_group.sh code/dedup_group.sh.pre_parcols_20261201
sed -i 's#--frozen-used "reels_s1/_used/\*.txt"#--frozen-used "reels_s1/_used/*.txt" --par-cols 8#' code/dedup_group.sh
grep -q -- "--par-cols 8" code/dedup_group.sh || { log "ABORT sed on dedup_group.sh failed"; exit 1; }
log "dedup_group.sh += --par-cols 8 (backup .pre_parcols_20261201); running en_web dedup"
s0=$(date +%s); CORES=168-175 bash code/dedup_group.sh en_web >> logs/dedup_en_web.log 2>&1
log "en_web dedup done in $(( $(date +%s) - s0 ))s: $(tail -n 1 logs/dedup_en_web.log | cut -c1-200)"
source code/env.sh; $PY -c "import json;m=json.load(open('dedup_g/en_web/DEDUP_MANIFEST.json'));print('MANIFEST docs',m['docs'],'kept',m['kept'],'sources',len(m['sources']))" >> $L 2>&1
rm -f logs/reels_loop6.stop
RP=20 setsid nohup bash code/speedup/reels_loop7.sh > /dev/null 2>&1 < /dev/null &
sleep 2; log "loop7 started pid $(pgrep -f "bash code/speedup/reels_loop7.sh" | tr '\n' ' ')"
