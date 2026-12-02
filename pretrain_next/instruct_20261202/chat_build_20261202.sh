#!/bin/bash
# 2026-12-02: pack the new instruction sources (clean/chat/instr_*) as soon as the post loop has decontaminated and signed them all,
# instead of waiting for lane B to reach the chat group after full zh / code / math rounds. Same steps lane B would run, under the same
# per-group lock: dedup_group chat, then build_reels --domain chat (next chunk number). Lane B finds nothing left to do for chat afterwards.
cd /opt/fd1t; source code/env.sh; L=logs/chat_build_20261202.log; say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q INSTRUCT_ALL_DONE logs/instruct_run.log && grep -q REDO_V2_DONE logs/instruct_run.log; do sleep 30; done
say "conversions done"
while :; do
  f=$(ls clean/chat/instr_*/*.fdone 2>/dev/null | wc -l)
  c=$(ls decon/text/chat/instr_*/*.cdone 2>/dev/null | wc -l)
  s=$(ls dedup/sig 2>/dev/null | grep -c "^chat__instr_")
  say "fdone $f decon $c sig $s"
  [ "$f" -gt 0 ] && [ "$c" -ge "$f" ] && [ "$s" -ge "$f" ] && break
  sleep 60
done
exec 9> dedup_g/chat.reels.lock; flock 9; say "lock held"
CORES=168-185 bash code/dedup_group.sh chat >> logs/dedup_chat.log 2>&1; say "dedup chat rc=$?"
n=$(ls -d reels_s1/chat_c* | wc -l); chunk=$(printf "chat_c%03d" $n)
say "build $chunk"
nice -n 5 $PY code/build_reels.py --domain chat --chunk $chunk --procs 16 >> logs/reels_chat.log 2>&1
t=$($PY -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))" 2>/dev/null || echo 0)
say "done $chunk tokens $t"
