#!/bin/bash
# RTX PRO 6000 eval pod (2026-11-21): the lm-eval rows left over from the stopped B300 pod (runs17/mid41/next_evalpod_todo.md).
# Copies each model from /workspace (md5 against the stored .md5) in the background, one ahead of the scorer, then scores it
# with eval41_score.sh in SHARED mode (two queues at a time: 96 GB). a14000 only needs its gen queue: its avg8 / mmlu / pro
# summaries from the B300 pod are put back first, so eval41_score.sh skips them.
C=/opt/ev41/ckpt; L=/opt/ev41/run.log; S=/workspace/kf_eval28/soups; E=/workspace/kf_eval41; mkdir -p $C
say() { echo "$(date -u +%T) EV41 $*" >> $L; }
SRC=(m41s14000:$S/mid41_m41s14000.f16.pt m41a15000:$E/m41a15000.f16.pt m41s15000:$E/m41s15000.f16.pt x15m:$S/mid41_x15m.f16.pt x15a:$S/mid41_x15a.f16.pt m41a14000:$S/mid41_m41a14000.f16.pt)
( for e in "${SRC[@]}"; do n=${e%%:*}; s=${e#*:}; d=$C/$n.f16.pt
    [ -s $d.md5 ] && continue
    cp $s $d.part && mv $d.part $d && g=$(md5sum $d | cut -c1-32) && [ "$g" = "$(cut -c1-32 $s.md5)" ] && echo $g > $d.md5 && say "copied $n ${g:0:12}" || { say "COPY/MD5 FAIL $n"; rm -f $d; }
  done ) &
for e in "${SRC[@]}"; do n=${e%%:*}
  for i in $(seq 240); do [ -s $C/$n.f16.pt.md5 ] && break; grep -q "FAIL $n" $L && break; sleep 15; done
  [ -s $C/$n.f16.pt.md5 ] || { say "skip $n (no verified copy)"; continue; }
  SHARED=1 bash /opt/keyframe-v12-20261106/runs17/mid41/eval41_score.sh $n $C/$n.f16.pt
done
wait; say QUEUE_PRO6000_DONE
