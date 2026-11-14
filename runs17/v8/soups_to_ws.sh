#!/bin/bash
# Eval pod, 2026-11-15: copy the weight averages v_a (best), v_b and v_eq3 to the shared volume,
# /workspace/kf_eval28/soups/ (new folder that no other job reads). Per file: copy, read back and compare md5, then write
# <name>.f16.pt.md5 (the marker that the file is complete) and a recipe line in soups/recipes.jsonl. Nothing is deleted.
# soup6_21500_26000.f16.pt is already at /workspace/kf_eval28/. Log /opt/t18/soup2728/soups_to_ws.log
S=/opt/t18/soup2728; W=/workspace/kf_eval28/soups; mkdir -p $W; L=$S/soups_to_ws.log
say() { echo "$(date -u +%T) WS $*" >> $L; }
declare -A RC=([v_a]="soup6_21500_26000 1/3, avg_27000..avg_30000 1/6 each" [v_b]="soup6_21500_26000 and avg_27000..avg_30000, 1/5 each" \
               [v_eq3]="soup6_21500_26000, avg_27000, avg_28000, 1/3 each")
for n in v_a v_b v_eq3; do
  [ -e $W/$n.f16.pt.md5 ] && { say "$n already there"; continue; }
  m=$(md5sum < $S/$n.f16.pt | cut -c1-32); say "$n local md5 $m, copying"
  cp $S/$n.f16.pt $W/$n.f16.pt || { say "$n copy FAILED"; continue; }
  sleep 30; r=$(md5sum < $W/$n.f16.pt | cut -c1-32)
  [ "$r" = "$m" ] || { say "$n MD5 MISMATCH after copy ($r)"; continue; }
  echo $m > $W/$n.f16.pt.md5
  echo "{\"name\": \"$n\", \"file\": \"$n.f16.pt\", \"md5\": \"$m\", \"bytes\": $(stat -c %s $S/$n.f16.pt), \"recipe\": \"${RC[$n]}\", \"dtype\": \"fp16\"}" >> $W/recipes.jsonl
  say "$n copied and verified"
done
say WS_DONE
