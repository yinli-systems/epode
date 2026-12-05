#!/bin/bash
# run_all_fast.sh v2 (peer-eval pod; 2026-12-05,
# fit-first scheduler. Every model runs run_one.sh (FastVLLM lm-eval groups:
# standard 9 + 13 extras, then bpb_vllm.py) in a memory share of the B300; any model whose share fits the free budget starts next
# (a big model no longer blocks the small ones behind it), at most MAXP at once, one start-up at a time (concurrent vLLM memory
# profiling broke a start). A model is relaunched until all 22 group files and bpb.json exist (finished parts are skipped), at most
# MAXTRY launches. Queue log: logs/run_all.log.
MAXP=${MAXP:-5}; BUDGET=${BUDGET:-94}; MAXTRY=${MAXTRY:-3}; L=/opt/peer_eval/logs/run_all.log; S=/opt/peer_eval/run_share; R=/opt/peer_eval/results
Q="deepseek-ai__DeepSeek-V2-Lite moonshotai__Moonlight-16B-A3B Qwen__Qwen1.5-MoE-A2.7B deepseek-ai__deepseek-moe-16b-base inclusionAI__Ling-lite-base-1.5 Qwen__Qwen3-30B-A3B-Base inclusionAI__Ling-mini-base-2.0 AIDC-AI__Marco-Mini-Base kakaocorp__kanana-1.5-15.7b-a3b-base baidu__ERNIE-4.5-21B-A3B-Base-PT xverse__XVERSE-MoE-A4.2B inclusionAI__Ling-lite-base openbmb__MiniCPM-MoE-8x2B arcee-ai__Trinity-Mini-Base allenai__OLMoE-1B-7B-0924 jetmoe__jetmoe-8b"
NGROUPS=23   # 12-05: + ueval0
say(){ echo "$(date -u +%T) $*" >> $L; }
share(){ case $1 in *Qwen3-30B*) echo 30;; *XVERSE*|*Trinity*) echo 27;; *ERNIE*) echo 23;; *OLMoE*|*jetmoe*) echo 10;; *) echo 18;; esac; }
used(){ local s=0 f; for f in $S/*; do [ -e "$f" ] && s=$((s + $(cat $f))); done; echo $s; }
complete(){ [ $(ls $R/$1/*.json 2>/dev/null | grep -v bpb.json | wc -l) -ge $NGROUPS ] && [ -s $R/$1/bpb.json ]; }
mkdir -p $S; declare -A TRIES
say "start FIT-FIRST scheduler: max $MAXP models, budget $BUDGET%, running now: $(ls $S | tr '\n' ' ')"
while :; do
  pending=0; started=0
  # least-finished models first (new models get their core groups before older models get extras)
  ORDER=$(for m in $Q; do echo "$(ls $R/$m/*.json 2>/dev/null | grep -v bpb.json | wc -l) $m"; done | sort -n -s -k1,1 | cut -d" " -f2)
  for m in $ORDER; do
    complete $m && continue
    [ "${TRIES[$m]:-0}" -ge $MAXTRY ] && continue
    pending=1
    [ -e $S/$m ] && continue
    u=$(share $m)
    { [ $(ls $S | wc -l) -ge $MAXP ] || [ $(( $(used) + u )) -gt $BUDGET ]; } && continue
    TRIES[$m]=$(( ${TRIES[$m]:-0} + 1 )); echo $u > $S/$m
    say "launch $m (share 0.$u, try ${TRIES[$m]}, running: $(ls $S | tr '\n' ' '))"
    log=/opt/peer_eval/logs/run_$m.log; echo "===== FAST run $(date -u +%T)" >> $log
    (FASTLL=1 GPU_UTIL=0.$u bash /opt/peer_eval/run_one.sh peer_$m /opt/peer_eval/models/$m $R/$m all >> $log 2>&1
     echo "$(date -u +%T) end $m rc=$? groups $(ls $R/$m/*.json 2>/dev/null | grep -v bpb.json | wc -l)/$NGROUPS bpb $([ -s $R/$m/bpb.json ] && echo yes || echo no) failed lines $(grep -c GROUP_FAILED $log)" >> $L
     rm -f $S/$m) &
    n0=$(grep -c "^LOADED" $log)
    for i in $(seq 1 120); do [ $(grep -c "^LOADED" $log) -gt $n0 ] && break; [ -e $S/$m ] || break; sleep 3; done
    started=1; break
  done
  [ $pending = 0 ] && [ -z "$(ls $S)" ] && break
  [ $started = 0 ] && sleep 5
done
wait; say "RUN_ALL_DONE"
