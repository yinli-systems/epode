#!/bin/bash
# Operator side of the switch to the decay phase v10d (2026-11-15): after both pods stopped at step STEP (stopat_v13.sh),
# start N then M on run18_v13.sh when both pods are staged identically (/opt/t18/stage_v10/STAGED_OK equal, same env md5),
# otherwise on run18_v12.sh (stable mix v9) so that training never waits. Before a start every eval process on that pod
# is stopped (gpu_busy lesson). env: N_HOST N_PORT M_HOST M_PORT STEP
STEP=${STEP:?}; R=/opt/keyframe-v12-20261106
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NS="ssh $O -p $N_PORT root@$N_HOST"; MS="ssh $O -p $M_PORT root@$M_HOST"
say() { echo "== $(date -u +%T) $*"; }
say "waiting for both pods to stop after step $STEP"
until $NS 'grep -q STOPPED /opt/t18/stopat_v13.log' 2>/dev/null < /dev/null && $MS 'grep -q STOPPED /opt/t18/stopat_v13.log' 2>/dev/null < /dev/null; do sleep 15; done
say "both stopped. N: $($NS 'tail -1 /opt/t18/stopat_v13.log' < /dev/null) | M: $($MS 'tail -1 /opt/t18/stopat_v13.log' < /dev/null)"
a=$($NS "cd $R && [ -s runs17/run18_v13.sh ] && cat /opt/t18/stage_v10/STAGED_OK" < /dev/null)
b=$($MS "cd $R && [ -s runs17/run18_v13.sh ] && cat /opt/t18/stage_v10/STAGED_OK" < /dev/null)
if [ -n "$a" ] && [ "$a" = "$b" ] && [ "$(echo $a | cut -d' ' -f1)" = "$STEP" ]; then V=13; START="bash /opt/t18/stage_v10/start_v13.sh"; say "both pods staged for the decay phase ($a)"
else V=12; START="bash /opt/t18/stage_v9/start_v12.sh"; say "DECAY NOT STAGED IDENTICALLY (N '$a', M '$b'): resuming the stable phase on mix v9 (run18_v12.sh)"; fi
noeval() { $1 'for p in $(ps -eo pid,args | grep "[f]ulleval7b.py\|[e]val18.py" | awk "{print \$1}"); do kill $p; done; sleep 3; echo "evals left $(ps -eo args | grep -c "[f]ulleval7b.py\|[e]val18.py"), GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"' < /dev/null; }
say "N: $(noeval "$NS") | M: $(noeval "$MS")"
age() { $NS "python3 -c \"import json,time; print(int(time.time()-json.load(open('/opt/outer18/hb_w$1.json'))['time']))\"" 2>/dev/null < /dev/null; }
while :; do a=$(age 1); b=$(age 0); [ -n "$a" ] && [ -n "$b" ] && [ "$a" -gt 450 ] && [ "$b" -gt 450 ] && break; sleep 15; done
say "heartbeats stale ($b s, $a s): start N on run18_v$V"; $NS "$START 0" < /dev/null | tail -3
ok=0; for i in $(seq 160); do x=$(age 0); [ -n "$x" ] && [ "$x" -lt 60 ] && { ok=1; break; }; sleep 15; done
[ "$ok" = 1 ] || { echo "N does not beat after 40 min: M not started"; echo GO_V15_FAILED; exit 1; }
say "N beats; M: $(noeval "$MS"); start M on run18_v$V"; T0=$(date +%s); $MS "$START 1" < /dev/null | tail -3
for i in $(seq 60); do m=$($MS "tail -300 $R/runs7b/main/log.jsonl | grep '\"loss\"' | grep -v event | python3 -c 'import sys, json; r = [json.loads(l) for l in sys.stdin if l.strip()]; r = [x for x in r if x[\"time\"] > $T0]; print(r[-1][\"step\"] if r else \"\")'" 2>/dev/null < /dev/null); [ -n "$m" ] && [ "$m" -gt "$STEP" ] && break; sleep 30; done
say "M trains at step ${m:-?}"
for S in "$NS" "$MS"; do echo "settings: $($S "p=\$(pgrep -f '[t]rain_text13.py --' | head -1); [ -n \"\$p\" ] || { echo NO TRAINER; exit; }; tr '\0' '\n' < /proc/\$p/environ | grep -E 'KF_MIX_ENV|KF_LR=|KF_STEPS|KF_DECAY_STEPS|KF_STOP|KF_ANNEAL_TO' | tr '\n' ' '; tr '\0' ' ' < /proc/\$p/cmdline | grep -o -- '--steps [0-9]* \|--decay-steps [0-9]* \|--anneal-to [0-9.e-]* \|--stop-step [0-9]*' | tr '\n' ' '; tail -200 $R/runs7b/main/log.jsonl | grep '\"lr\"' | grep -v event | tail -1 | grep -o '\"step\": [0-9]*\|\"lr\": [0-9.e-]*' | tr '\n' ' '" < /dev/null)"; done
echo "GO_V15_DONE run18_v$V"
