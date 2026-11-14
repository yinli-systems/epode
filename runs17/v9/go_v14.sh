#!/bin/bash
# Operator side of the data mix v9 switch: after both pods stopped at step STEP
# (stopat_v12.sh), no pause eval (the eval pod scores the 1000-step means); start N then M on run18_v12.sh when both pods
# are staged with the same mix7b65_v9.env (/opt/t18/stage_v9/STAGED_OK), otherwise on run18_v11.sh (mix v8) so that
# training never waits. Before a start every eval process on that pod is stopped (gpu_busy lesson).
# env: N_HOST N_PORT M_HOST M_PORT [STEP=31000]
STEP=${STEP:-30000}; R=/opt/keyframe-v12-20261106
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NH=$N_HOST; NP=$N_PORT; MH=$M_HOST; MP=$M_PORT
NS="ssh $O -p $NP root@$NH"; MS="ssh $O -p $MP root@$MH"
say() { echo "== $(date -u +%T) $*"; }
say "waiting for both pods to stop after step $STEP"
until $NS 'grep -q STOPPED /opt/t18/stopat_v12.log' 2>/dev/null < /dev/null && $MS 'grep -q STOPPED /opt/t18/stopat_v12.log' 2>/dev/null < /dev/null; do sleep 20; done
say "both stopped. N: $($NS 'tail -1 /opt/t18/stopat_v12.log' < /dev/null) | M: $($MS 'tail -1 /opt/t18/stopat_v12.log' < /dev/null)"
# Pod M (the attaching worker) moves runs7b/main/ into a pre_attach snapshot when it restarts, and its checkpoint keeper
# only backs up and prunes main/. At a 5,000-step milestone, wait (at most 45 min) until the keeper has backed up the
# milestone (.bk_ok) and pruned main/ to its newest 3 checkpoints, so the old checkpoints do not stay on M's disk.
if [ $((STEP % 5000)) = 0 ]; then
  for i in $(seq 135); do x=$($MS "cd $R/runs7b/main && [ -e step_$(printf %07d $STEP).pt.bk_ok ] && ls | grep -c '^step_.*\.pt\$'" 2>/dev/null < /dev/null); [ -n "$x" ] && [ "$x" -le 3 ] && break; sleep 20; done
  say "M keeper before restart: milestone $STEP backed up: $([ -n "$x" ] && echo yes || echo NO); checkpoints left in main: ${x:-?}"
fi
a=$($NS "cd $R && [ -s runs17/run18_v12.sh ] && [ -e /opt/t18/stage_v9/STAGED_OK ] && md5sum mix7b65_v9.env | cut -c1-32" < /dev/null)
b=$($MS "cd $R && [ -s runs17/run18_v12.sh ] && [ -e /opt/t18/stage_v9/STAGED_OK ] && md5sum mix7b65_v9.env | cut -c1-32" < /dev/null)
if [ -n "$a" ] && [ "$a" = "$b" ]; then V=12; START="bash /opt/t18/stage_v9/start_v12.sh"; say "both pods staged for mix v9 (env md5 $a)"
else V=11; START="bash /opt/t18/stage_v8/start_v11.sh"; say "MIX V9 NOT STAGED ON BOTH PODS (N '$a', M '$b'): resuming on mix v8 (run18_v11.sh)"; fi
noeval() { $1 'for p in $(ps -eo pid,args | grep "[f]ulleval7b.py\|[e]val18.py" | awk "{print \$1}"); do kill $p; done; sleep 3; echo "evals left $(ps -eo args | grep -c "[f]ulleval7b.py\|[e]val18.py"), GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"' < /dev/null; }
say "N: $(noeval "$NS") | M: $(noeval "$MS")"
age() { $NS "python3 -c \"import json,time; print(int(time.time()-json.load(open('/opt/outer18/hb_w$1.json'))['time']))\"" 2>/dev/null < /dev/null; }
while :; do a=$(age 1); b=$(age 0); [ -n "$a" ] && [ -n "$b" ] && [ "$a" -gt 450 ] && [ "$b" -gt 450 ] && break; sleep 20; done
say "heartbeats stale ($b s, $a s): start N on run18_v$V"; $NS "$START 0" < /dev/null | tail -2
ok=0; for i in $(seq 160); do x=$(age 0); [ -n "$x" ] && [ "$x" -lt 60 ] && { ok=1; break; }; sleep 15; done
[ "$ok" = 1 ] || { echo "N does not beat after 40 min: M not started"; echo GO_V14_FAILED; exit 1; }
say "N beats; M: $(noeval "$MS"); start M on run18_v$V"; T0=$(date +%s); $MS "$START 1" < /dev/null | tail -2
# a training row written after M's start (rows from before the stop are past STEP too)
for i in $(seq 60); do m=$($MS "tail -300 $R/runs7b/main/log.jsonl | grep '\"loss\"' | grep -v event | python3 -c 'import sys, json; r = [json.loads(l) for l in sys.stdin if l.strip()]; r = [x for x in r if x[\"time\"] > $T0]; print(r[-1][\"step\"] if r else \"\")'" 2>/dev/null < /dev/null); [ -n "$m" ] && [ "$m" -gt "$STEP" ] && break; sleep 30; done
say "M trains at step ${m:-?}"
for S in "$NS" "$MS"; do echo "settings: $($S "p=\$(pgrep -f '[t]rain_text13.py --' | head -1); [ -n \"\$p\" ] || { echo NO TRAINER; exit; }; tr '\0' '\n' < /proc/\$p/environ | grep -E 'KF_MIX_ENV|KF_LR=|KF_STEPS' | tr '\n' ' '" < /dev/null)"; done
echo "GO_V14_DONE run18_v$V"
