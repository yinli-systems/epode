#!/bin/bash
# Replaces this pod's running relay with the current relay18.py; the trainer is not touched (it only reads and writes
# local files). The rounds the old relay already uploaded are taken from its log and handed to the new one, so no
# object in the store is written twice. Starts the relay watchdog (relay_keep18.sh) if it is not running.
# usage: relay_swap18.sh <worker>
R=/opt/keyframe-v12-20261106; cd $R; W=$1; ROOT=${KF18_ROOT:-/opt/outer18}; STORE=${KF18_STORE:-/workspace/keyframe_v12_20261106/outer18}
# Process names: helpers run as "剪辑小模型": interpreter links /usr/local/bin/剪辑小模型 and
# <venv>/bin/剪辑小模型, scripts through /opt/剪辑小模型 (a link to this directory); falls back to the plain names.
N=/opt/剪辑小模型; [ -d $N ] || N=$R; PYN=/usr/local/bin/剪辑小模型; [ -x $PYN ] || PYN=python3
python3 - "$ROOT" "$W" <<'PY'
import json, sys
root, w = sys.argv[1], sys.argv[2]; up = set()
try:
    up = {(n, int(r)) for n, r in json.load(open(f'{root}/.relay_state_w{w}.json'))['up']}
except Exception:
    pass
for l in open('logs/relay18.log'):
    if '"event": "up"' in l:
        e = json.loads(l); up.add((e['nonce'], int(e['round'])))
json.dump(dict(up=[list(x) for x in sorted(up)][-40:]), open(f'{root}/.relay_state_w{w}.json', 'w'))
print('RELAY_SWAP rounds already in the store:', sorted(up)[-4:])
PY
pkill -f "[r]elay18.py --root $ROOT "; for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -f "[r]elay18.py --root $ROOT " >/dev/null || break; sleep 1; done
pgrep -f "[r]elay18.py --root $ROOT " >/dev/null && { pkill -9 -f "[r]elay18.py --root $ROOT "; sleep 1; }
nohup nice -n 15 $PYN $N/relay18.py --root $ROOT --store $STORE --me $W --run $R/runs7b/main >> logs/relay18.log 2>&1 < /dev/null &
pgrep -f "[r]elay_keep18.sh $W" >/dev/null || { nohup setsid bash $N/runs17/relay_keep18.sh $W > /dev/null 2>&1 < /dev/null & }
sleep 3; echo "RELAY_SWAP_DONE $(date -u +%T) relay pid $(pgrep -f "[r]elay18.py --root $ROOT " | head -1) keeper $(pgrep -f "[r]elay_keep18.sh $W" | head -1)"; tail -n 2 logs/relay18.log | cut -c1-200
