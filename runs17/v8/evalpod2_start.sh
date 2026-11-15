#!/bin/bash
# New eval pod, 2026-11-15: after setup_evalpod2.sh (SETUP2_DONE)
#  1. positive control: the eight avg8 tasks on the 31,000 two-worker mean, which the old pod scored 67.12
#     (hellaswag 64.89, arc_c 46.76, arc_e 75.80, piqa 76.39, wino 64.17, boolq 69.17, obqa 43.0, sciq 96.8); every task must
#     match within 0.5, otherwise the pod is not used for scores (CONTROL_FAIL, nothing else starts)
#  2. evalpod_avg8.sh from 32,000 on (the same scorer as the old pod; it waits for each new mean on /workspace)
# log: /opt/t18/evalpod2.log
O=/opt/t18; R=/opt/keyframe-v12-20261106; L=$O/evalpod2.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) EP2 $*" >> $L; }
until grep -q SETUP2_DONE /opt/setup2.log 2>/dev/null; do sleep 30; done; say "setup done"
cd $R || exit 1
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
C=$O/ctl31; mkdir -p $C $O/xw23
f=$O/xw23/avg_31000.f16.pt; m=$(cat /workspace/kf_eval28/avg8q/avg_31000.f16.pt.md5)
[ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "$m" ] || { cp /workspace/kf_eval28/avg8q/avg_31000.f16.pt $f.part && mv $f.part $f; }
[ "$(md5sum < $f | cut -c1-32)" = "$m" ] || { say "31000 md5 mismatch"; exit 1; }
[ -s $C/avg8/summary.json ] || $PY runs17/fulleval7b.py --ckpt $f --out $C/avg8 --mem-frac 0.8 --specs "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16" > $C/avg8.log 2>&1
res=$(python3 - $C/avg8/summary.json <<'PY'
import json, sys
r = {}; [r.update(v) for v in json.load(open(sys.argv[1])).values()]
ref = dict(hellaswag=64.89, arc_challenge=46.76, arc_easy=75.80, piqa=76.39, winogrande=64.17, boolq=69.17, openbookqa=43.0, sciq=96.8)
pick = lambda t: r[t].get('acc_norm,none', r[t]['acc,none']) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
d = {t: round(100 * pick(t) - v, 2) for t, v in ref.items()}
print(('CONTROL_OK' if all(abs(x) <= 0.5 for x in d.values()) else 'CONTROL_FAIL'), 'avg8', round(sum(100 * pick(t) for t in ref) / 8, 2), 'diff', json.dumps(d))
PY
)
say "$res"; case "$res" in CONTROL_OK*) ;; *) exit 1;; esac
rm -f $f
cd /opt/t18 && nohup setsid bash /opt/t18/evalpod_avg8.sh 32000 71000 >> /opt/t18/evalq.log 2>&1 < /dev/null &
say "evalpod_avg8.sh started for 32000.. (pid $!)"
