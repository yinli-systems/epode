#!/bin/bash
# k_ck_eval.sh NAME (pod K, 2026-11-26): gate evaluation of /workspace/k1eval_1125/NAME.pt with the same harness as
# k_gate_eval2.sh (fast_mc avg8 / MMLU / MMLU-Pro, GSM8K 8-shot CoT, HumanEval) plus CMMLU / C-Eval 5-shot as in ev_base.sh.
# Low GPU memory: fast_mc budget 8192, fulleval capped at 10% (--mem-frac 0.10); waits for 40 GB free so
# it never pushes the other projects. Appends one 'KGATE NAME' line (with deltas vs x24q on this harness) to kfast2_gate.log.
N=$1; D=/opt/k1eval; W=/workspace/k1eval_1125; LG=$D/kfast2_gate.log
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/keyframe-v12-20261106
export PYTHONPATH=/opt/t18/mathlibs:$R:$R/runs17/chat:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace \
       HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=/opt/t18ev/fused HF_DATASETS_TRUST_REMOTE_CODE=1
room() { until [ $(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 )) -ge $1 ]; do sleep 30; done; }
until [ -s $W/$N.md5 ]; do sleep 30; done
CK=$D/$N.pt; ok=0
for t in $(seq 1 20); do
  [ -s $CK ] && [ "$(md5sum < $CK | cut -c1-32)" = "$(cat $W/$N.md5)" ] && { ok=1; break; }
  cp $W/$N.pt $CK.part 2>/dev/null && [ "$(md5sum < $CK.part | cut -c1-32)" = "$(cat $W/$N.md5)" ] && { mv $CK.part $CK; ok=1; break; }; sleep 60
done
[ $ok = 1 ] || { echo "$(date -u +%T) KGATE $N: md5 never matched" | tee -a $LG; exit 1; }
O=$D/$N; mkdir -p $O; cd $R
room 40; [ -f $O/mc.json ] || $PY $R/fast_mc.py --ckpt $CK --out $O/mc.json --budget 8192 > $O/mc.log 2>&1
room 40; [ -f $O/gen/summary.json ] || EPODE_FAST_GEN=1 HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY $R/runs17/fulleval7b.py --ckpt $CK --out $O/gen \
    --mem-frac 0.10 --specs gsm8k_cot:8:32 humaneval:0:32 cmmlu,ceval-valid:5:16 > $O/gen.log 2>&1 < /dev/null
$PY - "$O" "$N" <<'PY' | tee -a $LG
import json, sys, time
O, N = sys.argv[1:]
ref = dict(avg8=70.89, mmlu=55.38, mmlu_pro=32.87, gsm8k=65.28, humaneval=35.37, cmmlu=46.92, ceval=45.91)
r = {}
try:
    m = json.load(open(f'{O}/mc.json')); mm = m['mmlu']; mp = m.get('leaderboard_mmlu_pro')
    r.update(avg8=m['avg8'], mmlu=mm['acc'] if isinstance(mm, dict) else mm, mmlu_pro=mp['acc'] if isinstance(mp, dict) else mp)
except Exception as e: r['mc_err'] = str(e)[:60]
try:
    g = json.load(open(f'{O}/gen/summary.json'))
    r['gsm8k'] = round(100 * g['gsm8k_cot']['gsm8k_cot']['exact_match,strict-match'], 2)
    r['humaneval'] = round(100 * g['humaneval']['humaneval']['pass@1,create_test'], 2)
    for _, sub in g.items():
        for t, k2 in (('cmmlu', 'cmmlu'), ('ceval-valid', 'ceval')):
            if t in sub:
                for k, v in sub[t].items():
                    if k.startswith('acc,'): r[k2] = round(100 * v, 2)
except Exception as e: r['gen_err'] = str(e)[:60]
d = {k: round(r[k] - v, 2) for k, v in ref.items() if isinstance(r.get(k), (int, float))}
print(time.strftime('%H:%M:%S', time.gmtime()), f'KGATE {N}:', json.dumps(r), 'delta_vs_x24q', json.dumps(d))
PY
