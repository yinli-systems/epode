#!/bin/bash
# ev_base.sh NAME CKPT [THETA_G]: base-style (few-shot, no chat template) eval so base / K checkpoints are compared like-for-like:
#   fast_mc (avg8 8 tasks, MMLU, MMLU-Pro) + fulleval7b: GSM8K 8-shot CoT, Minerva MATH 4-shot, HumanEval(+), MBPP(+), CMMLU/C-Eval 5-shot
set -u; source /opt/saga_loop/code/env.sh
N=$1; CK=$2; TG=${3:-0}; O=$L/eval/base_$N; mkdir -p $O; cd $ROOT
[ -f $O/mc.json ] || ABF_THETA_G=$TG $PY_TRAIN $L/code/abf_run.py $ROOT/fast_mc.py --ckpt $CK --out $O/mc.json --budget 32768 > $O/mc.log 2>&1
[ -f $O/gen/summary.json ] || ABF_THETA_G=$TG EPODE_FAST_GEN=1 HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY_TRAIN $L/code/abf_run.py $ROOT/runs17/fulleval7b.py --ckpt $CK --out $O/gen --mem-frac 0.30 \
  --specs gsm8k_cot:8:64 minerva_math:4:64 humaneval:0:64 mbpp:3:32 humaneval_plus:0:64 mbpp_plus:3:32 cmmlu,ceval-valid:5:32 > $O/gen.log 2>&1
python3 - "$O" "$N" <<'PY'
import json, sys
O, N = sys.argv[1], sys.argv[2]; r = {}
try:
    m = json.load(open(f'{O}/mc.json')); r.update(avg8=m['avg8'], mmlu=m['mmlu']['acc'] if isinstance(m['mmlu'], dict) else m['mmlu'], mmlu_pro=m.get('leaderboard_mmlu_pro'))
    r.update({k: m[k] for k in ('hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq') if k in m})
except Exception as e: r['mc_err'] = str(e)[:80]
try:
    g = json.load(open(f'{O}/gen/summary.json'))
    for v in g.values():
        for t, mm in v.items():
            for k, x in mm.items():
                if 'stderr' in k or 'sample_len' in k: continue
                if t in ('gsm8k_cot',) and 'strict' in k or t.startswith(('humaneval', 'mbpp')) or (t == 'minerva_math' and 'math_verify' in k) or t in ('cmmlu', 'ceval-valid') and k.startswith('acc,'):
                    r[t] = round(100 * x, 2)
except Exception as e: r['gen_err'] = str(e)[:80]
json.dump(r, open(f'{O}/summary.json', 'w'), indent=1); print('BASE_EVAL', N, json.dumps(r))
PY
