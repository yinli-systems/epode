#!/bin/bash
# Extra no-regression gate for the K stage v2 (2026-11-25.
# Covers the rest of base_full_x24q.sh's sweep (the 2026-11-22 full evaluation of x24q, /workspace/kf_eval41/base_x24q) for x24q
# (re-measured here), the kfast2 final and its soup with x24q, on this GPU and the same harness:
#   fast_mc extras: COPA, TruthfulQA mc2, SIQA, CSQA, C-Eval valid (5-shot), AGIEval x7, RACE, LogiQA, MedQA, MedMCQA, MathQA
#   eval_frontier18.py --size small: GPQA-Diamond, SuperGPQA, HLE, SimpleQA, AIME/HMMT, BBEH, LiveCodeBench, CRUXEval, ARC-AGI-2, RULER-4K
#   fulleval7b: GSM-Symbolic 5-shot, BBH 3-shot CoT, DROP 3-shot, TriviaQA 5-shot, NQ-Open 5-shot
# Starts as soon as k_fast2.sh has written the candidates (runs beside its ev_base decision). Then the final decision: a candidate
# needs nonreg.py OK on the base set (base_*) AND on this extra set (xtra_*); the best passing one by the base aggregate wins, else
# x24q. Writes $L/kfast2_decision_final.txt (sft_main2.sh waits for it).
source /opt/saga_loop/code/env.sh; cd $ROOT
E=$L/runs/kfast2_eval; S0=$(date -u +%m-%d_%H:%M)
until [ -s $E/soup.f16.pt ] && [ -s $E/final.f16.pt ]; do sleep 60; done; sleep 60
MCX=copa,truthfulqa_mc2,social_iqa,commonsense_qa,ceval-valid,agieval_aqua_rat,agieval_gaokao_chinese,agieval_jec_qa_kd,agieval_logiqa_en,agieval_logiqa_zh,agieval_lsat_ar,agieval_sat_math,race,logiqa,medqa_4options,medmcqa,mathqa
XT() {   # name ckpt
  N=$1; CK=$2; O=$L/eval/xtra_$N; mkdir -p $O
  [ -f $O/mc.json ] || $PY_TRAIN $ROOT/fast_mc.py --ckpt $CK --out $O/mc.json --tasks $MCX --fewshot ceval-valid:5 --budget 32768 > $O/mc.log 2>&1
  [ -f $O/frontier18.json ] || HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY_TRAIN $ROOT/eval_frontier18.py --ckpt $CK --out $O/frontier18.json --size small --mem-frac 0.25 --batch 8 > $O/frontier18.log 2>&1
  [ -f $O/gen/summary.json ] || EPODE_FAST_GEN=1 HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 $PY_TRAIN $ROOT/runs17/fulleval7b.py --ckpt $CK --out $O/gen --mem-frac 0.20 \
    --specs gsm_symbolic:5:32 bbh_cot_fewshot:3:32 drop:3:32 triviaqa:5:64 nq_open:5:64 > $O/gen.log 2>&1 < /dev/null
  python3 - $O <<'PY'
import json, sys
O = sys.argv[1]; s = {}
try:
    m = json.load(open(f'{O}/mc.json'))
    for k, v in m.items():
        if isinstance(v, dict) and ('acc' in v or 'acc_norm' in v): s['mcx_' + k] = v.get('acc_norm', v.get('acc'))
except Exception as e: s['mc_err'] = str(e)[:80]
try:
    f = json.load(open(f'{O}/frontier18.json'))['results']
    def sc(d): return d.get('clean', d.get('full', {})).get('score') if isinstance(d, dict) else None
    for k, v in f.items():
        if k in ('hle',):
            s['fr_hle_mc'] = sc(v.get('multiple_choice', {})); s['fr_hle_all'] = sc(v.get('all', {}))
        elif k == 'math':
            for kk, vv in v.items():
                if not kk.startswith('_'): s['fr_math_' + kk] = sc(vv)
        elif k == 'cruxeval':
            for kk, vv in v.items(): s['fr_' + kk] = sc(vv)
        elif k == 'ruler4k': s['fr_ruler4k'] = v.get('mean')
        else: s['fr_' + k] = sc(v)
except Exception as e: s['fr_err'] = str(e)[:80]
try:
    g = json.load(open(f'{O}/gen/summary.json')); pick = {'gsm_symbolic': 'exact_match,strict-match', 'bbh_cot_fewshot': 'exact_match,get-answer',
        'drop': 'f1,none', 'triviaqa': 'exact_match,remove_whitespace', 'nq_open': 'exact_match,remove_whitespace'}
    for t, mk in pick.items():
        for _, sub in g.items():
            if t in sub and mk in sub[t]: s['gx_' + t] = round(100 * sub[t][mk], 2)
            elif isinstance(sub, dict) and mk in sub and _ == t: s['gx_' + t] = round(100 * sub[mk], 2)
except Exception as e: s['gen_err'] = str(e)[:80]
s = {k: v for k, v in s.items() if v is not None}
json.dump(s, open(f'{O}/summary.json', 'w'), indent=1); print('XTRA', O, json.dumps(s)[:600])
PY
}
XT x24q_ref /opt/t18ev/final27/ckpt/x24q.f16.pt > $L/logs/xtra_x24q_ref.out 2>&1
XT kfast2_final $E/final.f16.pt > $L/logs/xtra_kfast2_final.out 2>&1
XT kfast2_soup $E/soup.f16.pt > $L/logs/xtra_kfast2_soup.out 2>&1
until awk -v s="$S0" '$1>=s && $2=="KFAST2_DONE"{f=1} END{exit !f}' /workspace/saga_loop/LOG.md; do sleep 60; done   # base part of k_fast2.sh
D=x24q; BEST=-1
for C in final soup; do
  N=kfast2_$C
  python3 $L/code/nonreg.py base_$N base_x24q_ref > $L/logs/nonreg_final_base_$N.log 2>&1; RB=$?
  python3 $L/code/nonreg.py xtra_$N xtra_x24q_ref > $L/logs/nonreg_final_xtra_$N.log 2>&1; RX=$?
  if [ $RB = 0 ] && [ $RX = 0 ]; then
    S=$(python3 -c "import json;s=json.load(open('$L/eval/base_$N/summary.json'));print(sum(v for k,v in s.items() if k in ('avg8','mmlu','mmlu_pro','gsm8k_cot','minerva_math','humaneval','humaneval_plus','mbpp','mbpp_plus','cmmlu','ceval-valid') and isinstance(v,(int,float))))")
    python3 -c "import sys; sys.exit(0 if $S > $BEST else 1)" && { BEST=$S; D=$C; }
  fi
  logmd "KFAST2_FINAL_CANDIDATE $C base: $(tail -1 $L/logs/nonreg_final_base_$N.log | cut -c1-200) | extra: $(tail -1 $L/logs/nonreg_final_xtra_$N.log | cut -c1-300)"
done
echo $D > $L/kfast2_decision_final.txt
logmd "KFAST2_FINAL decision=$D (base + extra no-regression gate)"
