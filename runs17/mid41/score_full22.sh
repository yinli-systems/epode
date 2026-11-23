#!/bin/bash
# Full-suite fast eval (2026-11-22, eval pod mr5zc5iw0zm8ql), replaces score22.sh after x21q's lm-eval row.
# Per model, four jobs at once on one RTX PRO 6000:
#   mc   fast_mc.py (fused prefill engine, shared single-token contexts): avg8 tasks, COPA, TruthfulQA mc2, MMLU 5-shot,
#        MMLU-Pro 5-shot, SIQA, CSQA - full sets, lm-eval requests and metrics
#   genA fulleval7b.py (lm-eval HFLM + our CUDA-graph decoder): GSM8K 8-shot CoT, HumanEval, HumanEval+, MBPP 3-shot, MBPP+ 3-shot
#   genB fulleval7b.py: MATH (minerva, 4-shot, 5,000), GSM-Symbolic (5-shot, 5,000)
#   genC fulleval7b.py: BBH 3-shot CoT (27 tasks, 6,511)
# Control first: fast_mc on x14m must reproduce x14m's 2026-11-21 lm-eval row (avg8, MMLU, MMLU-Pro within 0.3, each avg8 task within
# 1.0); else stop and keep the lm-eval queues.  Rows: /opt/ev41/full22.jsonl (+ /workspace/kf_eval41/full22.jsonl).
C=/opt/ev41/ckpt; O=/opt/ev41/full; L=/opt/ev41/run.log; X=/workspace/kf_eval41; R=/opt/keyframe-v12-20261106; mkdir -p $O
B=/opt/ev1120/ev1120_bundle; PY=/opt/ev1120/venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:$B/kfv3:$B/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date -u +%T) FULL22 $*" >> $L; }
MCT=hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,copa,truthfulqa_mc2,mmlu,leaderboard_mmlu_pro,social_iqa,commonsense_qa
mc() { [ -s $O/$1/mc.json ] || { mkdir -p $O/$1; cd $R; $PY $R/fast_mc.py --ckpt $2 --out $O/$1/mc.json --tasks ${3:-$MCT} --budget ${4:-49152} > $O/$1/mc.log 2>&1; }; }
gq() { n=$1; k=$2; f=$3; fr=$4; shift 4; [ -s $O/$n/$k/summary.json ] && return; mkdir -p $O/$n; cd $R
  EPODE_FAST_GEN=1 $PY /opt/t18ev/fulleval7b.py --ckpt $f --out $O/$n/$k --mem-frac $fr --specs "$@" > $O/$n/$k.log 2>&1 < /dev/null; }
get() { n=$1; [ -s $C/$n.f16.pt.md5 ] && return 0
  for i in $(seq 360); do [ -s $X/$n.f16.pt.md5 ] && break; sleep 30; done
  cp $X/$n.f16.pt $C/$n.f16.pt.part && mv $C/$n.f16.pt.part $C/$n.f16.pt && g=$(md5sum $C/$n.f16.pt | cut -c1-32) && [ "$g" = "$(cut -c1-32 $X/$n.f16.pt.md5)" ] && echo $g > $C/$n.f16.pt.md5 && say "copied $n ${g:0:12}"; }
mrg() { o=$1; a=$2; [ -s $C/$o.f16.pt.md5 ] && return 0
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$R /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/$o.f16.pt $C/x14m.f16.pt:1/2 $C/$a.f16.pt:1/2 > /opt/ev41/merge_$o.log 2>&1 \
    && md5sum $C/$o.f16.pt | cut -c1-32 > $C/$o.f16.pt.md5 && say "built $o $(cut -c1-12 $C/$o.f16.pt.md5)"; }
row() { python3 /opt/ev/full_row.py $O/$1 $1 | tee -a /opt/ev41/full22.jsonl >> $X/full22.jsonl; say "row $1 $(tail -1 /opt/ev41/full22.jsonl | cut -c1-600)"; }
full() { n=$1; f=$C/$n.f16.pt; t0=$(date +%s); say "$n start"
  ( mc $n $f ) &
  ( gq $n genA $f 0.22 gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 ) &
  ( gq $n genB $f 0.22 minerva_math:4:64 gsm_symbolic:5:64 ) &
  ( gq $n genC $f 0.22 bbh_cot_fewshot:3:64 ) &
  wait; row $n; say "$n done in $(( ($(date +%s) - t0) / 60 )) min"; }

# ---- control on x14m: its lm-eval row from 2026-11-21 (pod 14i780b5yhrn0l, same harness as eval41_score.sh) ----
mkdir -p $O/x14m; cd $R; $PY $R/fast_mc.py --ckpt $C/x14m.f16.pt --out $O/x14m/mc.json --budget 65536 > $O/x14m/mc.log 2>&1
ctl=$(python3 - <<'PYC'
import json
lm = {"hellaswag": 71.63, "arc_challenge": 48.63, "arc_easy": 77.48, "piqa": 78.45, "winogrande": 66.54, "boolq": 81.1,
      "openbookqa": 43.8, "sciq": 97.4, "avg8": 70.63, "mmlu_5shot": 54.8, "mmlu_pro_5shot": 32.22}
f = json.load(open('/opt/ev41/full/x14m/mc.json'))
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
pk = lambda t: f[t].get('acc_norm', f[t]['acc']) if t not in ('winogrande', 'boolq') else f[t]['acc']
d = {t: round(pk(t) - lm[t], 2) for t in A8}
d['avg8'] = round(f['avg8'] - lm['avg8'], 2); d['mmlu'] = round(f['mmlu']['acc'] - lm['mmlu_5shot'], 2)
d['pro'] = round(f['leaderboard_mmlu_pro']['acc'] - lm['mmlu_pro_5shot'], 2)
ok = all(abs(d[k]) <= 0.3 for k in ('avg8', 'mmlu', 'pro')) and all(abs(d[t]) <= 1.0 for t in A8)
print(('OK' if ok else 'BAD') + ' fast-lm ' + json.dumps(d) + f' time {f["seconds"]} s, score {f["score_seconds"]} s')
PYC
)
say "control fast_mc vs lm-eval on x14m: $ctl"
[ "${ctl%% *}" = OK ] || { say CONTROL_FAIL; exit 1; }
# x21q: GSM8K 8-shot CoT + HumanEval already scored by its lm-eval gen queue (same harness): the rest here
n=x21q; f=$C/x21q.f16.pt; t0=$(date +%s); say "$n start"
( mc $n $f ) &
( gq $n genA $f 0.22 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 ) &
( gq $n genB $f 0.22 minerva_math:4:64 gsm_symbolic:5:64 ) &
( gq $n genC $f 0.22 bbh_cot_fewshot:3:64 ) &
wait; row $n; say "$n done in $(( ($(date +%s) - t0) / 60 )) min"
full m41a21000
get m41a23000 && mrg x23q m41a23000 && full x23q
full m41a23000
get m41s21000 && full m41s21000
get m41s23000 && full m41s23000
say FULL22_DONE
