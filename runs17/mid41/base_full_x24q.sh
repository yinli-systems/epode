#!/bin/bash
# Full benchmark sweep of the final Saga 7B base x24q on the eval pod (RTX PRO 6000), 2026-11-22/23 (every benchmark
# we have scored before, our fast engines AND lm-eval's own way). Already in /workspace/kf_eval41/full27.jsonl (fast engines):
# avg8 (8 tasks), MMLU 5-shot, MMLU-Pro 5-shot, GSM8K 8-shot CoT, HumanEval, HumanEval+, MBPP 3-shot, MBPP+ 3-shot.
#   W1  fast_mc.py: COPA, TruthfulQA mc2, SIQA, CSQA, C-Eval (valid), AGIEval (7 subsets), RACE, LogiQA, MedQA, MedMCQA, MathQA
#       serve_gen22.sh (our serving engine + lm-eval local-completions): MATH 4-shot, GSM-Symbolic 5-shot, BBH 3-shot CoT,
#       DROP 3-shot, TriviaQA 5-shot, NQ-Open 5-shot
#   W2  eval_frontier18.py --size small: GPQA-Diamond, SuperGPQA, HLE (MC + exact), SimpleQA, AIME 2026 / HMMT, BBEH, LiveCodeBench,
#       CRUXEval I/O, ARC-AGI-2, RULER-4K (all items + clean subset);  olmo_fast.py: OLMo-protocol radar (acc_uncond, per-token)
#   W3  lm-eval 0.4.13 HFLM (fulleval7b.py, the harness of every earlier lm-eval row): avg8 0-shot, MMLU 5-shot, MMLU-Pro 5-shot,
#       GSM8K 8-shot CoT, HumanEval  -> the fast engines' numbers are checked against lm-eval's own path
# Results: /opt/ev41/base_x24q/ and /workspace/kf_eval41/base_x24q/ ; log /opt/ev41/base_x24q.log
N=x24q; CK=/opt/ev41/ckpt/x24q.f16.pt; O=/opt/ev41/base_x24q; X=/workspace/kf_eval41/base_x24q; mkdir -p $O $X
R=/opt/keyframe-v12-20261106; B=/opt/ev1120/ev1120_bundle; PY=/opt/ev1120/venv/bin/python; L=/opt/ev41/base_x24q.log
export PYTHONPATH=/opt/t18/mathlibs:$R:$B/kfv3:$B/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 KF_ATTN=flex
say() { echo "$(date -u +%T) BASEFULL $*" | tee -a $L; }
[ "$(md5sum $CK | cut -c1-32)" = "$(cut -c1-32 $CK.md5)" ] || { say "x24q md5 mismatch"; exit 1; }
cd $R; say start
# ---------- W1 ----------
MCX=copa,truthfulqa_mc2,social_iqa,commonsense_qa,ceval-valid,agieval_aqua_rat,agieval_gaokao_chinese,agieval_jec_qa_kd,agieval_logiqa_en,agieval_logiqa_zh,agieval_lsat_ar,agieval_sat_math,race,logiqa,medqa_4options,medmcqa,mathqa
( $PY $R/fast_mc.py --ckpt $CK --out $O/mc_extra.json --tasks $MCX --fewshot ceval-valid:5 --budget 49152 > $O/mc_extra.log 2>&1; say "W1 fast_mc: $(grep FASTMC_DONE $O/mc_extra.log | cut -c1-200)" ) &
( bash /opt/ev/serve_gen22.sh $N $CK minerva_math:4 gsm_symbolic:5 bbh_cot_fewshot:3 drop:3 triviaqa:5 nq_open:5; cp /opt/ev41/full/$N/served.jsonl $O/served.jsonl 2>/dev/null; say "W1 served done" ) &
wait
# ---------- W2 ----------
( $PY $R/eval_frontier18.py --ckpt $CK --out $O/frontier18.json --size small --mem-frac 0.45 --batch 8 > $O/frontier18.log 2>&1; say "W2 frontier rc=$? $(tail -1 $O/frontier18.log | cut -c1-300)" ) &
( KF_ATTN=flex /opt/ev/venv/bin/python $R/olmo_fast.py --ckpt $CK --out $O/olmo_fast.json > $O/olmo_fast.log 2>&1; say "W2 olmo rc=$?" ) &
wait
# ---------- W3: lm-eval's own path ----------
bash $R/runs17/mid41/eval41_score.sh x24q_lmeval $CK >> $O/lmeval.log 2>&1; cp -r /opt/ev41/res_x24q_lmeval $O/lmeval 2>/dev/null
say "W3 lm-eval: $(grep x24q_lmeval /opt/ev41/summary.jsonl | tail -1)"
cp -r $O/* $X/ 2>/dev/null; say BASEFULL_DONE
