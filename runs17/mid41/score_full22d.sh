#!/bin/bash
# Fast eval v4 (MC + code/GSM8K only; long generation deferred), from v3 (2026-11-22): per model three paths at once on one RTX PRO 6000
#   mc      fast_mc.py (fused prefill engine, shared single-token contexts; control x14m passed 08:01: avg8 -0.04,
#           MMLU +0.04, MMLU-Pro -0.02 vs lm-eval): avg8 tasks, COPA, TruthfulQA mc2, MMLU 5-shot, MMLU-Pro 5-shot, CSQA
#   genA    fulleval7b.py (HFLM + CUDA-graph decoder, the harness of every earlier row): GSM8K 8-shot CoT, HumanEval,
#           HumanEval+, MBPP 3-shot, MBPP+ 3-shot
#   served  serve_gen22.sh (our serving engine + lm-eval local-completions): MATH 4-shot, GSM-Symbolic 5-shot, BBH 3-shot CoT
# Starts after x21q's served run (one server at a time). Rows: /opt/ev41/full22.jsonl and /workspace/kf_eval41/full22.jsonl.
C=/opt/ev41/ckpt; O=/opt/ev41/full; L=/opt/ev41/run.log; X=/workspace/kf_eval41; R=/opt/keyframe-v12-20261106
B=/opt/ev1120/ev1120_bundle; PY=/opt/ev1120/venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:$B/kfv3:$B/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date -u +%T) FULL22 $*" >> $L; }
MCT=hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,copa,truthfulqa_mc2,mmlu,leaderboard_mmlu_pro,commonsense_qa
get() { n=$1; [ -s $C/$n.f16.pt.md5 ] && return 0
  for i in $(seq 360); do [ -s $X/$n.f16.pt.md5 ] && break; sleep 30; done
  cp $X/$n.f16.pt $C/$n.f16.pt.part && mv $C/$n.f16.pt.part $C/$n.f16.pt && g=$(md5sum $C/$n.f16.pt | cut -c1-32) && [ "$g" = "$(cut -c1-32 $X/$n.f16.pt.md5)" ] && echo $g > $C/$n.f16.pt.md5 && say "copied $n ${g:0:12}"; }
mrg() { o=$1; a=$2; [ -s $C/$o.f16.pt.md5 ] && return 0
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$R /opt/ev/venv/bin/python /opt/t18ev/soup2728/soup3.py $C/$o.f16.pt $C/x14m.f16.pt:1/2 $C/$a.f16.pt:1/2 > /opt/ev41/merge_$o.log 2>&1 \
    && md5sum $C/$o.f16.pt | cut -c1-32 > $C/$o.f16.pt.md5 && say "built $o $(cut -c1-12 $C/$o.f16.pt.md5)"; }
row() { python3 /opt/ev/full_row.py $O/$1 $1 | tee -a /opt/ev41/full22.jsonl >> $X/full22.jsonl; say "row $1 $(tail -1 /opt/ev41/full22.jsonl | cut -c1-900)"; }
full() { n=$1; f=$C/$n.f16.pt; t0=$(date +%s); mkdir -p $O/$n; say "$n start"
  ( cd $R; [ -s $O/$n/mc.json ] || $PY $R/fast_mc.py --ckpt $f --out $O/$n/mc.json --tasks $MCT --budget 49152 > $O/$n/mc.log 2>&1 ) &
  ( cd $R; [ -s $O/$n/genA/summary.json ] || EPODE_FAST_GEN=1 $PY /opt/t18ev/fulleval7b.py --ckpt $f --out $O/$n/genA --mem-frac 0.2 \
      --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $O/$n/genA.log 2>&1 < /dev/null ) &
  # long generation (serve_gen22.sh: MATH, GSM-Symbolic, BBH) deferred by the 11 local
  wait; row $n; say "$n done in $(( ($(date +%s) - t0) / 60 )) min"; }
# (x21q long generation stopped; nothing to wait for)
until [ -s $O/x21q/mc.json ] || ! pgrep -f "fast_mc.py --ckpt /opt/ev41/ckpt/x21q" > /dev/null; do sleep 20; done
until ! pgrep -f "fulleval7b.py --ckpt /opt/ev41/ckpt/x21q" > /dev/null; do sleep 20; done
row x21q
full m41a21000
get m41a23000 && mrg x23q m41a23000 && full x23q
full m41a23000
get m41s21000 && full m41s21000
get m41s23000 && full m41s23000
say FULL22_DONE
