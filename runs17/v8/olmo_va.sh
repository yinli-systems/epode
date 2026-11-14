#!/bin/bash
# Eval pod, 2026-11-15: radar numbers for v_a (soup6 1/3 + 27k..30k 1/6 each; within 0.1 of v_b) with the same protocol as
# Starts after olmo_vb.sh (OLMOVB_DONE) so the two runs never compete for the lock.
# v_eq3 in chart_radar7b_public.py: ARC-E / ARC-C / OBQA OLMo unconditional normalization (unc_score.py, batch 1, no BOS,
# as lm-eval with our tokenizer), HellaSwag / PIQA per-token normalization, TruthfulQA MC2 0-shot. WinoGrande, BoolQ,
# SciQ, GSM8K and MMLU come from v_a's full eval (full_v_a). Each step holds /opt/t18/gpu.lock and yields to pending
# 1000-step checkpoints. Results /opt/t18/unc/v_a_*.json, /opt/t18/unc/tqa_v_a; log /opt/t18/unc/run_va.log
R=/opt/keyframe-v12-20261106; O=/opt/t18/unc; CK=/opt/t18/soup2728/v_a.f16.pt; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
say() { echo "$(date -u +%T) OLMOVA $*" >> $O/run_va.log; }
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
until grep -q OLMOVB_DONE $O/run_vb.log 2>/dev/null; do sleep 60; done
[ -s $O/v_a_unc.json ] || { gpu $PY $O/unc_score_v3.py --ckpt $CK --out $O/v_a_unc.json --mem-frac 0.5 --batch 1 --bos 0 > $O/run_va_unc.log 2>&1; say "unc rc=$? $(tr -d '\n ' < $O/v_a_unc.json 2>/dev/null)"; }
[ -s $O/v_a_ptok.json ] || { gpu $PY $O/unc_score_v3.py --ckpt $CK --out $O/v_a_ptok.json --tasks piqa,hellaswag --uncond 0 --batch 1 --mem-frac 0.5 > $O/run_va_ptok.log 2>&1; say "ptok rc=$? $(tr -d '\n ' < $O/v_a_ptok.json 2>/dev/null)"; }
[ -s $O/tqa_v_a/truthfulqa_mc2.json ] || ls $O/tqa_v_a/*.json > /dev/null 2>&1 || { gpu $PY runs17/fulleval7b.py --ckpt $CK --out $O/tqa_v_a --mem-frac 0.5 --specs truthfulqa_mc2,truthfulqa_mc1:0:16 > $O/tqa_v_a.log 2>&1; say "tqa rc=$? $(grep -a '^FULLEVAL_DONE' $O/tqa_v_a.log | cut -c1-200)"; }
say OLMOVA_DONE
