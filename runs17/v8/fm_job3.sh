#!/bin/bash
# Eval pod, fused-MoE port final check (job 3, 2026-11-14): GPU parity (check_fused.py), GSM8K 8-shot CoT + HumanEval and four
# avg8 tasks item by item against the soup6 control, bench_speed.py, profile. Run as: bash fm_lockrun.sh <log> fm_job3.sh
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt; O=/opt/t18/fm/r2; P=/opt/t18/fm/port
mkdir -p $O
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%T) FM3 $*"; }
C=/opt/t18/avg8q_ctl/res_avg_1/gen
# ---- job3 (appended): router via cuBLAS logits + gather MoE combine in prefill; whole new stack (port2)
P2=/opt/t18/fm/port2; O3=/opt/t18/fm/r3; mkdir -p $O3
timeout 900 $PY $P2/check_fused.py $P2 $CK 0.35 > $O3/check.log 2>&1; say "J3 check rc=$? $(grep -a -E '^CHECK' $O3/check.log | cut -c1-200 | tr '\n' ' ')"
EPODE_FAST_GEN=1 EPODE_FUSED_PREFILL=1 timeout 1200 $PY $P2/run_port.py $P2 runs17/fulleval7b.py --ckpt $CK --out $O3/gen --mem-frac 0.5 --specs gsm8k_cot:8:64 humaneval:0:64 > $O3/gen.log 2>&1
say "J3 gen rc=$? $(grep -a -E 'FULLEVAL_(DONE|OOM)' $O3/gen.log | cut -c1-200 | tr '\n' ' ')"
for t in gsm8k_cot humaneval; do f=; [ $t = gsm8k_cot ] && f=strict-match
  say "J3 items $t vs ctl: $(python3 $P2/cmp_items.py $C/$t.samples.jsonl $O3/gen/$t.samples.jsonl $f)"
  say "J3 items $t vs dec: $(python3 $P2/cmp_items.py /opt/t18/dec/gen/$t.samples.jsonl $O3/gen/$t.samples.jsonl $f)"
done
EPODE_FAST_GEN=1 EPODE_FUSED_PREFILL=1 timeout 900 $PY $P2/run_port.py $P2 /opt/t18/bench_speed.py --ckpt $CK --label "Epode Saga 7B, new stack (Triton decoder + fused prefill)" --out $O3/speed_new.json > $O3/speed_new.log 2>&1
say "J3 speed_new rc=$? $(tail -c 400 $O3/speed_new.json | tr -d '\n ')"
EPODE_FUSED_PREFILL=1 timeout 600 $PY $P2/profile_paths.py $P2 $CK > $O3/profile.log 2>&1; say "J3 profile rc=$? $(grep -a -E '^(PREFILL|GRAPH)' $O3/profile.log | cut -c1-120 | tr '\n' ' ')"
# loglikelihood scoring with the fused prefill (new default candidate) vs the soup6 control, per item
EPODE_FUSED_PREFILL=1 timeout 900 $PY $P2/run_port.py $P2 runs17/fulleval7b.py --ckpt $CK --out $O3/ll --mem-frac 0.5 --specs "arc_challenge,piqa,winogrande,openbookqa:0:16" > $O3/ll.log 2>&1
say "J3 ll rc=$? $(grep -a -E 'FULLEVAL_DONE' $O3/ll.log | cut -c1-300 | tr '\n' ' ')"
for t in arc_challenge piqa winogrande openbookqa; do m=acc_norm; [ $t = winogrande ] && m=acc
  say "J3 items $t vs ctl: $(python3 $P2/cmp_items.py <(grep -a "\"task\": \"$t\"" /opt/t18/avg8q_ctl/res_avg_1/avg8/hellaswag.samples.jsonl) <(grep -a "\"task\": \"$t\"" $O3/ll/arc_challenge.samples.jsonl) none $m)"
done
