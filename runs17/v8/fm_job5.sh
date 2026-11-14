#!/bin/bash
# Eval pod, FP8 weights (EPODE_FP8=1, opt-in) quality and speed against bf16 (2026-11-14): kernel control, perplexity and
# argmax on real text, teacher-forced decode (check_fp8.py); GSM8K 8-shot CoT + HumanEval, the full avg8 and MMLU 5-shot item
# by item against the soup6 bf16 control; bench_speed.py. Run as: bash fm_lockrun.sh <log> fm_job5.sh
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt
P=/opt/t18/fm/port4; O=/opt/t18/fm/r5; mkdir -p $O; C=/opt/t18/avg8q_ctl/res_avg_1
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env          # tile choice of job 4
say() { echo "$(date -u +%T) FM5 $*"; }
timeout 600 $PY $P/check_fp8.py $P $CK 0.4 > $O/check_fp8.log 2>&1; say "check_fp8 rc=$? $(grep -a -E '^FP8CHECK|fp8 prepared' $O/check_fp8.log | cut -c1-400 | tr '\n' ' ')"
grep -aq FP8CHECK_DONE $O/check_fp8.log || { say "check_fp8 failed: stop"; exit 1; }
EPODE_FP8=1 timeout 1200 $PY $P/run_port.py $P runs17/fulleval7b.py --ckpt $CK --out $O/gen --mem-frac 0.5 --specs gsm8k_cot:8:64 humaneval:0:64 > $O/gen.log 2>&1
say "gen rc=$? $(grep -a -E 'FULLEVAL_(DONE|OOM)' $O/gen.log | cut -c1-200 | tr '\n' ' ')"
for t in gsm8k_cot humaneval; do f=; [ $t = gsm8k_cot ] && f=strict-match
  say "items $t fp8 vs bf16 ctl: $(python3 $P/cmp_items.py $C/gen/$t.samples.jsonl $O/gen/$t.samples.jsonl $f)"
  say "items $t fp8 vs bf16 new path (job3): $(python3 $P/cmp_items.py /opt/t18/fm/r3/gen/$t.samples.jsonl $O/gen/$t.samples.jsonl $f)"
done
EPODE_FP8=1 timeout 1200 $PY $P/run_port.py $P runs17/fulleval7b.py --ckpt $CK --out $O/avg8 --mem-frac 0.5 --specs "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16" > $O/avg8.log 2>&1
say "avg8 rc=$? $(grep -a -E 'FULLEVAL_DONE' $O/avg8.log | cut -c1-200 | tr '\n' ' ')"
for t in hellaswag arc_challenge arc_easy piqa winogrande boolq openbookqa sciq; do m=acc_norm; case $t in winogrande|boolq) m=acc;; esac
  say "items $t fp8 vs bf16 ctl: $(python3 $P/cmp_items.py <(grep -a "\"task\": \"$t\"" $C/avg8/hellaswag.samples.jsonl) <(grep -a "\"task\": \"$t\"" $O/avg8/hellaswag.samples.jsonl) none $m)"
done
EPODE_FP8=1 timeout 1500 $PY $P/run_port.py $P runs17/fulleval7b.py --ckpt $CK --out $O/mmlu --mem-frac 0.5 --specs mmlu:5:32 > $O/mmlu.log 2>&1
say "mmlu rc=$? $(grep -a -E 'FULLEVAL_DONE' $O/mmlu.log | cut -c1-120 | tr '\n' ' ')"
say "items mmlu fp8 vs bf16 ctl: $(python3 $P/cmp_items.py $C/mmlu/mmlu.samples.jsonl $O/mmlu/mmlu.samples.jsonl none acc)"
EPODE_FP8=1 timeout 900 $PY $P/run_port.py $P /opt/t18/bench_speed.py --ckpt $CK --label "Epode Saga 7B, FP8 weights (W8A16)" --out $O/speed_fp8.json > $O/speed_fp8.log 2>&1
say "speed_fp8 rc=$? $(tail -c 400 $O/speed_fp8.json | tr -d '\n ')"
EPODE_FP8=1 timeout 600 $PY $P/profile_paths.py $P $CK > $O/profile.log 2>&1; say "profile rc=$? $(grep -a -E '^(PREFILL|GRAPH)' $O/profile.log | cut -c1-120 | tr '\n' ' ')"
