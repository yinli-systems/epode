#!/bin/bash
# Eval pod, fused-MoE port round 2 (2026-11-14): Triton grouped experts in prefill (tile sweep decides), residual + RMSNorm
# handoff between layers, decode side stream + narrow tiles. Order: tile sweep, GPU parity, GSM8K/HE and four avg8 tasks
# item by item, bench_speed.py, profile. Run as: bash fm_lockrun.sh <log> fm_job4.sh
cd /opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; CK=/opt/t18/xw23/soup6_21500_26000.f16.pt
P=/opt/t18/fm/port3; O=/opt/t18/fm/r4; mkdir -p $O; C=/opt/t18/avg8q_ctl/res_avg_1/gen
export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 EPODE_MOE_GROUPED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%T) FM4 $*"; }
timeout 600 $PY $P/bench_grouped.py $P $CK > $O/grouped.log 2>&1; say "grouped rc=$? $(grep -a -E '^(GROUPED|PREFILL|DECODE)' $O/grouped.log | cut -c1-170 | tr '\n' ' ')"
best=$(grep -a '^GROUPED best' $O/grouped.log | tail -1)
if [ -n "$best" ] && python3 -c "import sys; w = sys.argv[1].split(); sys.exit(0 if float(w[-4]) < float(w[-1]) else 1)" "$best"; then
  export EPODE_TGROUPED_CFG="$(echo "$best" | sed 's/^GROUPED best //; s/ [0-9.]* ms vs [0-9.]*$//')"; say "using Triton grouped experts $EPODE_TGROUPED_CFG"
  echo "export EPODE_TGROUPED_CFG='$EPODE_TGROUPED_CFG'" > $O/tgrouped.env
else export EPODE_MOE_TGROUPED=0; say "Triton grouped experts not faster: EPODE_MOE_TGROUPED=0"; echo "export EPODE_MOE_TGROUPED=0" > $O/tgrouped.env; fi
timeout 900 $PY $P/check_fused.py $P $CK 0.35 > $O/check.log 2>&1; say "check rc=$? $(grep -a -E '^CHECK' $O/check.log | cut -c1-200 | tr '\n' ' ')"
timeout 1200 $PY $P/run_port.py $P runs17/fulleval7b.py --ckpt $CK --out $O/gen --mem-frac 0.5 --specs gsm8k_cot:8:64 humaneval:0:64 > $O/gen.log 2>&1
say "gen rc=$? $(grep -a -E 'FULLEVAL_(DONE|OOM)' $O/gen.log | cut -c1-200 | tr '\n' ' ')"
for t in gsm8k_cot humaneval; do f=; [ $t = gsm8k_cot ] && f=strict-match
  say "items $t vs ctl: $(python3 $P/cmp_items.py $C/$t.samples.jsonl $O/gen/$t.samples.jsonl $f)"
  say "items $t vs job3: $(python3 $P/cmp_items.py /opt/t18/fm/r3/gen/$t.samples.jsonl $O/gen/$t.samples.jsonl $f)"
done
timeout 900 $PY $P/run_port.py $P runs17/fulleval7b.py --ckpt $CK --out $O/ll --mem-frac 0.5 --specs "arc_challenge,piqa,winogrande,openbookqa:0:16" > $O/ll.log 2>&1
say "ll rc=$? $(grep -a -E 'FULLEVAL_DONE' $O/ll.log | cut -c1-300 | tr '\n' ' ')"
for t in arc_challenge piqa winogrande openbookqa; do m=acc_norm; [ $t = winogrande ] && m=acc
  say "items $t vs ctl: $(python3 $P/cmp_items.py <(grep -a "\"task\": \"$t\"" /opt/t18/avg8q_ctl/res_avg_1/avg8/hellaswag.samples.jsonl) <(grep -a "\"task\": \"$t\"" $O/ll/arc_challenge.samples.jsonl) none $m)"
done
timeout 900 $PY $P/run_port.py $P /opt/t18/bench_speed.py --ckpt $CK --label "Epode Saga 7B, round 2 defaults" --out $O/speed.json > $O/speed.log 2>&1
say "speed rc=$? $(tail -c 400 $O/speed.json | tr -d '\n ')"
timeout 600 $PY $P/profile_paths.py $P $CK > $O/profile.log 2>&1; say "profile rc=$? $(grep -a -E '^(PREFILL|GRAPH)' $O/profile.log | cut -c1-120 | tr '\n' ' ')"
