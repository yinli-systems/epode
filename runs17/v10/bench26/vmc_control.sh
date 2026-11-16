#!/bin/bash
# Positive control for vllm_mc.py (2026-11-15): MMLU 5-shot of Qwen3-0.6B-Base through vllm_mc.py against the HF lm-eval
# result of bench26 (mm/), then MMLU-Pro 5-shot (full) for the same model. Pass = |MMLU diff| <= 0.5. Under gpu.lock,
# yielding to pending decay checkpoints. Log /opt/t18/bench26/run.log (VMC lines), results /opt/t18/bench26/vmc_ctl/.
O=/opt/t18/bench26; M=Qwen/Qwen3-0.6B-Base; T=Qwen__Qwen3-0.6B-Base; PY=/opt/omni-tide-20261102/.venv/bin/python; VPY=/opt/vllm-venv/bin/python
export HF_HOME=/opt/hf17 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=/opt/t18/mathlibs:/opt/keyframe-v12-20261106
say() { echo "$(date -u +%T) VMC $*" >> $O/run.log; }
pending() { local s; for s in 36000 37000 38000 39000; do
  [ -e /workspace/kf_eval28/avg8q/avg_$s.f16.pt.md5 ] && ! grep -q "\"step\": $s," /opt/t18/avg8q/summary.jsonl 2>/dev/null && return 0; done; return 1; }
until grep "\"model\": \"$M\"" $O/summary.jsonl | grep -q '"mmlu_5shot": [0-9]'; do sleep 30; done
sleep 60   # bench26v deletes the cache after the row
$PY -c "from huggingface_hub import snapshot_download as s; s('$M', allow_patterns=['*.safetensors', '*.json', '*.txt', 'tokenizer*'])" > $O/vmc_dl.log 2>&1
while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; cd /opt/keyframe-v12-20261106 && $VPY $O/vllm_mc.py --model $M --tasks mmlu,leaderboard_mmlu_pro --out $O/vmc_ctl --util 0.85 > $O/vmc_ctl.log 2>&1 ) 9> /opt/t18/gpu.lock
  rc=$?; [ $rc = 75 ] || break; sleep 5; done
hf=$(grep "\"model\": \"$M\"" $O/summary.jsonl | grep '"mmlu_5shot": [0-9]' | tail -1 | $PY -c "import sys, json; print(json.loads(sys.stdin.read())['mmlu_5shot'])")
v=$($PY -c "import json; print(round(100 * json.load(open('$O/vmc_ctl/mmlu.json'))['mmlu']['acc,none'], 2))" 2>/dev/null)
ok=$($PY -c "print('VMC_CONTROL_OK' if abs($hf - ${v:-0}) <= 0.5 else 'VMC_CONTROL_FAIL')")
[ "$ok" = VMC_CONTROL_OK ] && touch $O/vmc_ok
say "control $M rc=$rc MMLU HF $hf vs vllm_mc ${v:-none}: $ok; $(grep -a 'VMC_DONE\|VMC_LOADED\|Error' $O/vmc_ctl.log | tr '\n' ' ' | cut -c1-400)"
rm -rf -- /opt/hf17/hub/models--Qwen--Qwen3-0.6B-Base
