#!/bin/bash
# Eval pod (2026-11-15), review round: matched-precision parity on the 36 parity prompts (tools/vllm_epode/parity_vllm.py):
# vLLM online FP8 (W8A8) offline, our FP8 port (W8A16, EPODE_FP8=1 EPODE_FP8_PREFILL=1), then both and vLLM bf16 against
# our bf16 port (teacher-forced argmax, |delta log-prob|, NLL, greedy generations; self-control first).
# usage: fm_job21_fp8parity.sh   (through lockrun_v3.sh)
W=/opt/t18/fm/vsaga; MD=/opt/t18/fm/saga_hf; P=/opt/t18/fm/port11; CK=${CK:-/opt/t18/xw23/soup6_21500_26000.f16.pt}
EV=/opt/omni-tide-20261102/.venv/bin/python
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
say() { echo "$(date -u +%T) FM21 $*"; }
cd $W
for q in bf16 fp8; do                    # bf16 again: the plugin now loads through the parameters' weight loaders
  PYTHONPATH=/opt/t18/fm/vplug2 setsid timeout 1200 /opt/vllm-venv/bin/python $P/parity_vllm.py vllm $W $MD $([ $q = fp8 ] && echo fp8) > $W/vllm_${q}_parity2.log 2>&1 &
  OP=$!; wait $OP; orc=$?; kill -9 -- -$OP 2>/dev/null
  say "vllm $q offline rc=$orc $(grep -a -E 'VLLM_DONE|Error|error:' $W/vllm_${q}_parity2.log | tail -3 | cut -c1-300 | tr '\n' ' ')"
  for i in $(seq 1 20); do pgrep -f VLLM::EngineCore > /dev/null || break; sleep 3; done
done
RP=/opt/t18/mathlibs:$P:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
EPODE_FP8=1 EPODE_FP8_PREFILL=1 PYTHONPATH=$RP $EV $P/parity_vllm.py ref8 $W $CK $P > $W/ref8_parity.log 2>&1
say "ref8 rc=$? $(grep -a -E 'REF8_DONE|Error' $W/ref8_parity.log | cut -c1-200)"
PYTHONPATH=$RP $EV $P/parity_vllm.py ref $W $CK $P > $W/ref_all_parity.log 2>&1
say "ref rc=$? $(grep -a -E '^PARITY_|Error' $W/ref_all_parity.log | sed 's/"first_divergence.*//' | cut -c1-400 | tr '\n' ' ')"
