#!/bin/bash
# New-pod stage 0 (after setup_all): positive controls on this GPU, prompt pools, own eval suites, decontamination index.
# Everything that is built is put on the persist watch list (persist.py copies it to /workspace as it appears).
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; PY=$C/venv/bin/python
export PYTHONPATH=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
L=$C/persist.list; add() { grep -qxF "$1" $L 2>/dev/null || echo "$1" >> $L; }
add "tree $C/logs"; add "tree $C/eval"
# 1. own chat-eval suites + prompt pools (CPU)
[ -s $C/evalsets/mt_bench.jsonl ] || $PY /workspace/chat17_xfer/evalsets_1794948255.py; ls $C/evalsets; add "tree $C/evalsets"
[ -s $C/data/prompts/code_t.jsonl ] || $PY $RC/build_prompts.py 2>&1 | grep -vE "Warning|warn" | tail -25; add "tree $C/data/prompts"
# 2. decontamination index + its positive control
[ -s $C/data/decon_index.pkl ] || $PY $RC/decon_chat.py index 2>&1 | grep -E "INDEX|MISSING|Error" | tail -20
$PY $RC/decon_chat.py ctl 2>&1 | grep -E "CTL|CONTROL|caught|false" | tail -5; add "file $C/data/decon_index.pkl"
# 3. GPU positive controls on the H200: HF port vs native (both models), then vLLM plugin exports + parity
for k in verse1b:verse1b_mid15_2000 canto3b:canto3b_soup_1000_2000; do
  EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_FAST_GEN=0 $PY $RC/parity_chat.py ${k%%:*} $C/weights/${k##*:}.pt 2>&1 | grep -E "PARITY|GEN|Error" | cut -c1-300
done
bash $RC/setup_vllm_small.sh 2>&1 | grep -aE "EXPORT|VLLM_DONE|PARITY|Error" | cut -c1-400; add "tree $C/parity_vllm"
echo STAGE0_DONE
