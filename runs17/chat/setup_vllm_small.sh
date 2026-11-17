#!/bin/bash
# vLLM plugin dir (epode_vllm + entry point), HF exports of the two bases, vLLM-vs-HF parity for both.
R=/opt/keyframe-v12-20261106; C=/opt/chat17; PY=$C/venv/bin/python; VPY=$C/vllm/bin/python
export PYTHONPATH=$R:$R/runs17/chat:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
P=$C/vplug; mkdir -p $P/epode_vllm-0.1.dist-info; cp $R/tools/vllm_epode/epode_vllm.py $P/
printf 'Metadata-Version: 2.1\nName: epode_vllm\nVersion: 0.1\n' > $P/epode_vllm-0.1.dist-info/METADATA
printf '[vllm.general_plugins]\nepode = epode_vllm:register\n' > $P/epode_vllm-0.1.dist-info/entry_points.txt
for k in verse1b:verse1b_mid15_2000 canto3b:canto3b_soup_1000_2000; do K=${k%%:*}; X=$C/hfx/${K}_base; W=$C/parity_vllm/$K
  [ -d $X ] || $PY $R/runs17/chat/export_small.py $K $C/weights/${k##*:}.pt $X
  $PY $R/runs17/chat/parity_vllm_small.py prompts $K $W
  PYTHONPATH=$P VLLM_USE_V1=1 $VPY $R/runs17/chat/parity_vllm_small.py vllm $K $W $X 2>&1 | grep -E "VLLM_DONE|Error|error" | tail -5
  $PY $R/runs17/chat/parity_vllm_small.py ref $K $W $C/weights/${k##*:}.pt 2>&1 | grep -E "PARITY|Error" | cut -c1-600
done
echo SETUP_VLLM_DONE
