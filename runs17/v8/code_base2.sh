#!/bin/bash
# Eval pod, 2026-11-15: the rest of the radar models for the code axes (HumanEval, MBPP), same settings as code_base.sh:
# LLaMA 7B (already on the pod) and OLMo 7B 2024-04 / 2024-07 (downloaded here first; network and CPU only, no GPU).
# Starts the GPU part after code_base.sh has finished (CODEBASE_DONE). Rows go to the same /opt/t18/codebase/summary.jsonl.
O=/opt/t18/codebase; cd $O || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) CODEBASE2 $*" >> $O/run.log; }
for m in allenai/OLMo-7B-0424-hf allenai/OLMo-7B-0724-hf; do
  HF_HOME=/opt/hf17 HF_HUB_ENABLE_HF_TRANSFER=0 $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$m', allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.py'])" > $O/dl_${m//\//__}.log 2>&1
  say "downloaded $m rc=$? $(du -sh /opt/hf17/hub/models--${m//\//--} 2>/dev/null | cut -f1)"
done
until grep -q CODEBASE_DONE $O/run.log; do sleep 60; done
sed -e 's|^for m in NousResearch/Llama-2-7b-hf allenai/OLMo-7B-hf tiiuae/falcon-7b anas-awadalla/mpt-7b; do|for m in huggyllama/llama-7b allenai/OLMo-7B-0424-hf allenai/OLMo-7B-0724-hf; do|' \
    -e 's/say CODEBASE_DONE/say CODEBASE2_DONE/' $O/code_base.sh > $O/code_base2_run.sh
grep -q "huggyllama/llama-7b allenai/OLMo-7B-0424-hf" $O/code_base2_run.sh || { say "could not build the run script"; exit 1; }
bash $O/code_base2_run.sh
