#!/bin/bash
# dl_new_peers.sh: download the
# three ~15B MoE base models that were missing and exist on Hugging Face (public, no token): MiniCPM5-15B-A2.5B-Base (apache-2.0),
# Instella-MoE-16B-A3B-Base (AMD), Emo_1b14b_1T (AllenAI, apache-2.0). Caches forced to /opt. Log: /opt/peer_eval/logs/dl_new_peers.log
source /opt/peer_eval/env.sh
L=/opt/peer_eval/logs/dl_new_peers.log
for r in openbmb/MiniCPM5-15B-A2.5B-Base amd/Instella-MoE-16B-A3B-Base allenai/Emo_1b14b_1T; do
  d=/opt/peer_eval/models/${r/\//__}; echo "$(date -u +%T) start $r -> $d" >> $L
  /opt/peer_eval/venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$r', local_dir='$d', max_workers=8, allow_patterns=['*.json','*.safetensors','*.py','*.model','*.txt','*.tiktoken','tokenizer*'])
" >> $L 2>&1
  echo "$(date -u +%T) done $r rc=$? $(du -sh $d | cut -f1)" >> $L
done
echo "$(date -u +%T) DL_ALL_DONE" >> $L
