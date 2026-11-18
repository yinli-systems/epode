#!/bin/bash
# Back up everything the pod's local disk holds that is not re-creatable in minutes, to the shared /workspace volume,
# with an md5 check of every archive (pod stop wipes /opt). Re-creatable and NOT backed up: teacher / reward / public
# models (re-download), HF exports (export_small.py), smoke checkpoints.
C=/opt/chat17; B=/workspace/chat17_backup/$(date -u +%Y%m%d_%H%M); mkdir -p $B; cd $C
tar cf - data/gen data/prompts data/mix data/decon_index.pkl data/replay/*.u32 data/replay/*.json data/smoke/*.jsonl \
        evalsets eval chat_eval logs runs/*/log.jsonl parity_vllm 2>/dev/null | tee $B/chat17_data.tar | md5sum | cut -c1-32 > $B/chat17_data.tar.md5src
tar cf - venv vllm vplug tok_cl100k 2>/dev/null | tee $B/chat17_envs.tar | md5sum | cut -c1-32 > $B/chat17_envs.tar.md5src
for f in chat17_data.tar chat17_envs.tar; do
  a=$(cat $B/$f.md5src); b=$(md5sum $B/$f | cut -c1-32)
  [ "$a" = "$b" ] && echo "VERIFIED $f $(du -h $B/$f | cut -f1) $a" || echo "MISMATCH $f $a $b"
done | tee $B/VERIFY.txt
cp $0 $B/; echo "BACKUP_DONE $B"
