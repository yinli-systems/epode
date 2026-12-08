#!/bin/bash
# back up ALL eval sets / benchmarks to /workspace (they were not in the 12-01 stack tars).
# Packs each tree into tar.zst under $B/evals_tars_20261202, sends with the usual gateway rsync (ws_slot, <=2 writers), then md5-checks remotely.
B=/opt/backup_20261201; source $B/bk_lib.sh; LANE=evals
T=$B/evals_tars_20261202; mkdir -p $T; cd /
say "EVALS_PACK_START"
tar -cf - --exclude=opt/pretrain_next/evalsci/models opt/pretrain_next/evalsci | zstd -q -T8 -3 > $T/evalsci_nomodels.tar.zst
tar -cf - opt/hf_eval | zstd -q -T8 -3 > $T/hf_eval_datasets.tar.zst
tar -cf - $(ls -d opt/hf_home/hub/datasets--*) | zstd -q -T8 -3 > $T/hf_home_hub_datasets.tar.zst
tar -cf - opt/evals17 opt/keyframe-v12-20261106/evals17 opt/keyframe-v12-20261106/tok17 | zstd -q -T8 -3 > $T/gpqa_evals17_tok17.tar.zst
tar -cf - --exclude=opt/pretrain_next/dense1b_20261202/runs --exclude=opt/pretrain_next/dense1b_20261202/reels --exclude=opt/pretrain_next/dense1b_20261202/eval_ckpts opt/pretrain_next/dense1b_20261202 | zstd -q -T8 -3 > $T/dense1b_evals_scripts.tar.zst
(cd $T && md5sum *.tar.zst > MD5SUMS)
say "EVALS_PACKED $(du -sh $T | cut -f1) $(ls $T | tr '\n' ' ')"
for try in 1 2 3; do
  run_w timeout 7200 "${RS[@]}" --size-only $T -e "$K" $H:$D/ >> $B/rsync_evals.log 2>&1; rc=$?
  chk=$($K $H "cd $D/evals_tars_20261202 && md5sum -c MD5SUMS 2>&1" 2>&1)
  if echo "$chk" | grep -q "FAILED\|No such"; then say "EVALS_MD5_MISMATCH try=$try rc=$rc: $(echo "$chk" | grep -v ': OK' | tr '\n' ' ' | cut -c1-300)"; sleep 60
  else say "EVALS_BACKUP_OK rc=$rc $(echo "$chk" | grep -c ': OK') files md5 all match -> $D/evals_tars_20261202"; exit 0; fi
done
say "EVALS_BACKUP_FAIL"; exit 1
