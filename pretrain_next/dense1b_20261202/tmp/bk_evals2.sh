#!/bin/bash
# 2026-12-02 second batch of eval/benchmark data for /workspace: evalsuite, epode_evaldata_math, old heldouts and
# bench slices, code-eval tasks and runners, IFBench/MMMU eval code, eval reports. Venvs/caches (rebuildable) are left out.
B=/opt/backup_20261201; source $B/bk_lib.sh; LANE=evals
T=$B/evals_tars_20261202; mkdir -p $T; cd /
say "EVALS2_PACK_START"
tar -cf - opt/evalsuite | zstd -q -T16 -3 > $T/evalsuite_all.tar.zst
tar -cf - opt/epode_evaldata_math | zstd -q -T8 -3 > $T/epode_evaldata_math.tar.zst
tar -cf - opt/pretrain_next/bench opt/fd1t/bench_f opt/fd1t/bench_r/heldout opt/fd1t/bench_r/_used opt/fd1t/raw/_ufwl3_eval | zstd -q -T8 -3 > $T/heldout_bench_slices.tar.zst
tar -cf - opt/coder_eval/src opt/coder_eval/logs opt/epode_posttrain_upgrade_20261126/eval_runtime opt/omni-tide-20261102/source/ifbench opt/omni-tide-20261102/source/mmmu-eval opt/keyframe-v12-20261106/reports opt/keyframe-v12-20261106/pod_sync/eval_pod | zstd -q -T8 -3 > $T/eval_code_tasks_reports.tar.zst
(cd $T && md5sum *.tar.zst > MD5SUMS)
say "EVALS2_PACKED $(du -sh $T | cut -f1) $(ls $T | tr '\n' ' ')"
for try in 1 2 3; do
  run_w timeout 7200 "${RS[@]}" --size-only $T -e "$K" $H:$D/ >> $B/rsync_evals.log 2>&1; rc=$?
  chk=$($K $H "cd $D/evals_tars_20261202 && md5sum -c MD5SUMS 2>&1" 2>&1)
  if echo "$chk" | grep -q "FAILED\|No such"; then say "EVALS2_MD5_MISMATCH try=$try rc=$rc: $(echo "$chk" | grep -v ': OK' | tr '\n' ' ' | cut -c1-300)"; sleep 60
  else say "EVALS2_BACKUP_OK rc=$rc $(echo "$chk" | grep -c ': OK') files md5 all match -> $D/evals_tars_20261202"; exit 0; fi
done
say "EVALS2_BACKUP_FAIL"; exit 1
