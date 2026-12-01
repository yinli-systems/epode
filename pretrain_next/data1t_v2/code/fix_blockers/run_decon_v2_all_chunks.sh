#!/bin/bash
# run_decon_v2_all_chunks.sh : decon_v2_scan_reels.py over every finished reels chunk, priority order (zh/math_web/chat first).
# nice 19 + ionice idle; PROCS workers (CPU-bound, ~2 MB/s reads each). Resumable (finished parts are skipped). Stop: touch STOP file.
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home TRANSFORMERS_CACHE=/opt/hf_home HF_MODULES_CACHE=/opt/hf_home/modules XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
P=${PROCS:-6}; O=/opt/fd1t/fix_blockers; STOP=$O/decon_v2.stop
ORDER="zh_c000 math_web_c000 chat_c000 synth_v_c000 zh_ref_c000 bench_train_c000 wiki_c000 web_misc_c000 nemohq_c001 dclm_c000 fwedu4_c000 nemohq_c000 ref_long_c000 math_syn_c000 sci_c000 code_c000"
for pass in 1 2; do
  for c in $ORDER $(ls reels_s1 | grep -E '_c[0-9]{3}$'); do
    [ -f $STOP ] && exit 0
    [ -f reels_s1/$c/CHUNK.json ] || continue           # chunks still being built are scanned once CHUNK.json exists
    [ -f $O/decon_v2/$c/SUMMARY.json ] && [ $(ls $O/decon_v2/$c/part-*.decon.npz 2>/dev/null | wc -l) -ge $(ls reels_s1/$c/part-*.u16 | wc -l) ] && continue
    echo "$(date -u +%T) START $c" >> $O/logs/decon_v2_driver.log
    nice -n 19 ionice -c3 $PY code/fix_blockers/decon_v2_scan_reels.py --chunk $c --procs $P >> $O/logs/decon_v2_$c.log 2>&1
    echo "$(date -u +%T) END $c rc=$?" >> $O/logs/decon_v2_driver.log
  done
done
echo "$(date -u +%T) ALL_DONE" >> $O/logs/decon_v2_driver.log
