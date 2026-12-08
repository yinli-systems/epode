#!/bin/bash
# reels_decon_junk_loop_v2.sh - launch-critical version ( launch ASAP, compaction must finish before launch for every chunk in
# the launch mix). Replaces reels_decon_junk_loop.sh + run_decon_v2_all_chunks.sh. Per finished chunk (CHUNK.json, no build running):
#   1. v2 scan (decon_v2_scan_reels.py, PROCS workers, resumable per part)   2. junk_refine.py
#   3. doc keys of the ORIGINAL chunk (heldout_clean_v1.py keys; needed by step 5 and by heldout_v1)
#   4. in-place compaction (compact_reels_chunk.py --inplace-approved; sidecars in <chunk>/_removed_v2/)
#   5. verification is done by reels_verify_loop.sh (verify_reels_fast + exact key check), asynchronously, so scanning never waits for I/O.
# Steps 3-4 hold /opt/fd1t/fix_blockers/keys.lock (flock) so heldout_refresh_install.sh never hashes a chunk while it is being rewritten.
# Order: chunks of the launch mix first (small en_web/ref, zh_c001, math_syn, sci, code_c000, then any new chunk as it appears);
# excluded domains (synth_v, web_misc) last. The post-compaction full re-scan moved to post-launch read-only audit (post_launch_rescan.sh).
# Stop: touch /opt/fd1t/fix_blockers/reels_fix_loop.stop
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home TRANSFORMERS_CACHE=/opt/hf_home HF_MODULES_CACHE=/opt/hf_home/modules XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
O=/opt/fd1t/fix_blockers; L=$O/logs/reels_fix_loop.log; FB="nice -n 19 ionice -c3 $PY code/fix_blockers"; P=${PROCS:-24}
APPROVAL="plan A in-place compaction + junk list"
PRIO="zh_c000 zh_c001 math_syn_c000 nemohq_c001 dclm_c000 fwedu4_c000 nemohq_c000 ref_long_c000 synth_vcap_c000 zh_ref_c000 bench_train_c000 code_c000 sci_c000"   # 14:55: by measured/expected contamination (zh 0.44%, math 0.15%, chat 0.09%; old en_web 0.011%); new en_web chunks last: 93% of their shards were already decontaminated with the v2 index
LAST="synth_v_c000 web_misc_c000"
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
while [ ! -f $O/reels_fix_loop.stop ]; do
  all=$(ls -d reels_s1/*_c[0-9][0-9][0-9] 2>/dev/null | xargs -n1 basename)
  new=$(echo "$all" | grep -vxF -f <(echo $PRIO $LAST | tr ' ' '\n'))
  order="$PRIO $new $LAST"
  did=0
  for c in $order; do
    d=reels_s1/$c; [ -f $O/reels_fix_loop.stop ] && break
    [ -f $d/CHUNK.json ] || continue; [ -f $d/CHUNK.pre_compaction.json ] && continue; [ -f $O/FLAG_$c ] && continue
    dom=${c%_c[0-9][0-9][0-9]}; pgrep -f "build_reels.py --domain $dom " > /dev/null && continue
    while pgrep -f "decon_v2_scan_reels.py --chunk $c " > /dev/null; do sleep 30; done   # a scan of this chunk from a previous loop instance: let it finish
    np=$(ls $d/part-*.u16 | wc -l); ns=$(ls $O/decon_v2/$c/part-*.decon.npz 2>/dev/null | wc -l)
    if [ "$ns" -lt "$np" ] || [ ! -f $O/decon_v2/$c/SUMMARY.json ]; then
      say "SCAN $c ($np parts, procs $P)"; $FB/decon_v2_scan_reels.py --chunk $c --procs $P >> $O/logs/decon_v2_$c.log 2>&1 || { say "SCAN_FAIL $c"; touch $O/FLAG_$c; continue; }
    fi
    say "JUNK $c"; $FB/junk_refine.py --chunk $c >> $O/logs/junk_refine.log 2>&1 || { say "JUNK_FAIL $c"; touch $O/FLAG_$c; continue; }
    (
      flock 9
      say "KEYS+COMPACT $c"
      $FB/heldout_clean_v1.py keys --chunks $c >> $O/logs/heldout_keys.log 2>&1 || exit 3
      $FB/compact_reels_chunk.py --chunk $c --decon $O/decon_v2 --extra $O/decon_v2/$c/JUNK_CONFIRMED.jsonl --inplace-approved "$APPROVAL" >> $O/logs/compact_$c.log 2>&1 || exit 4
    ) 9> $O/keys.lock
    rc=$?; if [ $rc != 0 ]; then say "KEYS_OR_COMPACT_FAIL $c rc=$rc"; touch $O/FLAG_$c; continue; fi
    say "COMPACTED $c (verify queued)"; did=1
    break   # re-evaluate the order after every chunk (new chunks may have appeared)
  done
  [ $did = 0 ] && sleep 120
done
