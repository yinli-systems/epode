#!/bin/bash
# heldout_refresh_install.sh - refresh the frozen held-out set after new chunks (zh_c001, code_src, ifcons, ...) and install it as
# /opt/fd1t/reels_s1/heldout_v1 (the KF_VAL_DIR of the 1T launcher). fix_blockers 2026-12-01.
#  1. doc keys for every finished chunk that has none / changed part count (heldout_clean_v1.py keys skips up-to-date ones)
#  2. heldout_clean_v1.py clean  -> /opt/fd1t/fix_blockers/heldout_v1/
#  3. copy to reels_s1/heldout_v1.new, then swap dirs (old one kept as heldout_v1.prev_<utc> until the next refresh; never deleted here)
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home TRANSFORMERS_CACHE=/opt/hf_home HF_MODULES_CACHE=/opt/hf_home/modules XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
L=/opt/fd1t/fix_blockers/logs/heldout_refresh.log
done_chunks=$(for d in reels_s1/*_c[0-9][0-9][0-9]; do [ -f $d/CHUNK.json ] && basename $d; done | paste -sd,)
# keys.lock: never hash a chunk while reels_decon_junk_loop_v2.sh is compacting it (keys must describe the ORIGINAL chunk)
flock /opt/fd1t/fix_blockers/keys.lock nice -n 19 ionice -c3 $PY code/fix_blockers/heldout_clean_v1.py keys --chunks "$done_chunks" >> $L 2>&1 || exit 1
nice -n 19 ionice -c3 $PY code/fix_blockers/heldout_clean_v1.py clean >> $L 2>&1 || exit 1
rm -rf reels_s1/heldout_v1.new && cp -r fix_blockers/heldout_v1 reels_s1/heldout_v1.new || exit 1
[ -d reels_s1/heldout_v1 ] && mv reels_s1/heldout_v1 reels_s1/heldout_v1.prev_$(date -u +%Y%m%dT%H%M)
mv reels_s1/heldout_v1.new reels_s1/heldout_v1 && echo "$(date -u +%FT%TZ) INSTALLED reels_s1/heldout_v1 ($(ls reels_s1/heldout_v1/*.jsonl | wc -l) files)" >> $L
