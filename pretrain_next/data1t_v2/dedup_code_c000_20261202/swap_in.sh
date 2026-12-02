#!/bin/bash
# 把去重后的 code_c000 换进 reels_s1。原 chunk 整目录移到 reels_orig/（不删）。
# 二次压缩的审计链：CHUNK.pre_compaction.json = 去重前的 CHUNK.json；dockeys/code_c000.npz = 去重前各 part 的文档 key；
# _removed_v2/ = 本次删除的 sidecar，所以 verify_compaction_keys.py 能逐文档证明"只删了列出的文档"。第一次压缩的记录保留为 *_stage1。
set -euo pipefail
O=/opt/fd1t/fix_blockers; R=/opt/fd1t/reels_s1; N=$O/reels_clean/code_c000_dedup; ORIG=$O/reels_orig/code_c000_pre_codesrc_dedup_20261202
L=$O/dedup_code_c000_20261202/swap.log; say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
grep -q "^RC=0" $O/dedup_code_c000_20261202/compact.log
[ $(ls $N/part-*.u16 | wc -l) = 40 ] && [ $(ls $N/part-*.removed.npz | wc -l) -ge 1 ] && [ ! -e $ORIG ]
if ps -eo cmd | grep -v grep | grep -qE "reels_s1/code_c000|--chunk code_c000"; then say "ABORT: a process uses reels_s1/code_c000"; ps -eo pid,cmd | grep -v grep | grep -E "reels_s1/code_c000|--chunk code_c000" | tee -a $L; exit 3; fi
cd /opt/fd1t
exec 9> dedup_g/code.reels.lock; flock 9; exec 8> $O/keys.lock; flock 8
say "locks held; swapping"
mkdir -p $O/reels_orig; mv $R/code_c000 $ORIG; mv $N $R/code_c000; say "moved: original -> $ORIG ; dedup copy -> $R/code_c000"
mkdir $R/code_c000/_removed_v2; mv $R/code_c000/part-*.removed.npz $R/code_c000/_removed_v2/
cp -p $ORIG/CHUNK.json $R/code_c000/CHUNK.pre_compaction.json; cp -p $ORIG/CHUNK.pre_compaction.json $R/code_c000/CHUNK.pre_compaction_stage1.json
/opt/fd1t/venv/bin/python - <<PY
import json
n = json.load(open('$R/code_c000/CHUNK.json')); o = json.load(open('$ORIG/CHUNK.json'))
n['compaction_stage1'] = o.get('compaction'); n['compaction']['approval'] = 'Remove from code_c000 (exact duplicates of code_src_c000 stack-edu)'
n['compaction']['stage'] = 2; n['compaction']['sidecars'] = '$R/code_c000/_removed_v2'; n['compaction']['original_moved_to'] = '$ORIG'
json.dump(n, open('$R/code_c000/CHUNK.json', 'w'), indent=1)
PY
mv $O/dockeys/code_c000.npz $O/dockeys/code_c000.stage1_pre.npz
/opt/fd1t/venv/bin/python - <<PY
import glob, sys, numpy as np
sys.path.insert(0, '/opt/fd1t/code/fix_blockers'); from heldout_clean_v1 import part_keys
parts = sorted(glob.glob('$ORIG/part-*.u16')); K, P, S = [], [], []
for i, p in enumerate(parts):
    k, e = part_keys(p); K.append(k); P.append(np.full(len(k), i, np.int32)); S.append(e)
np.savez('$O/dockeys/code_c000.tmp.npz', keys=np.concatenate(K), part=np.concatenate(P), start=np.concatenate(S), nparts=len(parts), complete=True)
PY
mv $O/dockeys/code_c000.tmp.npz $O/dockeys/code_c000.npz; say "dockeys/code_c000.npz = pre-dedup keys (stage-1 keys kept as code_c000.stage1_pre.npz)"
flock -u 8; flock -u 9
/opt/fd1t/venv/bin/python code/fix_blockers/verify_compaction_keys.py --chunk code_c000 > $O/dedup_code_c000_20261202/KEYCHECK.txt 2>&1 && say "KEYCHECK_OK" || say "KEYCHECK_FAIL"
mkdir -p $O/flag_archive_20261202 $O/resolved_flags
[ -f $O/verified/code_c000.ok ] && mv $O/verified/code_c000.ok $O/flag_archive_20261202/code_c000.ok.pre_dedup
[ -f $O/FLAG_code_src_c000 ] && mv $O/FLAG_code_src_c000 $O/resolved_flags/FLAG_code_src_c000.shard_reuse_fixed_by_code_c000_dedup_20261202
say "SWAP_DONE; code_c000 and code_src_c000 go back to the verify loop"
# verify loop v3: the 9-shard ledger overlap is resolved by content (no doc of code_c000 is in code_src_c000 any more), so it no longer fails any chunk
V2=$(pgrep -f "bash code/fix_blockers/reels_verify_loop_v2.sh" | head -1); touch $O/reels_verify_loop_v2.stop
for i in $(seq 1 200); do kill -0 $V2 2>/dev/null || break; sleep 3; done
sed -e "s/ and '\$c' not in ('code_c000','code_src_c000')//" -e 's/reels_verify_loop_v2.stop/reels_verify_loop_v3.stop/' code/fix_blockers/reels_verify_loop_v2.sh > code/fix_blockers/reels_verify_loop_v3.sh
grep -q "code_src_c000" code/fix_blockers/reels_verify_loop_v3.sh && { say "v3 sed failed"; exit 5; }
rm -f $O/reels_verify_loop_v2.stop; setsid nohup bash code/fix_blockers/reels_verify_loop_v3.sh >> $O/logs/reels_verify_loop_v3.out 2>&1 < /dev/null &
say "verify loop v2 (pid $V2) -> v3 started"
