#!/bin/bash
# speedup 2026-12-01: FD_JUNK gate. For DOMAIN (+N shards, procs 1 = deterministic order) in a scratch reels root:
#  A0 = build_reels.py.pre_junk (original), A = build_reels_spd.py FD_JUNK=0, B = build_reels_spd.py FD_JUNK=1,
#  REF = A + fix_blockers decon_v2_scan_reels.scan_part (junk candidates) + junk_refine.py + compact_reels_chunk.py --extra (junk only).
#  19:35: every build uses its OWN empty paragraph Bloom (FD1T_PARA_ROOT) - never the shared production /opt/fd1t/dedup_para.
#  Pass: A == A0 (switch off = old) and B == REF token-identical (+ same heldout). Nothing under reels_s1 is read-modified.
D=$1; N=$2; cd /opt/fd1t; source code/env.sh; O=/opt/tmp/spd/jr/$D; rm -rf $O; mkdir -p $O; CORES=${CORES:-186-188}
FD1T_PARA_ROOT=$O/para_A0 nice -n 19 taskset -c $CORES $PY code/build_reels.py.pre_junk_run.py --domain $D --chunk jt --out $O/A0 --procs 1 --max-shards $N > $O/A0.log 2>&1 &
FD1T_PARA_ROOT=$O/para_A FD_JUNK=0 nice -n 19 taskset -c $CORES $PY code/build_reels_spd.py --domain $D --chunk jt --out $O/A --procs 1 --max-shards $N > $O/A.log 2>&1 &
FD1T_PARA_ROOT=$O/para_B FD_JUNK=1 nice -n 19 taskset -c $CORES $PY code/build_reels_spd.py --domain $D --chunk jt --out $O/B --procs 1 --max-shards $N > $O/B.log 2>&1 &
wait
nice -n 19 $PY - $O <<'PY' >> $O/ref.log 2>&1
import sys, glob, os; sys.path.insert(0, "/opt/fd1t/code/fix_blockers"); O = sys.argv[1]
import decon_v2_scan_reels as DV; DV.load_index(); os.makedirs(f"{O}/dv2/jt", exist_ok=True)
for p in sorted(glob.glob(f"{O}/A/jt/part-*.u16")): print(DV.scan_part(("jt", p, f"{O}/dv2", 0)))
PY
FD1T_REELS_ROOT=$O/A nice -n 19 $PY code/fix_blockers/junk_refine.py --chunk jt --dv2 $O/dv2 >> $O/ref.log 2>&1
FD1T_REELS_ROOT=$O/A nice -n 19 $PY code/fix_blockers/compact_reels_chunk.py --chunk jt --extra $O/dv2/jt/JUNK_CONFIRMED.jsonl --out-root $O/REF --min-free-gb 50 >> $O/ref.log 2>&1
cat_md5() { cat $(ls $1/jt/part-*.u16 | sort) | md5sum | cut -c1-32; }
a0=$(cat_md5 $O/A0); a=$(cat_md5 $O/A); b=$(cat_md5 $O/B); r=$(cat_md5 $O/REF)
h0=$(md5sum < $O/A0/heldout/$D.jsonl | cut -c1-32); hb=$(md5sum < $O/B/heldout/$D.jsonl | cut -c1-32)
nj=$(wc -l < $O/dv2/jt/JUNK_CONFIRMED.jsonl); jb=$(grep -o '"junk": [0-9]*' $O/B/jt/CHUNK.json)
echo "$D N=$N A0=$a0 A=$a $([ $a0 = $a ] && echo OFF_IDENTICAL || echo OFF_DIFF) | B=$b REF=$r $([ $b = $r ] && echo JUNK_IDENTICAL || echo JUNK_DIFF) | confirmed=$nj B:$jb | heldout $([ $h0 = $hb ] && echo same || echo diff)" | tee $O/RESULT.txt
