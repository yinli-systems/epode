#!/bin/bash
# launch_readiness_check.sh - one-shot, READ-ONLY status of the 1T launch DATA preconditions (LAUNCH_PROPOSAL_zh.md §0). fix_blockers 2026-12-01.
# Prints one line per precondition and ALL_DATA_READY=yes|no. Run on the new pod: bash /opt/fd1t/code/fix_blockers/launch_readiness_check.sh
cd /opt/fd1t; PY=/opt/fd1t/venv/bin/python; ok=1
echo "== $(date -u +%FT%TZ)"
# D1-D7 + Q3: make_mix_1t (missing domain -> rc 3, epoch>cap -> rc 2) and the 7-day START check per domain
DAYS=${DAYS:-5}   # >= 5 days per domain at launch
out=$($PY code/fix_blockers/make_mix_1t.py reels_s1 --days-ahead $DAYS --launch-fallback 2>&1 >/dev/null); rc=$?
echo "$out" | sed 's/^/  /'
short=$(echo "$out" | grep -c "START-SHORT")
echo "D1-D7 start check (>=$DAYS days per domain, launch fallbacks on): $([ $short = 0 ] && echo OK || echo "NOT YET ($short lines short/missing)")   make_mix_1t rc=$rc"
[ $short = 0 ] || ok=0
# Q1: every finished chunk of the launch mix compacted (decon v2 + junk) AND verified (verify_reels_fast + exact key check)
n_all=0; n_done=0; todo=""; flags=$(ls fix_blockers/FLAG_* 2>/dev/null | xargs -n1 basename 2>/dev/null | paste -sd,)
for d in reels_s1/*_c[0-9][0-9][0-9]; do [ -f $d/CHUNK.json ] || continue; c=$(basename $d); case $c in synth_v_c*|web_misc_c*) continue;; esac
  n_all=$((n_all + 1)); [ -f fix_blockers/verified/$c.ok ] && n_done=$((n_done + 1)) || todo="$todo $c"; done
echo "Q1 launch-mix chunks compacted+verified: $n_done / $n_all  todo:${todo:- none}  flags: ${flags:-none}"
[ $n_done = $n_all ] && [ -z "$flags" ] || ok=0
# Q2: frozen held-out installed, every finished chunk hashed (dockeys) before the install
if [ -d reels_s1/heldout_v1 ]; then
  miss=0; for d in reels_s1/*_c[0-9][0-9][0-9]; do [ -f $d/CHUNK.json ] || continue; k=fix_blockers/dockeys/$(basename $d).npz
    { [ -f $k ] && [ ! $k -nt reels_s1/heldout_v1 ]; } || miss=$((miss + 1)); done
  echo "Q2 heldout_v1 installed ($(ls reels_s1/heldout_v1/*.jsonl | wc -l) files); chunks not yet covered: $miss"; [ $miss = 0 ] || ok=0
else echo "Q2 heldout_v1 NOT installed"; ok=0; fi
# L2/L3: free space target
free=$(df -BG --output=avail /opt | tail -1 | tr -d ' G'); echo "L2 /opt free ${free} GB (target >= 550)"; [ $free -ge 550 ] || ok=0
echo "ALL_DATA_READY=$([ $ok = 1 ] && echo yes || echo no)"
