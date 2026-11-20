#!/bin/bash
# data41 chain: wait until dl41b.py verified every Dolmino file, then build the four Dolmino sets in parallel at low
# priority (cosmo41 is built separately). Logs /opt/data41/build41_<set>.log.
cd /opt/data41
until grep -q DL41B_DONE dl41b.log; do sleep 60; done
if grep -q "DL41B_VERIFY.*MISSING" dl41b.log; then echo "$(date -u +%T) CHAIN41 download incomplete; rerun dl41b" >> chain41.log; nice -n 15 /opt/omni-tide-20261102/.venv/bin/python tools/dl41b.py >> dl41b.log 2>&1; fi
grep -q "DL41B_VERIFY.*MISSING" <(tail -n 6 dl41b.log) && { echo "$(date -u +%T) CHAIN41_FAIL download still incomplete" >> chain41.log; exit 1; }
echo "$(date -u +%T) CHAIN41 download verified; building" >> chain41.log
for s in tgsm41 tulum41 metam41 mc2m41; do
  M39_PROCS=12 nice -n 19 /opt/omni-tide-20261102/.venv/bin/python tools/build41.py $s > build41_$s.log 2>&1 &
done
wait
echo "$(date -u +%T) CHAIN41_DONE $(grep -l BUILD41_DONE build41_*.log | wc -l) sets built" >> chain41.log
