#!/bin/bash
# sequential ingest of the web-survey P0 sources (one at a time, 4 procs on cores 158-161, nice 19), after DCLM.
cd /opt/fd1t; source code/env.sh
while pgrep -f "ingest_hf.py run dclm_hq" > /dev/null; do sleep 60; done
for q in "finepdfs_edu_en 1" "swallow_math_v2_textbook 1" "swallow_math_v2_qa 1" "swallow_code_v2 3" "openwebmath 1" "mathcode_pile 1" "chinesewebtext2 4" "fineweb2_cmn 4" "cosmopedia_v2 2"; do
  set -- $q; [ -f logs/qnew_$1.done ] && continue
  echo "$(date -u +%T) start $1 every $2"; nice -n 19 taskset -c 158-161 $PY code/ingest_hf.py run $1 --procs 4 --every $2 > logs/ingest_$1.log 2>&1 && touch logs/qnew_$1.done
  df -B1 --output=avail /opt | tail -1 | awk '{ if ($1 < 800e9) { print "LOW DISK, stop"; exit 1 } }' || break
done; echo QUEUE_NEW_DONE
