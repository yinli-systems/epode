#!/bin/bash
# after queue_new.sh: TxT360 non-CC subsets
cd /opt/fd1t; source code/env.sh
while pgrep -f "code/queue_new.sh" > /dev/null; do sleep 120; done
for q in "txt360_pg19 1" "txt360_phil 1" "txt360_pmc 2" "txt360_freelaw 2"; do set -- $q; [ -f logs/qnew_$1.done ] && continue
  nice -n 19 taskset -c 158-161 $PY code/ingest_hf.py run $1 --procs 4 --every $2 > logs/ingest_$1.log 2>&1 && touch logs/qnew_$1.done; done; echo QUEUE_NEW2_DONE
