#!/bin/bash
# Starts the rerun pass once bench26x has finished its list (BENCH26_DONE) and no bench26x process is left.
O=/opt/t18/bench26
until grep -aq "BENCH26_DONE" $O/run.log && ! pgrep -f "bench26x.sh" >/dev/null; do sleep 60; done
echo "$(date -u +%H:%M:%S) BENCH26 rerun pass starting" >> $O/run.log
exec bash $O/bench26r.sh $O/models26.txt
