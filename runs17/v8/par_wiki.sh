#!/bin/bash
# usage: par_wiki.sh W MAIN_PID LOG   finish wiki13_v7:wiki for worker W with one process per source file
W=$1; MAIN=$2; LOG=$3; PY=/opt/omni-tide-20261102/.venv/bin/python; D=/opt/t18/v8/par_$W; mkdir -p $D
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
tr '\0' ' ' < /proc/$MAIN/cmdline | grep -q 'wiki13_v7:wiki' || { echo "PAR_FAIL pid $MAIN is not the build"; exit 1; }
kill $MAIN; sleep 3; kill -0 $MAIN 2>/dev/null && { echo "PAR_FAIL $MAIN still alive"; exit 1; }
echo "PAR killed sequential build $MAIN at $(date -u +%T); done files: $(ls /opt/data28/out/wiki13_v8 | grep -c 'u16$')" >> $LOG
for f in $(ls $(readlink -f /opt/data17/reels65/wiki13_v7)/*.u16); do
  nice -n 10 $PY /opt/t18/v8/build28_par.py $W wiki13_v7:wiki one $f > $D/$(basename $f).log 2>&1 &
done
wait
nice -n 10 $PY /opt/t18/v8/build28_par.py $W wiki13_v7:wiki merge $LOG > $D/merge.log 2>&1
echo "PAR_END rc=$? $(date -u +%T)" >> $D/merge.log
