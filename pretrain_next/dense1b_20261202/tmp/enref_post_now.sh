#!/bin/bash
# run the en_ref decon + sig pass now (same commands as newpod_post_loop3.sh) after quarantining the corrupt files
cd /opt/fd1t; source code/env.sh; C=/opt/fd1t/code; L=logs/enref_post_now_20261202.log
echo "$(date -u +%T) start decon en_ref" >> $L
nice -n 19 $PY $C/pipeline/decontam.py scan --index decon/master_index13.npz --in-root clean --groups en_ref --work decon/scan/en_ref --procs 8 --materialize decon/text >> logs/np_decon_en_ref.log 2>&1
echo "$(date -u +%T) decon rc=$?" >> $L
nice -n 19 $PY $C/pipeline/neardup_join.py sig --clean-root decon/text --work dedup --groups en_ref --procs 8 >> logs/np_sig_en_ref.log 2>&1
echo "$(date -u +%T) sig rc=$?" >> $L
echo "$(date -u +%T) stackexchange cdone=$(ls decon/text/en_ref/stackexchange/*.cdone | wc -l) sig=$(ls dedup/sig | grep -c en_ref__stackexchange) finepdfs_edu sig=$(ls dedup/sig | grep -c en_ref__finepdfs_edu)" >> $L
