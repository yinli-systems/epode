#!/bin/bash
# speedup agent 2026-12-01 ~15:40: install filter_docs.py 96447e (FD_EARLY_TRUNC + FD_LID_THP, both default off) after
# (a) selftest of the STAGED file on this pod with flags off and on, (b) 20/20 shard equivalence on Epode (verify_filter_r2_epode.sh).
source /opt/fd1t/code/env.sh; cd /opt/fd1t/code; L=/opt/fd1t/logs/speedup_switch.log; S=speedup/stage/filter_docs.py
[ "$(md5sum $S | cut -c1-32)" = 96447ed090ab0a7ba39b2b4a8e6f4c01 ] || { echo "$(date -u +%T) ABORT staged md5" >> $L; exit 1; }
mkdir -p /opt/tmp/spd/st/pipeline; cp $S /opt/tmp/spd/st/pipeline/filter_docs.py; ln -sfn /opt/fd1t/code/pipeline/lib /opt/tmp/spd/st/pipeline/lib; ln -sfn /opt/fd1t/code/pipeline/models /opt/tmp/spd/st/pipeline/models
for X in "FD_EARLY_TRUNC=0 FD_LID_THP=0" "FD_EARLY_TRUNC=1 FD_LID_THP=1"; do
  env FD_FAST_REP=1 FD_FAST_LID=1 $X nice -n 19 $PY /opt/tmp/spd/st/pipeline/filter_docs.py --selftest 2>&1 | tail -1 | grep -q "selftest OK" || { echo "$(date -u +%T) ABORT staged selftest failed ($X)" >> $L; exit 1; }; done
[ "$(md5sum pipeline/filter_docs.py | cut -c1-32)" = 8bae1b8545643348b2e04819c98ce68c ] || { echo "$(date -u +%T) ABORT live md5 changed" >> $L; exit 1; }
cp $S pipeline/filter_docs.py.spdtmp && mv pipeline/filter_docs.py.spdtmp pipeline/filter_docs.py
echo "$(date -u +%T) installed pipeline/filter_docs.py 96447e (staged selftest OK both flag settings; 20/20 Epode shards identical); revert = cp .pre_spd_20261201" >> $L
FD_EARLY_TRUNC=1 FD_LID_THP=1 FD_FAST_REP=1 FD_FAST_LID=1 $PY pipeline/filter_docs.py --selftest 2>&1 | tail -1 >> $L
