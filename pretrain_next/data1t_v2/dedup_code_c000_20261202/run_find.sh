#!/bin/bash
D=/opt/fd1t/fix_blockers/dedup_code_c000_20261202; mkdir -p $D
cd /opt/tmp; nice -n 10 /opt/fd1t/venv/bin/python $D/find_dups.py $D 8 > $D/find.log 2>&1
