#!/bin/bash
# run_audit.sh NAME N SEED HEAD TAIL  -> audit/en_ref/NAME_sample_SEED.txt (norm sample for reading)
cd /opt/pretrain_next/data500b
PYTHONPATH=worker_lib taskset -c 64-127,192-255 venv/bin/python sources/en_ref/audit_sample.py norm/en_ref/$1 $2 $3 $4 $5 > audit/en_ref/$1_sample_$3.txt 2>&1
echo AUDITDONE >> audit/en_ref/$1_sample_$3.txt
