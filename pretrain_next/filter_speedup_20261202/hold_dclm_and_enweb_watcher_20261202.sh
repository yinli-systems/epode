#!/bin/bash
# 2026-12-02 14:20Z: stop two of my own processes by exact PID, after checking their command lines.
#  - 2195347 ingest_top_edu_20261202.sh (parent only): its running fineweb_edu_s5 ingest child keeps going; the chained dclm_hq2 download
#    (~0.9 GB/s of disk writes) must not start while nemohq_c011 is packing; enweb_c012_fast_20261202.sh starts it when c011 is done.
#  - 2357507 bloom_shm_20261202.sh en_web + its flock child 2357518: replaced by enweb_c012_fast_20261202.sh (same swap, then builds c012).
K=/opt/pretrain_next/dense1b_20261202/KILL_LOG.txt
chk(){ case "$(tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null)" in *"$2"*) kill $1 && echo "$(date -u +%FT%TZ) killed $1 ($2) - $3" >> $K && echo "killed $1";; *) echo "SKIP $1: not $2";; esac; }
chk 2195347 "ingest_top_edu_20261202.sh" "defer dclm_hq2 ingest until nemohq_c011 is packed; fineweb_edu_s5 child left running"
chk 2357518 "flock 9" "flock child of the en_web bloom watcher"
chk 2357507 "bloom_shm_20261202.sh en_web" "replaced by enweb_c012_fast_20261202.sh"
ps -o pid,etime,args -p 2207156 | cut -c1-100
