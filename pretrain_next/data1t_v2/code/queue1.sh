#!/bin/bash
# wave 1 (public, no HF token needed). <=4 sources at once x 16 procs.
cd /opt/fd1t; mkdir -p logs
run() { nohup setsid bash /opt/fd1t/code/run_source.sh "$@" > logs/src_$1.log 2>&1 < /dev/null & echo $! > logs/src_$1.pid; }
run fineweb_edu_s4 en_web 24
run finemath_4plus math 8; run infiwebmath_4plus math 8
run megamath_web_pro math 12
run fwedu_zh_v21_45 zh 16
run wiki_zh zh 6; run wiki_en en_ref 12
run stackv2_edu code 16
