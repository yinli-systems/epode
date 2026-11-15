#!/bin/bash
# New eval pod, 2026-11-15: full suite for va9_t too (v_a 2/3 + 31k 1/6 + 32k 1/6), which beat v_a on every screen
# metric (BPB 0.7574 / 0.7530, dev4 68.36, mmlu_dev 51.67); soup_va9.sh fully evaluates only the lowest-BPB candidate
# (va9_h). Starts after that run (SOUPVA9 full ...). Pseudo step 27960, same evalpod_avg8.sh settings.
D=/opt/t18/soup2728; say() { echo "$(date -u +%T) SOUPVA9 $*" >> $D/soup5.log; }
until grep -q "SOUPVA9 full" $D/soup5.log; do sleep 60; done
q=$D/q_va9_t; mkdir -p $q; ln -f $D/va9_t.f16.pt $D/avg_27960.f16.pt; md5sum < $D/va9_t.f16.pt | cut -c1-32 > $q/avg_27960.f16.pt.md5
cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_va9_t KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27960 27960 >> $D/full_va9_t.log 2>&1
say "full va9_t rc=$? $(tail -1 $D/full_va9_t/summary.jsonl 2>/dev/null)"
