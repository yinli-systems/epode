#!/bin/bash
# byte-identical test: original vs fastpre on 6 real shards (20k docs each), one core, temp dirs only
D=/opt/pretrain_next/filter_speedup_20261202; cd /opt/tmp
export FD_FAST_REP=1 FD_FAST_LID=1 FD_EARLY_TRUNC=1 FD_LID_THP=1
S="$(ls /opt/fd1t/norm/en_web/nemotron_cc_v1_hq/*.zst | sed -n '700p;1900p') $(ls /opt/fd1t/norm/en_web/fineweb_edu_s4_old/*.zst | sed -n 400p) $(ls /opt/fd1t/norm/en_web/dclm_hq/*.zst | sed -n 100p) $(ls /opt/fd1t/norm/en_web/nemotron_cc_v2_hq/*.zst | sed -n 100p) $(ls /opt/fd1t/norm/zh/cci3_hq/*.zst | sed -n 300p)"
for m in orig fast; do nice -n 10 taskset -c 238 /opt/fd1t/venv/bin/python $D/equiv_test.py $m /opt/tmp/fpre_eq $S > $D/eq_$m.log 2>&1; done
echo EQ_DONE >> $D/eq_fast.log
