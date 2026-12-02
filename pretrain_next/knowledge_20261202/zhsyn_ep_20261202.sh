cd /opt/fd1t; M=code/fix_blockers/make_mix_1t.py
grep -q "^FIXED_EP.*zh_syn" $M || { cp $M $M.bak_pre_zhsyn_20261202
  sed -i 's/^FIXED_EP = dict(fwedu4=2.95, fwedu5=1.0, wiki=3.0)   #/FIXED_EP = dict(fwedu4=2.95, fwedu5=1.0, wiki=3.0, zh_syn=1.0)   # zh_syn=1.0: synthetic Chinese Cosmopedia textbooks seen once (2026-12-02 17:45Z).Z/' $M; sed -i 's/seen once (2026-12-02 17:45Z).Z/seen once (2026-12-02 17:45Z)./' $M; }
grep -n "^FIXED_EP" $M | cut -c1-160; /opt/fd1t/venv/bin/python $M reels_s1 --days-ahead 5 > /dev/null 2>&1 < /dev/null; echo strict_rc=$?
