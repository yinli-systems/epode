cd /opt/fd1t; M=code/fix_blockers/make_mix_1t.py
grep -q "wiki=3.0" $M || { cp $M $M.bak_pre_wikiep_20261202
  sed -i 's/^FIXED_EP = dict(fwedu4=2.95, fwedu5=1.0)   # /FIXED_EP = dict(fwedu4=2.95, fwedu5=1.0, wiki=3.0)   # wiki=3.0: 2026-12-02 17:20Z (knowledge audit; was 1.82 token-weighted). /' $M; }
grep -n "^FIXED_EP" $M | cut -c1-200
/opt/fd1t/venv/bin/python $M reels_s1 --days-ahead 7 2>&1 >/dev/null < /dev/null | grep -E "^ref " | cut -c1-150; /opt/fd1t/venv/bin/python $M reels_s1 --days-ahead 7 > /dev/null 2>&1 < /dev/null; echo strict_rc=$?
