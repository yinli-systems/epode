#!/bin/bash
# speedup agent 2026-12-01 ~15:00: md5-locked install of the flag-gated pipeline files (defaults = old behaviour, byte-identical):
#   filter_docs.py  + FD_EARLY_TRUNC (P3, 7/7 identical, main-approved) + FD_LID_THP (round 2, verification running)
#   decontam.py     + DECON_BITMAP (exact prefilter, 5/5 identical incl. zh/math/code/en_ref)
# Backups *.pre_spd_20261201. Then nf5 -> v5c (exports FD_EARLY_TRUNC=1) via its stop file.
cd /opt/fd1t/code; L=/opt/fd1t/logs/speedup_switch.log
sw() { cur=$1; want_old=$2; new=$3
  [ "$(md5sum $cur | cut -c1-32)" = "$want_old" ] || { echo "$(date -u +%T) ABORT $cur md5 changed" >> $L; return 1; }
  cp -p $cur $cur.pre_spd_20261201 && cp $new $cur.spdtmp && mv $cur.spdtmp $cur && echo "$(date -u +%T) installed $cur md5 $(md5sum $cur | cut -c1-32) (backup .pre_spd_20261201)" >> $L; }
sw pipeline/filter_docs.py 8bae1b8545643348b2e04819c98ce68c speedup/stage/filter_docs.py || exit 1
sw pipeline/decontam.py 3722b7fb979e9f02d7a8c61a54bb5e7c speedup/stage/decontam.py || exit 1
