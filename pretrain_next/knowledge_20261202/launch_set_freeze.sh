#!/bin/bash
# launch_set_freeze.sh (2026-12-02 19:00Z): the launch set = the 98 chunks that were compacted+verified when nemohq_c012 passed
# (18:47Z), written once to fix_blockers/LAUNCH_SET_FROZEN.txt. Everything built after that (nemohq_c013, zh_c023, zh_syn_c000,
# fwedu4_c011, zh_c024, FineWiki / Cosmopedia chunks ...) is appended after launch (new MIX + RESUME=1).
# usage: launch_set_freeze.sh freeze   (once)   |   launch_set_freeze.sh exclude   -> prints LAUNCH_EXCLUDE for the readiness check / make_mix
cd /opt/fd1t; F=fix_blockers/LAUNCH_SET_FROZEN.txt
case "$1" in
  freeze) [ -f $F ] && { echo "already frozen: $(wc -l < $F) chunks"; exit 0; }
    for d in reels_s1/*_c[0-9][0-9][0-9]; do c=$(basename $d); [ -f $d/CHUNK.json ] || continue; case $c in synth_v_c*|web_misc_c*) continue;; esac
      case ",nemohq_c013,zh_c023,zh_syn_c000,fwedu4_c011,zh_c024," in *",$c,"*) continue;; esac
      [ -f fix_blockers/verified/$c.ok ] && echo $c; done > $F
    echo "# frozen $(date -u +%FT%TZ) by main: chunks verified when nemohq_c012 passed (18:47Z)" > $F.meta; echo "frozen $(wc -l < $F) chunks";;
  exclude) for d in reels_s1/*_c[0-9][0-9][0-9]; do c=$(basename $d); [ -f $d/CHUNK.json ] || continue; grep -qx $c $F || echo $c; done | paste -sd,;;
esac
