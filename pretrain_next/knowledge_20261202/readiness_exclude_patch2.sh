# readiness_exclude_patch2.sh (2026-12-02 18:55Z): LAUNCH_EXCLUDE also applies to Q1 (compacted+verified) and Q2 (held-out coverage),
# which loop over every chunk dir rather than the make_mix list. Excluded chunks are appended after launch (new MIX + RESUME=1).
cd /opt/fd1t; F=code/fix_blockers/launch_readiness_check.sh
grep -q 'LAUNCH_EXCLUDE,"' $F || { cp $F $F.bak_pre_launchexclude2_20261202
  sed -i 's#case $c in synth_v_c\*|web_misc_c\*) continue;; esac#case $c in synth_v_c*|web_misc_c*) continue;; esac; case ",$LAUNCH_EXCLUDE," in *",$c,"*) continue;; esac#' $F
  sed -i 's#miss=0; for d in reels_s1/\*_c\[0-9\]\[0-9\]\[0-9\]; do \[ -f $d/CHUNK.json \] || continue; k=#miss=0; mlist=""; for d in reels_s1/*_c[0-9][0-9][0-9]; do [ -f $d/CHUNK.json ] || continue; case ",$LAUNCH_EXCLUDE," in *",$(basename $d),"*) continue;; esac; k=#' $F
  sed -i 's#{ \[ -f $k \] \&\& \[ ! $k -nt reels_s1/heldout_v1 \]; } || miss=$((miss + 1)); done#{ [ -f $k ] \&\& [ ! $k -nt reels_s1/heldout_v1 ]; } || { miss=$((miss + 1)); mlist="$mlist $(basename $d)"; }; done#' $F
  sed -i 's#chunks not yet covered: $miss"#chunks not yet covered: $miss${mlist:+ ($mlist )}"#' $F; }
grep -c LAUNCH_EXCLUDE $F
LAUNCH_EXCLUDE=nemohq_c013,zh_c023,zh_syn_c000 bash $F 2>&1 < /dev/null | grep -E "^Q1|^Q2|ALL_DATA|STRICT \(" | cut -c1-260
