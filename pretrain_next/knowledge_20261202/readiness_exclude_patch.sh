# readiness_exclude_patch.sh (2026-12-02 17:55Z): optional LAUNCH_EXCLUDE=c1,c2 for launch_readiness_check.sh -> passed to every
# make_mix_1t.py call as --exclude. Default (unset) = unchanged behaviour. Purpose: freeze the launch set once every chunk of every domain
# that exists at the cut-off is verified; chunks the packing lanes build after that are appended at the first restart (LAUNCH_PROPOSAL §追加).
cd /opt/fd1t; F=code/fix_blockers/launch_readiness_check.sh
grep -q LAUNCH_EXCLUDE $F || { cp $F $F.bak_pre_launchexclude_20261202
  sed -i 's#make_mix_1t.py reels_s1 --days-ahead \$DAYS#make_mix_1t.py reels_s1 --days-ahead $DAYS ${LAUNCH_EXCLUDE:+--exclude $LAUNCH_EXCLUDE}#g' $F; }
grep -c 'LAUNCH_EXCLUDE' $F; bash $F 2>&1 < /dev/null | grep -E "^Q1|STRICT \(" | cut -c1-120
