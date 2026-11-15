#!/bin/bash
# Decay phase v10d (2026-11-15): stage one pod while its trainer keeps running. Nothing a running process reads changes:
#   mix7b65_v10d.env  new file (copied here beforehand, md5 given); every domain must have reels here; opened once with the
#                     trainer's own reader on the CPU
#   launch_7b.sh      one line: DECAY=${KF_DECAY_STEPS:-$((STEPS / 5))}  (default unchanged; new inode via mv, old kept as
#                     launch_7b.sh.bak_20261115; the trainer is a python process and does not read this file)
#   run18_v13.sh      = run18_v12.sh with KF_STEPS=<total> KF_DECAY_STEPS=<D> KF_STOP=<total> KF_ANNEAL_TO=<LR at S0> and
#                     the decay mix file. The launcher's "stable" branch runs with the decay mix as KF_MIX, so sync v6
#                     (attach, relay, pacing) is exactly the tested path; the LR factor falls linearly from 1 at S0 to
#                     0.1 at <total> (omni_lr_schedule wsd), the stable anneal ends at S0 (continuous LR).
# usage: stage_v10d.sh <worker 0|1> <S0> <total> <anneal_to> <md5 of mix7b65_v10d.env>
W=$1; S0=$2; TOT=$3; ATO=$4; MD5=$5; R=/opt/keyframe-v12-20261106; cd $R || exit 1; T=/opt/data17/reels65; G=/opt/t18/stage_v10
D=$((TOT - S0)); [ $D -gt 0 ] || { echo "REFUSED: bad steps"; exit 1; }
[ -n "$MD5" ] && [ "$(md5sum mix7b65_v10d.env 2>/dev/null | cut -c1-32)" = "$MD5" ] || { echo "REFUSED: mix7b65_v10d.env missing or md5 differs"; exit 1; }
. ./mix7b65_v10d.env; miss=0
for d in $(echo "$KF_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do
  ls $T/$d/*.u16 > /dev/null 2>&1 || { echo "MISSING DOMAIN $d"; miss=1; continue; }
  [ -e reels_7b65/$d ] || ln -s $T/$d reels_7b65/$d; done; [ $miss = 0 ] || exit 1   # same link the launcher makes
[ "$KF_MIX" = "$KF_DECAY_MIX" ] || { echo "REFUSED: the two mixes of the decay file differ"; exit 1; }
CUDA_VISIBLE_DEVICES= nice -n 19 /opt/omni-tide-20261102/.venv/bin/python -c "
import sys; sys.path.insert(0, '$R'); from kf12_reels import MixedReels
r = MixedReels('$T', sys.argv[1], 4096, 1); x = r.next(4)
print('reader ok:', len(r.domains), 'domains', round(r.tokens / 1e9, 2), 'B tokens; sample batch', tuple(x.shape))" "$KF_MIX" || { echo "REFUSED: reader failed"; exit 1; }
CUDA_VISIBLE_DEVICES= nice -n 19 /opt/omni-tide-20261102/.venv/bin/python mix13.py reels_7b65 "$KF_MIX" > $G/mix13_out.txt 2>&1 && [ -s $G/mix13_out.txt ] || { echo "REFUSED: mix13.py failed: $(tail -1 $G/mix13_out.txt)"; exit 1; }
if ! grep -q 'DECAY=${KF_DECAY_STEPS:-$((STEPS / 5))}' launch_7b.sh; then
  [ "$(grep -c 'DECAY=$((STEPS / 5));' launch_7b.sh)" = 1 ] || { echo "REFUSED: launch_7b.sh has no single DECAY line"; exit 1; }
  cp -p launch_7b.sh launch_7b.sh.bak_20261115
  sed 's|DECAY=$((STEPS / 5));|DECAY=${KF_DECAY_STEPS:-$((STEPS / 5))};|' launch_7b.sh > launch_7b.sh.new
  bash -n launch_7b.sh.new && [ "$(diff launch_7b.sh launch_7b.sh.new | grep -c '^[<>]')" = 2 ] || { echo "REFUSED: launcher patch check failed"; rm -f launch_7b.sh.new; exit 1; }
  chmod --reference=launch_7b.sh launch_7b.sh.new; mv launch_7b.sh.new launch_7b.sh
fi
sed -e "s#KF_STEPS=71500 #KF_STEPS=$TOT KF_DECAY_STEPS=$D KF_STOP=$TOT #" -e "s#KF_ANNEAL_TO=6e-4 #KF_ANNEAL_TO=$ATO #" -e "s#mix7b65_v9.env#mix7b65_v10d.env#g" \
    -e "2s/.*/# Decay phase from step $S0 (2026-11-15): decay mix v10d (mix_v10d.py), $D steps to $TOT; LR $ATO at $S0 (end of the stable anneal), linear to a tenth of it at $TOT./" \
    runs17/run18_v12.sh > runs17/run18_v13.sh
bash -n runs17/run18_v13.sh && [ "$(grep -c "KF_STEPS=$TOT KF_DECAY_STEPS=$D KF_STOP=$TOT KF_LR=1.0e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=26000 KF_ANNEAL_TO=$ATO KF_MIX_ENV=\$R/mix7b65_v10d.env" runs17/run18_v13.sh)" = 1 ] \
  && [ "$(diff runs17/run18_v12.sh runs17/run18_v13.sh | grep -c '^[<>]')" = 4 ] || { echo "REFUSED: run18_v13.sh check failed"; exit 1; }
# the command line the launcher would build (dry: same arithmetic as launch_7b.sh)
echo "$S0 $TOT $D $ATO $MD5 $(md5sum launch_7b.sh runs17/run18_v13.sh | cut -c1-10 | tr '\n' ' ')" > $G/STAGED_OK
echo "$(cat $G/STAGED_OK) STAGE_V10D_DONE worker $W"
