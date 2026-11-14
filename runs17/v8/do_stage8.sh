#!/bin/bash
# Mix v8, operator side: counts from both pods -> mix_v8.py -> the same mix7b65_v8.env on both -> stage_mix8.sh -> STAGED_OK.
# usage: do_stage8.sh <START step>   (run after every v8 build ended on both pods; the trainers keep running)
ST=$1; [ -n "$ST" ] || { echo "usage: do_stage8.sh START"; exit 1; }
S=$(cd "$(dirname "$0")" && pwd); MIX=$S/mix_v8.py; [ -e $MIX ] || MIX=$S/../../mix_v8.py; W8=$S/stage8_$ST; mkdir -p $W8; cd $W8 || exit 1
K="-i $HOME/.ssh/id_ed25519"; R=/opt/keyframe-v12-20261106
pod() { case $1 in N) echo "-p 41958 root@<HOST>";; M) echo "-p 18064 root@<HOST>";; esac; }
cpo() { case $1 in N) echo "-P 41958";; M) echo "-P 18064";; esac; }
cph() { case $1 in N) echo "root@<HOST>";; M) echo "root@<HOST>";; esac; }
for P in N M; do
  W=$([ $P = N ] && echo 0 || echo 1)
  ssh $K $(pod $P) "pgrep -f '[b]uild28' > /dev/null && echo BUSY; cd /opt/t18/stage_v8 && python3 collect_v8.py $W fwedu4b_28 pg19_28 > collect8_w$W.json && md5sum $R/mix7b65_v7.env | cut -c1-32" > ssh_$P.out || { echo "collect failed on $P"; exit 1; }
  grep -q BUSY ssh_$P.out && { echo "REFUSED: a build28 process still runs on $P"; exit 1; }
  [ "$(tail -1 ssh_$P.out)" = 7d00d4582b81ad2b767bdfbf33e1aa9d ] || { echo "REFUSED: mix7b65_v7.env on $P is not the staged v7"; exit 1; }
  scp -q $K $(cpo $P) $(cph $P):/opt/t18/stage_v8/collect8_w$W.json . || exit 1
done
scp -q $K $(cpo N) $(cph N):$R/mix7b65_v7.env . || exit 1
python3 $MIX collect8_w0.json collect8_w1.json mix7b65_v7.env mix7b65_v8.env mix_v8_report.json $ST 4.0 $S/shared_v7.json || { echo "mix_v8 failed"; exit 1; }
MD5=$(md5 -q mix7b65_v8.env); echo "env md5 $MD5"
for P in N M; do
  W=$([ $P = N ] && echo 0 || echo 1)
  scp -q $K $(cpo $P) mix7b65_v8.env $(cph $P):$R/mix7b65_v8.env || exit 1
  ssh $K $(pod $P) "bash /opt/t18/stage_v8/stage_mix8.sh $W $ST $MD5" | tee stage_$P.out | tail -4
  grep -q STAGE_MIX8_DONE stage_$P.out || { echo "REFUSED: staging failed on $P"; exit 1; }
done
for P in N M; do ssh $K $(pod $P) "touch /opt/t18/stage_v8/STAGED_OK; ls -l --time-style=+%T /opt/t18/stage_v8/STAGED_OK | awk '{print \$6, \$7}'"; done
echo "DO_STAGE8_DONE start $ST md5 $MD5"
