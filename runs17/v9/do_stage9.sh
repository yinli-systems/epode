#!/bin/bash
# Mix v9, operator side.
#   do_stage9.sh mix START    counts from both pods (collect_v9.py) -> mix_v9.py -> mix7b65_v9.env + report (local only)
#   do_stage9.sh stage START  the same env to both pods (md5) -> stage_mix9.sh -> STAGED_OK; refuses unless "mix" ran
# The trainers keep running throughout.
CMD=$1; ST=$2; [ -n "$ST" ] || { echo "usage: do_stage9.sh mix|stage START"; exit 1; }
S="$(cd "$(dirname "$0")" && pwd)"; W9="$S/stage9_$ST"; mkdir -p "$W9"; cd "$W9" || exit 1
K="-i $HOME/.ssh/id_ed25519"; R=/opt/keyframe-v12-20261106; V8MD5=9bb4bacb3bd4b79b59136b332980dd06
NEW="life29 law29 med30 rev30 long30 aqua30 dis30 moral30 yn30 var30"
pod() { case $1 in N) echo "-p 41958 root@<HOST>";; M) echo "-p 18064 root@<HOST>";; esac; }
cpo() { case $1 in N) echo "-P 41958";; M) echo "-P 18064";; esac; }
cph() { case $1 in N) echo "root@<HOST>";; M) echo "root@<HOST>";; esac; }
if [ "$CMD" = mix ]; then
  for P in N M; do
    W=$([ $P = N ] && echo 0 || echo 1)
    ssh $K $(pod $P) "grep -q PULL30_DONE /opt/t18/stage_v9/pull30.log || echo NOTPULLED; cd /opt/t18/stage_v9 && python3 collect_v9.py $W $NEW > collect9_w$W.json && md5sum $R/mix7b65_v8.env | cut -c1-32" > ssh_$P.out || { echo "collect failed on $P"; exit 1; }
    grep -q NOTPULLED ssh_$P.out && { echo "REFUSED: fix data not pulled on $P"; exit 1; }
    [ "$(tail -1 ssh_$P.out)" = $V8MD5 ] || { echo "REFUSED: mix7b65_v8.env on $P is not the staged v8"; exit 1; }
    scp -q $K $(cpo $P) $(cph $P):/opt/t18/stage_v9/collect9_w$W.json . || exit 1
  done
  scp -q $K $(cpo N) $(cph N):$R/mix7b65_v8.env . || exit 1
  [ "$(md5 -q mix7b65_v8.env)" = $V8MD5 ] || { echo "REFUSED: copied v8 env md5"; exit 1; }
  python3 "$S/mix_v9.py" collect9_w0.json collect9_w1.json mix7b65_v8.env "$S/../weak/mix_v9_delta.json" mix7b65_v9.env mix_v9_report.json $ST 4.0 "$S/../v8/shared_v7.json" || { echo "mix_v9 failed"; exit 1; }
  echo "DO_STAGE9_MIX_DONE start $ST md5 $(md5 -q mix7b65_v9.env)"
elif [ "$CMD" = stage ]; then
  [ -s mix7b65_v9.env ] && [ -s mix_v9_report.json ] || { echo "REFUSED: run 'mix' first"; exit 1; }
  MD5=$(md5 -q mix7b65_v9.env); echo "env md5 $MD5"
  for P in N M; do
    W=$([ $P = N ] && echo 0 || echo 1)
    scp -q $K $(cpo $P) mix7b65_v9.env $(cph $P):$R/mix7b65_v9.env || exit 1
    ssh $K $(pod $P) "bash /opt/t18/stage_v9/stage_mix9.sh $W $ST $MD5" | tee stage_$P.out | tail -4
    grep -q STAGE_MIX9_DONE stage_$P.out || { echo "REFUSED: staging failed on $P"; exit 1; }
  done
  for P in N M; do ssh $K $(pod $P) "touch /opt/t18/stage_v9/STAGED_OK; ls -l --time-style=+%T /opt/t18/stage_v9/STAGED_OK | awk '{print \$6, \$7}'"; done
  echo "DO_STAGE9_DONE start $ST md5 $MD5"
fi
