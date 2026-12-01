#!/bin/bash
# runs ON the new pod: offload equivalence test. Ships 2 en_web norm shards that the new pod already filtered/deconned/signed (after the
# 11:49 FD_FAST relaunch) to Epode spd/test, runs 2 workers once (publishing into spd/test/pub, NOT the pulled dirs), then compares
# decompressed decon text md5 + sig arrays with the new pod's own outputs.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"; H=root@${POD_IP}
S="scp -q -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -P ${POD_PORT}"; T=/opt/fd1t_e/spd/test; O=/opt/tmp/spd/equiv; mkdir -p $O
cd /opt/fd1t; source code/env.sh
L="en_web/fineweb_edu_s4/part-data__CC-MAIN-2024-10__000_00049-000.jsonl.zst en_web/fineweb_edu_s4/part-data__CC-MAIN-2024-18__000_00001-000.jsonl.zst"
$K $H "rm -rf $T; mkdir -p $T/inbox/en_web/fineweb_edu_s4"
for f in $L; do $S norm/$f $H:$T/inbox/$f && $K $H "touch $T/inbox/$f.ready"; done
$K $H "cd /opt/fd1t_e/spd; for i in 1 2; do SPD_RUN=$T SPD_PUB=$T/pub SPD_ONCE=1 SPD_WID=t\$i FD_FAST_REP=1 FD_FAST_LID=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 210-211 /opt/pretrain_next/data1t/venv/bin/python code/epode_spd_worker.py > $T/t\$i.out 2>&1 & done; wait; cat $T/logs/*.log"
for f in $L; do g=$(echo $f|cut -d/ -f1); s=$(echo $f|cut -d/ -f2); b=$(basename $f)
  a=$(zstd -dc decon/text/$f | md5sum | cut -c1-32); e=$($K $H "zstd -dc $T/pub/decon/text/$f | md5sum | cut -c1-32")
  sa=$($PY -c "import numpy as n,hashlib;z=n.load('dedup/sig/${g}__${s}__$b.npz');print(hashlib.md5(z['keys'].tobytes()+z['exact'].tobytes()).hexdigest())")
  se=$($K $H "/opt/pretrain_next/data1t/venv/bin/python -c \"import numpy as n,hashlib;z=n.load('$T/pub/dedup/sig/${g}__${s}__$b.npz');print(hashlib.md5(z['keys'].tobytes()+z['exact'].tobytes()).hexdigest())\"")
  echo "$b decon newpod=$a epode=$e $([ $a = $e ] && echo SAME || echo DIFF) | sig newpod=$sa epode=$se $([ "$sa" = "$se" ] && echo SAME || echo DIFF)"
done | tee $O/RESULT.txt
