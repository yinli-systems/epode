#!/bin/bash
# runs ON Epode: start N offload workers (default 10) on CPUs $CPUS (default 200-209), nice 19, FD_* env as the new-pod filter loop.
N=${N:-10}; CPUS=${CPUS:-200-209}; PY=/opt/pretrain_next/data1t/venv/bin/python
export FD_FAST_REP=1 FD_FAST_LID=1 FD_EARLY_TRUNC=${FD_EARLY_TRUNC:-0} DECON_BITMAP=${DECON_BITMAP:-0} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/opt/fd1t_e/spd/tmp
mkdir -p /opt/fd1t_e/spd/tmp
for i in $(seq 1 $N); do SPD_WID=w$i setsid nohup nice -n 19 taskset -c $CPUS $PY /opt/fd1t_e/spd/code/epode_spd_worker.py > /opt/fd1t_e/spd/logs/w$i.out 2>&1 < /dev/null & done
sleep 2; pgrep -fc "epode_spd_worker.py"
