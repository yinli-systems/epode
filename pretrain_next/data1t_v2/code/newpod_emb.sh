#!/bin/bash
# new pod: e5-base scoring on both GPUs (one process per GPU) under /opt/pretrain_next/.gpu_lock (shared lock with the training stack);
# before 08:45 only 4 CPU cores (252-255), nice 19. Stop: touch /opt/fd1t/logs/emb_stop, then kill only these PIDs.
source /opt/fd1t/code/env.sh; CORES=${CORES:-252-255}
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy, not starting"; exit 1; }
for g in 0 1; do
  nohup setsid flock -s /opt/pretrain_next/.gpu_lock nice -n 19 taskset -c $CORES env OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false $PY $C/emb_score.py --root /opt/fd1t \
     --head /opt/fd1t/emb/head_e5b.pkl --model intfloat/multilingual-e5-base --max-len 512 --bs 512 --gpu $g --ngpu 2 > logs/emb_gpu$g.log 2>&1 < /dev/null &
  echo $! > logs/emb_gpu$g.pid
done
