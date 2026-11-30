#!/bin/bash
# emb_supervisor.sh (new pod): keeps one e5 scorer per GPU running unless /dev/shm/pause_emb_gpu exists.
# Pause protocol (for the trainer): `touch /dev/shm/pause_emb_gpu` -> each scorer exits after its current batch (<~1-2 s), drops the
# unfinished shard (no output) and releases its shared /opt/pretrain_next/.gpu_lock; supervisor waits. `rm /dev/shm/pause_emb_gpu` ->
# scorers restart within ~5 s and resume from the next unscored shard. Scorer python PIDs: /opt/fd1t/logs/emb_gpu{0,1}.pypid.
# Also does not start a scorer if a non-scorer process is on that GPU. Stop supervisor: touch /opt/fd1t/logs/emb_supervisor.stop
cd /opt/fd1t; source code/env.sh; F=/dev/shm/pause_emb_gpu
while [ ! -f logs/emb_supervisor.stop ]; do
  if [ ! -f $F ]; then
    for g in 0 1; do
      P=$(cat logs/emb_gpu$g.pypid 2>/dev/null); [ -n "$P" ] && kill -0 $P 2>/dev/null && continue
      others=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | grep -v -x -f <(cat logs/emb_gpu0.pypid logs/emb_gpu1.pypid 2>/dev/null) | wc -l)
      [ "$others" -gt 0 ] && continue
      C0=$((128+14*g))
      setsid flock -s /opt/pretrain_next/.gpu_lock nice -n 19 taskset -c $C0-$((C0+13)) env TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
        $PY code/emb_score.py --root /opt/fd1t --head emb/head_e5b.pkl --model intfloat/multilingual-e5-base --max-len 512 --bs 512 --gpu $g --ngpu 2 --workers 13 --in-dir ${IN_DIR:-decon/text} --out-dir ${OUT_DIR:-qs_emb} $( [ -n "$SOURCES" ] && echo --sources $SOURCES ) \
        >> logs/emb_gpu$g.log 2>&1 < /dev/null &
      sleep 3; pgrep -n -f "code/emb_score.py --root /opt/fd1t .* --gpu $g " > logs/emb_gpu$g.pypid
    done
  fi
  sleep 5
done
