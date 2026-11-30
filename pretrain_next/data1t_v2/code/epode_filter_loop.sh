#!/bin/bash
# Runs ON the Epode pod (nice 19, <=120 filter workers, CPU only). Inbox /opt/fd1t_e/norm/<g>/<s>/ is filled by ship_to_epode.sh on the new pod.
# Loop: filter_docs (v1.2-fast, identical decisions to v1.2) -> /opt/fd1t_e/clean; finished shards -> /workspace/flagship_data_1t_20261130/clean (single rsync, probe first);
# the new pod pulls clean shards itself and touches <shard>.pulled; shards that are .wsdone + .pulled are deleted locally (only our own files).
E=/opt/fd1t_e; C=/opt/pretrain_next/data1t_v2/code; V=/opt/pretrain_next/data1t/venv/bin/python; WS=/workspace/flagship_data_1t_20261130
mkdir -p $E/logs; cd $E
while [ ! -f $E/logs/stop ]; do
  # 1) one filter_docs instance per pending shard (shards arrive one by one): staging dir with a symlink, --procs 1, <=12 instances (container quota is ~24 CPUs: cpu.max 2380000/100000)
  for f in norm/*/*/part-*.jsonl.zst; do
    [ -f "$f" ] || continue; g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [ -f clean/$g/$s/$b.fdone ] && continue; [ -e stage/$g/$s/$b ] && continue
    while [ $(pgrep -f "filter_docs.py --in stage/" | wc -l) -ge 24 ]; do sleep 15; done
    mkdir -p stage/$g/$s/$b; ln -s $E/$f stage/$g/$s/$b/$b
    nohup nice -n 19 $V $C/pipeline/filter_docs.py --in stage/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/f_${b}.log 2>&1 < /dev/null &
  done
  for d in stage/*/*/*; do [ -d "$d" ] || continue; b=$(basename $d); g=$(echo $d | cut -d/ -f2); s=$(echo $d | cut -d/ -f3)
    [ -f clean/$g/$s/$b.fdone ] && ! pgrep -f "filter_docs.py --in $d " >/dev/null && rm -rf $d logs/f_${b}.log; done
  # 2) copy finished clean shards to /workspace (one rsync, probe first)
  t0=$(date +%s); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null; dt=$(( $(date +%s) - t0 ))
  if [ $dt -le 5 ]; then
    find clean -name "part-*.jsonl.zst.fdone" | while read m; do f=${m%.fdone}; [ -f $f.wsdone ] && continue
      nice -n 19 timeout 1800 rsync -r --size-only --no-perms --no-owner --no-group --inplace -R $f $f.fdone $f.stats.json $WS/ 2>>logs/ws_rsync.err && touch $f.wsdone
    done
  else echo "$(date -u +%T) ws probe slow ${dt}s" >> logs/loop.log; fi
  # 3) delete shards that are safely on /workspace AND pulled by the new pod
  find clean -name "part-*.jsonl.zst.pulled" | while read m; do f=${m%.pulled}; [ -f $f.wsdone ] || continue
    rel=${f#clean/}; rm -f norm/$rel $f; : > $f.deleted; done
  sleep 120
done
