#!/bin/bash
# Runs ON the new pod. ship_to_epode.sh SRC GROUP [SRC GROUP ...]: rolling batches of finished norm shards (no clean .fdone here) -> Epode inbox,
# keeping Epode's inbox <= 30 GB; pulls Epode's finished clean shards back into /opt/fd1t/clean and marks them .pulled on Epode.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"; H=root@${POD_IP}
cd /opt/fd1t; mkdir -p logs/ship
while [ ! -f logs/ship.stop ]; do
  used=$($K $H "du -sb /opt/fd1t_e/norm 2>/dev/null | cut -f1"); used=${used:-0}
  free=$($K $H "df -B1 --output=avail /opt | tail -1")
  for pair in "$@"; do S=${pair%:*}; G=${pair#*:}
    for f in norm/$G/$S/part-*.jsonl.zst; do
      [ -f "$f" ] || continue; [ -f "$f.shipped" ] && continue; [ -f clean/$G/$S/$(basename $f).fdone ] && continue
      sz=$(stat -c %s $f)
      [ $((used + sz)) -gt 30000000000 ] && break 2
      [ $free -lt 45000000000 ] && break 2
      nice -n 19 rsync -R -r --size-only -e "$K" $f $H:/opt/fd1t_e/ && touch $f.shipped && used=$((used + sz)) && echo "$(date -u +%T) shipped $f" >> logs/ship/ship.log
      break    # round-robin: one shard per source per pass, so every source gets measured early
    done
  done
  # pull back: decon/text (materialized, decontaminated) + dedup/sig + clean stats; mark .pulled on Epode once all three are here
  nice -n 19 rsync -r --size-only -e "$K" --include '*/' --include 'part-*.jsonl.zst' --include '*.cdone' --exclude '*' $H:/opt/fd1t_e/decon/text/ /opt/fd1t/decon/text/ >> logs/ship/pull.log 2>&1
  nice -n 19 rsync -r --size-only -e "$K" $H:/opt/fd1t_e/dedup/sig/ /opt/fd1t/dedup/sig/ >> logs/ship/pull.log 2>&1
  nice -n 19 rsync -r --size-only -e "$K" $H:/opt/fd1t_e/qs/ /opt/fd1t/qs/ >> logs/ship/pull.log 2>&1
  nice -n 19 rsync -r --size-only -e "$K" --include '*/' --include '*.stats.json' --include '*.fdone' --include '*.info.json' --exclude '*' $H:/opt/fd1t_e/clean/ /opt/fd1t/clean_stats_e/ >> logs/ship/pull.log 2>&1
  nice -n 19 rsync -r --size-only -e "$K" --include '*.info.json' --exclude '*' $H:/opt/fd1t_e/decon/scan/ /opt/fd1t/decon/scan_e/ >> logs/ship/pull.log 2>&1
  for c in $(cd decon/text && find . -name "*.cdone"); do f=${c%.cdone}; g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [ -f dedup/sig/${g}__${s}__${b}.npz ] && [ -f qs/${g}__${s}__${b}.qs.npy ] || continue; [ -f decon/text/$f.pulledmark ] && continue
    $K $H "touch /opt/fd1t_e/clean/$g/$s/$b.pulled" && touch decon/text/$f.pulledmark; done
  sleep 180
done
