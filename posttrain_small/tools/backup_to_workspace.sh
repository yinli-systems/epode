# Back up irreplaceable Epode-pod data to /workspace, 8 parallel rsync streams, then verify
# each item by file count + byte count. Destination root: /workspace/epode_pod_backup_20261129/
set -u
DST=/workspace/epode_pod_backup_20261129; mkdir -p $DST; L=$DST/_backup_logs; mkdir -p $L
LIST=/tmp/backup_items.txt; : > $LIST
add(){ echo "$1|$DST/$2" >> $LIST; }
add /opt/epode_release/Saga-7B-Instruct            saga7b/Saga-7B-Instruct_ifrl3
mkdir -p $DST/epode_pairs; for f in /opt/epode_data2/pairs_*; do echo "$f|$DST/epode_pairs/$(basename $f)" >> $LIST; done
for r in ifagg3_note ifaggB_verse mix_ifrl1_canto__antirep_canto_a0.7 antirep_canto ifrl1_canto; do add /opt/epode_runs/$r epode_source_models/$r; done
for d in /root/erag/*; do [ "$(basename $d)" = models ] && continue; add $d other_projects/root_erag/$(basename $d); done
for d in /root/erag/models/*; do add $d other_projects/root_erag/models/$(basename $d); done
for d in /opt/anatomy/*; do [ "$(basename $d)" = models ] && continue; add $d other_projects/opt_anatomy/$(basename $d); done
for d in /opt/anatomy/models/*; do add $d other_projects/opt_anatomy/models/$(basename $d); done
echo "ITEMS $(wc -l < $LIST)"
copy(){ s=${1%%|*}; t=${1#*|}; mkdir -p "$(dirname "$t")"
  if [ -d "$s" ]; then rsync -rl --inplace --no-owner --no-group --no-perms "$s/" "$t/"; else rsync -l --inplace --no-owner --no-group --no-perms "$s" "$t"; fi
  a=$(find "$s" -type f | wc -l)/$(du -sb --apparent-size "$s" | cut -f1); b=$(find "$t" -type f | wc -l)/$(du -sb --apparent-size "$t" | cut -f1)
  [ "$a" = "$b" ] && echo "OK $s $a" || echo "MISMATCH $s src=$a dst=$b"; }
export -f copy
sort -t'|' -k1,1 $LIST | xargs -d '\n' -P 8 -I{} bash -c 'copy "$@"' _ {} > $L/result.txt 2>$L/errors.txt
echo "OK $(grep -c ^OK $L/result.txt) MISMATCH $(grep -c ^MISMATCH $L/result.txt)"
cp $LIST $L/items.txt
grep -q ^MISMATCH $L/result.txt && echo BACKUP_HAS_MISMATCH || echo BACKUP_DONE
