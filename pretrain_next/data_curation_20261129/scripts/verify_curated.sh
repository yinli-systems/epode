#!/bin/bash
# verify_curated.sh LOG -> verify_report.tsv : list curated tree, compare to decon log (size; sha256 for >=64MiB). 1 process.
R=/workspace/epode_data_curated_20261129; O=/opt/pretrain_next/data_curation_20261129
probe(){ while :; do s=$(date +%s%N); timeout -s KILL 10 head -c 1000000 /workspace/saga_records_20261128/filelist.txt >/dev/null && [ $(( ($(date +%s%N)-s)/1000000 )) -lt 5000 ] && return; sleep 300; done; }
probe; timeout 1800 find $R -type f -printf '%P\t%s\n' > $O/curated_list.tsv
/opt/vllm-venv/bin/python - "$1" <<'PY' > $O/verify_todo.tsv
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r.get('status')=='OK': print(f"{r['dst']}\t{r['bytes']}\t{r['sha256']}")
PY
while IFS=$'\t' read -r d b h; do
  f=$R/$d; s=$(stat -c %s "$f" 2>/dev/null || echo -1)
  if [ "$s" != "$b" ]; then echo -e "SIZE_MISMATCH\t$d\t$b\t$s"; continue; fi
  if [ "$b" -ge 67108864 ]; then probe; x=$(timeout 1800 sha256sum "$f" | cut -c1-64); [ "$x" = "$h" ] && echo -e "OK_SHA\t$d\t$b" || echo -e "SHA_MISMATCH\t$d\t$b"; else echo -e "OK_SIZE\t$d\t$b"; fi
done < $O/verify_todo.tsv > $O/verify_report.tsv
echo VERIFY_DONE
