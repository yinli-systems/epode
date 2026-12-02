#!/bin/bash
# main 12-02.
# Phase 1 = list + verify only (no deletion). New pod never touches /workspace; the gateway stats the backup copies.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p <PORT>"; H=root@${POD_IP}
W=/opt/fd1t/logs/norm_cleanup_20261202; mkdir -p $W; cd /opt/fd1t
python3 - > $W/candidates.tsv <<'PY'
import glob, os
for f in sorted(glob.glob("norm/*/*/part-*.jsonl.zst")):
    g, s, b = f.split("/")[1:4]
    if os.path.exists(f"clean/{g}/{s}/{b}.fdone") and not os.path.exists(f + ".tlock"):
        print(f"{f}\t{os.path.getsize(f)}")
PY
echo "$(date -u +%T) candidates $(wc -l < $W/candidates.tsv) bytes $(awk -F'\t' '{s+=$2} END {print s}' $W/candidates.tsv)" >> $W/log
scp -q -P <PORT> -i /opt/fd1t/.ssh/xfer_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no $W/candidates.tsv $H:/opt/tmp/norm_candidates.tsv
$K $H 'python3 - <<PY
import os
B="/workspace/flagship_data_1t_20261130/"
ok=mis=bad=0
with open("/opt/tmp/norm_candidates.tsv") as f, open("/opt/tmp/norm_verified.tsv","w") as o:
    for l in f:
        p,sz=l.rstrip("\n").split("\t")
        try: ws=os.stat(B+p).st_size
        except FileNotFoundError: mis+=1; continue
        if ws==int(sz): o.write(l); ok+=1
        else: bad+=1
print("VERIFY ok",ok,"missing",mis,"size_mismatch",bad)
PY' >> $W/log 2>&1
scp -q -P <PORT> -i /opt/fd1t/.ssh/xfer_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no $H:/opt/tmp/norm_verified.tsv $W/verified.tsv
echo "$(date -u +%T) verified $(wc -l < $W/verified.tsv) bytes $(awk -F'\t' '{s+=$2} END {print s}' $W/verified.tsv)" >> $W/log
awk -F'\t' '{split($1,a,"/"); k=a[2]"/"a[3]; n[k]++; s[k]+=$2} END {for (k in n) printf "%s\t%d files\t%.1f GB\n", k, n[k], s[k]/1e9}' $W/verified.tsv | sort > $W/verified_by_source.txt
echo CHECK_DONE >> $W/log
