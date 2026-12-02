#!/bin/bash
D=/opt/pretrain_next/dense1b_20261202
M=$D/mix_$(cat $D/current_tag).txt
python3 - "$M" <<'PY'
import sys,json,os,collections
share=collections.Counter()
for item in open(sys.argv[1]).read().strip().split(','):
    c,w=item.split('='); w=float(w)
    j=f"/opt/fd1t/reels_s1/{c}/CHUNK.json"
    if not os.path.exists(j): print("missing",c); continue
    d=json.load(open(j)); tb=d.get("tokens_by_source",{}); T=sum(tb.values()) or 1
    for s,t in tb.items(): share[s]+=w*t/T
S=sum(share.values())
for s,v in share.most_common(): print(f"{s:28s} {100*v/S:6.2f}%")
PY
