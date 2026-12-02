#!/bin/bash
cd /opt/fd1t
F=$(ls clean/*/finepdfs_edu_en_top35/*.zst | head -1)
echo "FILE $F"
zstd -dc $F | python3 -c '
import sys,json,random
random.seed(7)
L=[json.loads(l) for l in sys.stdin]
print("docs",len(L), "avg_chars", sum(len(d.get("text","")) for d in L)//max(1,len(L)))
for d in random.sample(L,6):
    t=d.get("text","")
    print("-----",len(t))
    print(t[:700].replace("\n"," | "))
    print(" ...END:", t[-200:].replace("\n"," | "))
'
