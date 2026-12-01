#!/bin/bash
# speedup 2026-12-01 P4 check: neardup_join cluster, original components() vs components_fast (--par-cols 8), with and without
# --frozen-used, on real sigs (group math + group chat with one duplicated chat_smoltalk shard as a twin). keep+cluster arrays must be equal.
cd /opt/fd1t; source code/env.sh; O=/opt/tmp/spd/ct; mkdir -p $O; rm -f $O/RESULT.txt; CORES=186-199
twin=$(ls dedup/sig/chat__chat_smoltalk__*.npz | head -1); tb=$(basename $twin .npz)
# math: a 200-shard subset (full math = 154M docs: hours per original run); chat: all + twin
for G in math chat; do for V in orig fast; do for F in nofrozen frozen; do W=$O/$G/$V/$F
  grep -q CLUSTER_DONE $W.log 2>/dev/null && continue                 # resumable: keep finished runs
  rm -rf $W; mkdir -p $W/sig
  if [ $G = math ]; then L=$(ls dedup/sig/math__*.npz | awk "NR%6==1" | head -200); else L=$(ls dedup/sig/${G}__*.npz); fi
  for f in $L; do ln -s /opt/fd1t/$f $W/sig/; done
  [ $G = chat ] && cp $twin $W/sig/${tb%-000.jsonl.zst}-TWIN-000.jsonl.zst.npz
  A=(); [ $F = frozen ] && A=(--frozen-used "reels_s1/_used/*.txt"); X=""; [ $V = fast ] && X="--par-cols 8"
  s0=$(date +%s); nice -n 19 taskset -c $CORES $PY $C/pipeline/neardup_join_spd.py cluster --work $W --priority code/dedup_priority.txt "${A[@]}" $X > $W.log 2>&1
  echo "$G $V $F $(( $(date +%s) - s0 ))s $(grep CLUSTER_DONE $W.log)" >> $O/times.txt
done; done; done
$PY - <<'PY' >> $O/RESULT.txt
import glob, os, numpy as np
O = "/opt/tmp/spd/ct"
for G in ("math", "chat"):
    for F in ("nofrozen", "frozen"):
        a = sorted(glob.glob(f"{O}/{G}/orig/{F}/keep/*.npz")); b = sorted(glob.glob(f"{O}/{G}/fast/{F}/keep/*.npz"))
        same = [os.path.basename(x) for x in a] == [os.path.basename(x) for x in b] and all(
            (np.load(x)["keep"] == np.load(y)["keep"]).all() and (np.load(x)["cluster"] == np.load(y)["cluster"]).all() for x, y in zip(a, b))
        m1 = open(f"{O}/{G}/orig/{F}/DEDUP_MANIFEST.json").read() == open(f"{O}/{G}/fast/{F}/DEDUP_MANIFEST.json").read()
        print(G, F, "shards", len(a), "keep+cluster IDENTICAL" if same else "DIFFERENT", "manifest", "same" if m1 else "diff")
        if G == "chat":
            for x in a:
                if "TWIN" in x or "smoltalk" in x and x.endswith(os.path.basename(x)):
                    pass
            tw = [x for x in a if "TWIN" in x]
            if tw:
                k = np.load(tw[0])["keep"]; base = tw[0].replace("-TWIN-000.jsonl.zst.npz", "-000.jsonl.zst.npz"); kb = np.load(base)["keep"]
                print("  twin shard kept docs", int(k.sum()), "of", len(k), "| original shard kept", int(kb.sum()), "of", len(kb))
print("DONE")
PY
