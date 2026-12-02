#!/bin/bash
# CPU share by job kind (pcpu summed), and which norm sources the filter jobs work on
ps -eo pcpu,args --no-headers | awk '{c=$1; $1=""; a=$0;
 k="other";
 if (a ~ /filter_docs/) k="filter_docs"; else if (a ~ /train_dense1b|torchrun/) k="1b_train"; else if (a ~ /build_reels/) k="build_reels";
 else if (a ~ /dedup|sig|minhash/) k="dedup/sig"; else if (a ~ /decon/) k="decon"; else if (a ~ /heldout/) k="heldout"; else if (a ~ /zstd|zst/) k="zstd";
 else if (a ~ /lm_eval|zh_eval|score_valsuite|dl_zh/) k="eval"; else if (a ~ /verify|compact/) k="verify";
 s[k]+=c} END {for (k in s) printf "%-12s %7.0f%%\n", k, s[k]}' | sort -k2 -rn
echo "--- filter_docs inputs by source:"
ps -eo args --no-headers | grep [f]ilter_docs | grep -o "norm/[a-z_0-9]*/[a-z_0-9]*" | sort | uniq -c
nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null; uptime
ls /opt/fd1t/code/speedup/ | grep -iE "govern|nf5|slot" ; pgrep -fa "governor|nf5" | cut -c1-150 | head
