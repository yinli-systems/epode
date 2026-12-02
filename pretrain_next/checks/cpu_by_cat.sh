#!/bin/bash
ps -eo pcpu,ni,stat,args --no-headers | awk '$3!~/D/' | awk '{c=$1; n=$2; $1=$2=$3=""; a=$0;
 k="other";
 if(a~/build_reels/)k="build_reels"; else if(a~/torchrun|train_dense1b/)k="1b_train"; else if(a~/filter_docs|nf5|fastpre/)k="filter";
 else if(a~/decon|scan/)k="decon"; else if(a~/sig|neardup|dedup/)k="dedup_sig"; else if(a~/ingest|parquet|hf_|download/)k="ingest";
 else if(a~/verify/)k="verify"; else if(a~/zstd/)k="zstd";
 s[k]+=c; nn[k]=n} END{for(k in s) printf "%-12s %7.0f%% nice=%s\n",k,s[k],nn[k]}' | sort -k2 -nr
ps -eo pcpu,ni,args --sort=-pcpu --no-headers | head -12 | cut -c1-140
