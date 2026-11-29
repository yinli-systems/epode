#!/bin/bash
# Every 5 s: busy % of the trainer cores (0-63) and of their hyperthread siblings (128-191, used by other workstreams' CPU jobs).
# usage: cpu_sampler.sh OUT.csv   (killed by the queue at the end of the run)
prev=$(grep '^cpu[0-9]' /proc/stat)
while sleep 5; do
  cur=$(grep '^cpu[0-9]' /proc/stat)
  paste <(echo "$prev") <(echo "$cur") | awk -v t="$(date -u +%T)" '{n=substr($1,4)+0; i1=$5+$6; t1=0; for(k=2;k<=11;k++) t1+=$k; i2=$16+$17; t2=0; for(k=13;k<=22;k++) t2+=$k;
     b=(t2-t1)>0 ? 1-(i2-i1)/(t2-t1) : 0; if(n<64){a+=b;na++} else if(n>=128&&n<192){s+=b;ns++} else {o+=b;no++}}
     END {printf "%s,trainer_cores=%.1f,siblings=%.1f,others=%.1f\n", t, 100*a/na, 100*s/ns, 100*o/no}' >> "$1"
  prev=$cur
done
