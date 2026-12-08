#!/bin/bash
# round 10 chain: remaining 10a jobs, then 10c, then 10b (each run takes the GPU lock separately)
cd /opt/pretrain_next/bench
for j in jobs_r10a2.txt jobs_r10c.txt jobs_r10b.txt; do bash fast_queue2.sh $j; done
bash fast_queue3.sh jobs_r10d.txt
