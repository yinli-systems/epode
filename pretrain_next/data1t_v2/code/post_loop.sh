#!/bin/bash
# every 20 min: decon + MinHash sig over every group's newly finished clean shards (both steps skip finished shards).
cd /opt/fd1t
while [ ! -f logs/post_loop.stop ]; do
  for G in math zh en_ref code en_web chat; do [ -d clean/$G ] && bash code/post_source.sh $G 16 >> logs/post_$G.log 2>&1; done
  sleep 1200
done
