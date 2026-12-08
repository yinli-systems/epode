#!/bin/bash
# q11–q13 跑完以后跑 q14（长时长 LR / 宽深排序）。
cd /opt/pretrain_next/arch
until grep -q CHAIN_DONE logs/chain_q11_q13.out; do sleep 60; done
bash queue_proxy2.sh queues/q14_long_horizon.txt
echo "$(date -u +%FT%TZ) CHAIN14_DONE"
