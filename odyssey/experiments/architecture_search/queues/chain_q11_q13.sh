#!/bin/bash
# 等 q10 跑完（QUEUE_DONE），再依次跑 q11、q12、q13（LR 3e-3：q10 第 1000 步 stable 时 3e-3 与 6e-3 持平（1.2516 / 1.2509），1.5e-3 差 0.019；
# 时长越长最优 LR 越低（postmortem F1），所以取两者中较低的 3e-3。H1000/H2000 衰减终点出来后在 README §3 复核）。
cd /opt/pretrain_next/arch
until grep -q QUEUE_DONE logs/queue2_q10.out; do sleep 60; done
for q in q11_width q12_gran_shared q13_attn_tech; do bash queue_proxy2.sh queues/$q.txt; done
echo "$(date -u +%FT%TZ) CHAIN_DONE"
