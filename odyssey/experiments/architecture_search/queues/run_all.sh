#!/bin/bash
# 依次跑 q01b、q02（每个 ROUND 单独拿锁、放锁）。q01 第一轮由旧队列跑（见 q01b 注释）。
cd /opt/pretrain_next/arch
bash queue_proxy.sh queues/q01b_lr_horizon.txt
bash queue_proxy.sh queues/q02_arch.txt
