#!/bin/bash
# x_exp.sh '命令'  —— 直连实验 pod，不走 RunPod 代理。
exec ssh -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 root@${POD_IP} "$1"
