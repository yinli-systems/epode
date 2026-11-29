#!/bin/bash
# ssh 到新 pod（2×B300，预训练专用）。用法：tools/p_new.sh '命令'   或   tools/p_new.sh 'bash -s' < 脚本
exec ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -p <PORT> -i $HOME/.ssh/id_ed25519 root@${POD_IP} "$@"
