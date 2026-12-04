#!/bin/bash
# scp_exp.sh 本地文件... 远端目录  —— 直连实验 pod 拷文件
n=$#; dst=${!n}; set -- "${@:1:$((n-1))}"
exec scp -P ${POD_PORT} -i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 "$@" root@${POD_IP}:"$dst"
