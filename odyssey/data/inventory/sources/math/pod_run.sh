#!/bin/bash
# usage: pod_run.sh script.py [args...]  -> copies the script to the pod's sources/math and runs it there (foreground, 110s cap)
S=/path/to/Epode-Saga7B/pretrain_next/data500b/sources/math
f=$1; shift
scp -q -P <PORT> -i $HOME/.ssh/id_ed25519 -o StrictHostKeyChecking=no $S/$f root@${POD_IP}:/opt/pretrain_next/data500b/sources/math/ || exit 1
sleep 0.6
/path/to/Epode-Saga7B/pretrain_next/tools/p_new.sh "export HF_HOME=/opt/hf_home HF_HUB_DOWNLOAD_TIMEOUT=60 PYTHONPATH=/opt/pretrain_next/data500b/worker_lib; cd /opt/pretrain_next/data500b; timeout ${TMO:-110} venv/bin/python sources/math/$f $*"
