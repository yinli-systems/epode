#!/bin/bash
# Mirror pretrain_next/data500b/pipeline/ (code only, not models/calib) to /opt/pretrain_next/data500b/pipeline/ on the new pod.
cd "$(dirname "$0")" && COPYFILE_DISABLE=1 tar czf - --no-xattrs --exclude models --exclude calib --exclude __pycache__ . | ../../tools/p_new.sh 'mkdir -p /opt/pretrain_next/data500b/pipeline && tar xzf - -C /opt/pretrain_next/data500b/pipeline && echo synced'
