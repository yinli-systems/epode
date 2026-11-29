#!/bin/bash
# local helper: copy expert_transplant/code/ to the Epode pod (/opt/pretrain_next/expert_transplant/code/); queue files and queue
# runners are NOT pushed (a running queue reads its file line by line: replacing it under a running loop drops lines)
cd "$(dirname "$0")" && COPYFILE_DISABLE=1 tar --no-xattrs -czf - --exclude push.sh --exclude pull.sh --exclude 'queue_*.txt' --exclude 'run_queue*.sh' --exclude __pycache__ . | ../../tools/p_epode.sh 'tar xzf - -C /opt/pretrain_next/expert_transplant/code && echo pushed'
