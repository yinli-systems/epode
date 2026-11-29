#!/bin/bash
# local helper: copy small result/log files back from the pod (results/, logs/; no tensors, no checkpoints)
cd "$(dirname "$0")/.." && ../tools/p_epode.sh 'cd /opt/pretrain_next/expert_transplant && tar czf - --exclude="*.pt" results logs' | tar xzf - && echo pulled
