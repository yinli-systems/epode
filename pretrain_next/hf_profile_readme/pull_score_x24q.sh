#!/bin/bash
# main 12-02: Saga 7B base x24q: pull from gateway -> strict convert to HF layout -> score main_v2 + Paloma (GPU1, gpu lock). Never touches /workspace.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p <PORT>"; H=root@${POD_IP}
M=/opt/pretrain_next/evalsci/models; L=$M/x24q.log; SG=/opt/saga_math/init/Saga-7B-Instruct_mix07
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
until $K $H "grep -q X24Q_DONE /opt/ws_pull/x24q.log"; do sleep 60; done
mkdir -p $M/x24q_native; rsync -r --size-only -e "$K" $H:/opt/ws_pull/x24q/x24q.f16.pt $M/x24q_native/ >> $L 2>&1; echo "$(date -u +%T) pulled rc=$? $(ls -la $M/x24q_native/x24q.f16.pt)" >> $L
/opt/omni-tide-20261102/.venv/bin/python $M/x24q_to_hf.py $M/x24q_native/x24q.f16.pt $SG $M/saga7b_base >> $L 2>&1 || { echo CONVERT_FAIL >> $L; exit 1; }
export PY=/opt/omni-tide-20261102/.venv/bin/python GPU=1; S=/opt/pretrain_next/evalsci/valsuite/main_eval/score_main_eval.sh
for SUITE in main_v2 paloma_val_v1; do export SUITE
  flock /opt/pretrain_next/.gpu_lock bash $S saga7b_base $M/saga7b_base --hf-code $SG --eot-token "<|eot|>" --end-token "<|reserved_0|>" >> $L 2>&1
  echo "$(date -u +%T) $SUITE saga7b_base rc=$?" >> $L
done; echo X24Q_SCORED >> $L
