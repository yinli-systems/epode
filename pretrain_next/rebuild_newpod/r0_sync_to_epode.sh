#!/bin/bash
# r0_sync_to_epode.sh (2026-12-01, Saga-Reasoning on the Epode pod): push the evaluation stack built on the new pod to Epode, same paths.
# No --delete anywhere; frozen request files that already exist on Epode are never overwritten (--ignore-existing; common ones are md5-equal).
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -p ${POD_PORT} -o StrictHostKeyChecking=no"; H=root@${POD_IP}; L=/opt/saga_math/logs/r0_sync.log
s() { echo "$(date -u +%T) $*" >> $L; }
s start
rsync -a -e "$K" /opt/epode_ev2/code/ev2/ $H:/opt/epode_ev2/code/ev2/ >> $L 2>&1; s "ev2 code rc=$?"
rsync -a --ignore-existing -e "$K" /opt/epode_ev2/requests/ $H:/opt/epode_ev2/requests/ >> $L 2>&1; s "requests rc=$?"
rsync -a -e "$K" /opt/saga_math/code/ $H:/opt/saga_math/code_newpod/ >> $L 2>&1; s "saga_math code rc=$?"
rsync -a -e "$K" /opt/hf_eval /opt/epode_evaldata_math $H:/opt/ >> $L 2>&1; s "hf_eval + evaldata_math rc=$?"
rsync -a -e "$K" --include="*.jsonl" --include="*.json" --include="*.txt" --include="*/" --exclude="*" /opt/saga_math/distill /opt/saga_coder/distill $H:/opt/reason_import/ >> $L 2>&1; s "distill data rc=$?"
rsync -a -e "$K" /opt/saga_coder/code $H:/opt/reason_import/saga_coder_code/ >> $L 2>&1; s "coder code rc=$?"
rsync -a -e "$K" /opt/evalsuite $H:/opt/ >> $L 2>&1; s "evalsuite rc=$?" &
rsync -a -e "$K" /opt/coder_eval/venv /opt/coder_eval/src /opt/coder_eval/pythons /opt/coder_eval/code $H:/opt/coder_eval/ >> $L 2>&1; s "coder_eval rc=$?" &
wait; s "SYNC_DONE"
