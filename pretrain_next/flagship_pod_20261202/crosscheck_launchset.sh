#!/bin/bash
# crosscheck_launchset.sh (runs on the DATA pod; 2026-12-02 20:45Z): before launch on the flagship pod, every chunk of the frozen
# launch set must be there in the exact final form: the flagship pod's reels_done/<c>.ok (written only after a full md5 check against the
# data pod's / backup's list) must equal "final <md5 of the data pod's CHUNK.json>"; heldout_v1 (KF_VAL_DIR) must be byte-identical.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -p ${POD_PORT}"; H=root@${POD_IP}
cd /opt/fd1t; F=fix_blockers/LAUNCH_SET_FROZEN.txt; ok=0; bad=""
$K $H 'cd /opt/flag_setup/reels_done && for f in *.ok; do echo "${f%.ok} $(cat $f)"; done' > /tmp/flag_done.txt
for c in $(cat $F); do s="final $(md5sum < reels_s1/$c/CHUNK.json | cut -c1-32)"
  r=$(grep "^$c " /tmp/flag_done.txt | cut -d" " -f2-); [ "$r" = "$s" ] && ok=$((ok+1)) || bad="$bad $c"; done
echo "launch chunks on flagship pod, final + md5-verified: $ok / $(wc -l < $F)   missing/stale:${bad:- none}"
(cd reels_s1 && find heldout_v1 -type f | sort | xargs md5sum) > /tmp/hv1_local.md5
$K $H "cd /opt/fd1t/reels_s1 && md5sum -c --quiet" < /tmp/hv1_local.md5 > /tmp/hv1_check.txt 2>&1 && echo "heldout_v1: identical ($(wc -l < /tmp/hv1_local.md5) files)" || echo "heldout_v1: DIFFERS ($(grep -c -E 'FAILED|No such' /tmp/hv1_check.txt) files)"
