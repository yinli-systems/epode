#!/bin/bash
# avg_chain.sh: average of the step 12000/13000/14000 bf16 eval exports
# (equal weights, avg_ckpts.py from the eval pod), pushed to the eval pod as ckpt/avg_12k_13k_14k.pt (NOT step_*.pt, so never pruned and never
# mistaken for a step) and evaluated with the full per-step suite as tag avg12k13k14k (row in SUMMARY_extra.tsv). nice 19 / ionice idle.
set -u; D=/opt/tmp/avg3; L=$D/chain.log; K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -c aes128-gcm@openssh.com -p ${POD_PORT}"; H=root@${POD_IP}
say(){ echo "$(date -u +%T) $*" >> $L; }
until [ -f $D/pull.ok ]; do sleep 20; done; say "12000 pulled ($(stat -c %s $D/step_0012000.pt) bytes)"
cd $D; nice -n 19 ionice -c3 taskset -c 0-21 /opt/te-venv/bin/python avg_ckpts.py $D/avg_12k_13k_14k.pt $D/step_0012000.pt $D/step_0013000.pt $D/step_0014000.pt >> $L 2>&1 || { say AVG_FAIL; exit 1; }
F=$D/avg_12k_13k_14k.pt; SZ=$(stat -c %s $F); M=$(md5sum $F | cut -c1-32); say "averaged: $SZ bytes md5 $M"
until [ "$($K $H "df -B1 --output=avail /opt | tail -1")" -gt $((SZ + 15000000000)) ]; do say "eval pod disk too full, waiting"; sleep 60; done
O=/opt/flag_eval/ckpt/avg_12k_13k_14k.pt; $K $H "fallocate -l $SZ $O.part"
BS=$((64 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 7) / 8 ))
for i in 0 1 2 3 4 5 6 7; do
  ( dd if=$F bs=$BS skip=$((i * PER)) count=$PER iflag=fullblock 2>/dev/null | $K $H "dd of=$O.part bs=$BS seek=$((i * PER)) conv=notrunc iflag=fullblock 2>/dev/null" ) &
done; wait
R=$($K $H "truncate -s $SZ $O.part && md5sum $O.part | cut -c1-32")
[ "$R" = "$M" ] || { say "PUSH md5 mismatch ($R vs $M)"; exit 1; }
$K $H "mv $O.part $O"; say "pushed, md5 ok"
$K $H "cd /opt/flag_eval && CKPT=$O setsid nohup bash run_step_eval.sh avg12k13k14k > /dev/null 2>&1 < /dev/null &" && say "AVG_EVAL_STARTED"
