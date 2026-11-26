#!/bin/bash
# KFAST2 checkpoint offload (2026-11-25). Pod M's disk had ~210 GB free at step 1120; the remaining saves (steps 2000-6000, 42.4 GB
# each with optimizer state) plus the gate / final / soup fp16 files need ~282 GB, so the step-5000 save would fail. A full
# checkpoint is moved to /workspace/saga_loop/ckpt/kfast2 only when (a) a newer checkpoint is complete locally (so --resume always
# finds a local file: the trainer resumes from the newest step_*.pt in its output directory), (b) for steps 1000-4000 the gate
# shipper (k_gate_ship2.sh) has already converted it, and (c) no process has it open on its command line. The copy is verified by
# md5 read back from /workspace (retried: geesefs is eventually consistent); only after a matching md5 is the local copy removed.
# No data is lost: every checkpoint stays on /workspace with its .md5. Exits after step 6000 is saved and all older ones are moved.
source /opt/saga_loop/code/env.sh
OUT=$L/runs/kfast2; E=$L/runs/kfast2_eval; W=/workspace/saga_loop/ckpt/kfast2; STEPS=${STEPS:-6000}; mkdir -p $W
LAST=$OUT/$(printf 'step_%07d.pt' $STEPS)
while true; do
  mapfile -t CK < <(ls $OUT/step_*.pt 2>/dev/null | sort)
  for ((i = 0; i < ${#CK[@]} - 1; i++)); do
    F=${CK[$i]}; B=$(basename $F); S=$(echo $B | grep -o '[0-9]\+' | sed 's/^0*//')
    [ -e $F.tmp ] && continue
    [ -e ${CK[$((i + 1))]}.tmp ] && continue
    if [ "$S" -le 4000 ] && [ ! -s $E/kfast2_$S.f16.pt ]; then continue; fi
    pgrep -f "$B" > /dev/null && continue
    LM=$(nice -n 19 ionice -c3 md5sum $F | cut -c1-32); ok=0
    for t in 1 2 3 4 5; do
      nice -n 19 ionice -c3 cp $F $W/$B.part && mv $W/$B.part $W/$B && sync $W/$B   # sync = fsync: geesefs write-back
      sleep 120
      RM=$(nice -n 19 ionice -c3 md5sum $W/$B 2>/dev/null | cut -c1-32)
      [ "$RM" = "$LM" ] && { ok=1; break; }
      logmd "KFAST2_OFFLOAD $B md5 mismatch on try $t ($RM vs $LM), retrying"; sleep 300
    done
    if [ $ok = 1 ]; then
      echo $LM > $W/$B.md5; rm -f $F
      logmd "KFAST2_OFFLOAD $B moved to $W (md5 $LM verified on /workspace), local copy removed; /opt free $(df -h /opt | tail -1 | awk '{print $4}')"
    else
      logmd "KFAST2_OFFLOAD $B FAILED after 5 tries, local copy kept"
    fi
  done
  if [ -s $LAST ] && [ ! -e $LAST.tmp ] && [ $(ls $OUT/step_*.pt | wc -l) -le 1 ]; then logmd "KFAST2_OFFLOAD finished"; break; fi
  sleep 300
done
