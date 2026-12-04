#!/bin/bash
# export_step3000_b300.sh (pod vm9; 2026-12-04 03:15 Dubai): bring the step-3000 pair shards from /workspace (read only, probe first, one
# stream) to local /opt/tmp/run3000, export the eval checkpoint (export_eval_ckpt.py), then run the CMMLU cloze eval on it (trend vs step 4000).
set -u; L=/opt/flag_eval/results/cmmlu_cloze/export3000.log; W=/workspace/flagship_1t_ckpt/flagship_1t_run; T=/opt/tmp/run3000; mkdir -p $T
for r in 0 1; do
  t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
  [ $ms -gt 5000 ] && { echo "$(date -u +%T) probe slow $ms ms, abort" >> $L; exit 1; }
  f=step_0003000.pt.rank$r.pt; cp $W/$f $T/$f.part && mv $T/$f.part $T/$f; echo "$(date -u +%T) copied $f rc=$? (probe $ms ms)" >> $L
done
/opt/te-venv/bin/python /opt/flag_eval/export_eval_ckpt.py $T/step_0003000.pt /opt/flag_eval/ckpt/step_0003000.pt >> $L 2>&1; echo "$(date -u +%T) export rc=$?" >> $L
until ! pgrep -f "run_cmmlu_cloze.sh 4000" >/dev/null; do sleep 20; done
bash /opt/flag_eval/run_cmmlu_cloze.sh 3000; echo "$(date -u +%T) EXPORT3000_CLOZE_DONE" >> $L
