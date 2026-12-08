#!/bin/bash
# b300_offload_prep_evalpod.sh.
# Step-4000 eval runs on GPU 0 only (the other GPUs are the other project's). The idle B300 (pod vm9) takes over the units GPU 0 has not
# started yet. Here: (1) pre-claim those units (+ the math probe) so GPU 0's worker skips them; (2) cancel MY queued RESUME job (exact PID,
# verified, logged) so it cannot rerun them here; (3) pack the eval venv + eval datasets + eval code to /workspace/_eval_b300_xfer_20261204/
# (health probe first, one writer, 2 tar.zst files) for the B300 to unpack. Nothing of the other project is touched.
D=/opt/flag_eval; O=$D/results/step_0004000; KL=$D/kills.log; X=/workspace/_eval_b300_xfer_20261204
B3="mmlu5_s1of3 mmlu_cloze5_s0of4 mmlu_cloze5_s1of4 mmlu_cloze5_s2of4 mmlu_cloze5_s3of4 gsm8k_cot8_s0of2 gsm8k_cot8_s1of2 hellaswag0_s0of2 hellaswag0_s1of2 cmmlu0 mbpp_lf3_s0of2 mbpp_lf3_s1of2 humaneval0"
for u in $B3 _math_probe; do mkdir $O/claim/$u 2>/dev/null && echo "pre-claimed $u" || echo "already claimed $u"; done
ls $O/claim | tr '\n' ' '; echo
R=3913850; if ps -o args= -p $R | grep -q "RESUME=1 bash $D/run_step_eval.sh 4000"; then kill $R && echo "$(date -u +%FT%TZ) KILL $R queued RESUME for step 4000 (B300 takes the missing units)" >> $KL && echo "cancelled resume $R"; else echo "resume job $R not found: $(ps -o args= -p $R | cut -c1-80)"; fi
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 )); echo "probe $ms ms"; [ $ms -gt 3000 ] && { echo PROBE_SLOW; exit 1; }
mkdir -p $X /opt/tmp/xfer
tar -C / -cf - opt/omni-tide-20261102/.venv | zstd -q -T16 -3 -o /opt/tmp/xfer/eval_venv.tar.zst
tar -C / -cf - opt/hf_eval/datasets opt/hf_home/modules $(cd / && ls -d opt/flag_eval/*.py opt/flag_eval/*.json opt/flag_eval/*.sh opt/flag_eval/model opt/flag_eval/lm_tasks 2>/dev/null) | zstd -q -T16 -3 -o /opt/tmp/xfer/eval_data_code.tar.zst
ls -la /opt/tmp/xfer/
for f in eval_venv.tar.zst eval_data_code.tar.zst; do timeout 900 cp /opt/tmp/xfer/$f $X/$f && echo "copied $f $(stat -c %s /opt/tmp/xfer/$f) -> $(stat -c %s $X/$f)"; done
echo XFER_PREP_DONE
