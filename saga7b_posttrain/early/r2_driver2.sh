#!/bin/bash
# waits for r1 eval, then: teacher -> student (r1_lc if not regressed, else baseline) -> RM -> pairs
set -u; source /opt/saga_loop/code/env.sh; W=$L/data/r2; cd $CHAT
until grep -q EV_DONE $L/logs/ev_r1_lc.log 2>/dev/null; do sleep 20; done
bash $L/code/ev2.sh r1_lc $L/runs/r1_lc/step_000300.pt > $L/logs/ev2_r1_lc.log 2>&1
while pgrep -f "saga_loop/code/ev|lc_train.py|saga_deep_train" >/dev/null; do sleep 30; done
logmd "R2_GEN_START"
S=$(python3 - <<'PY'
import json
try:
    r=json.load(open('/opt/saga_loop/eval/r1_lc/summary.json'))
    ok = r.get('avg8',0)>=69.8 and r.get('if_ps',0)>=55 and r.get('gsm8k_cot:exact_match:strict-match',0)>=51
    print('r1_lc' if ok else 'deep_frontier_v2')
except Exception: print('deep_frontier_v2')
PY
)
echo $S > $W/student_model; logmd "R2 student model = $S"
# teacher (0.30) and student (0.13) in parallel to fill the GPU
[ -s $W/teacher.jsonl ] || (UTIL=0.30 retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/r2_gen.py teacher $W > $L/logs/r2_teacher.log 2>&1) &
sleep 180
[ -s $W/student.jsonl ] || (UTIL=0.13 retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/r2_gen.py student $W $L/hfx/$S > $L/logs/r2_student.log 2>&1) &
wait
logmd "R2_TEACHER_STUDENT_DONE"
[ -s $W/rm.json ] || $PY_VLLM $L/code/r2_gen.py rm $W > $L/logs/r2_rm.log 2>&1
$PY_VLLM $L/code/r2_gen.py pairs $W > $L/logs/r2_pairs.log 2>&1
logmd "R2_GEN_DONE $(tail -1 $L/logs/r2_pairs.log)"
