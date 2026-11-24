#!/bin/bash
# Re-run chat evals with FastChat per-category temperatures for key models; judges + repetition stats; logs a comparison.
set -u; source /opt/saga_loop/code/env.sh; cd $L; VP=/opt/saga_chat/vplug:$CHAT:$HERE
logmd "REEVAL_FT_START (FastChat MT-Bench temps: writing/roleplay 0.7, reasoning/math/coding/extraction 0.0, stem/humanities 0.1)"
for N in deep_frontier_v2 r1_lc r10_cpt32 r11_chat r12_fix m2; do
  [ -s /opt/chat17/chat_eval/${N}_ft.jsonl ] || retry env PYTHONPATH=$VP $PY_VLLM $L/code/chat_eval_ft.py ${N}_ft $L/hfx/$N --util 0.12 > $L/eval/$N/chat_ft.log 2>&1 &
  sleep 75
done; wait
for N in deep_frontier_v2 r1_lc r10_cpt32 r11_chat r12_fix m2; do
  $PY_VLLM $L/code/rep.py /opt/chat17/chat_eval/${N}_ft.jsonl > $L/eval/$N/rep_ft.json 2>/dev/null
  [ -f /opt/chat17/chat_eval/judge2_${N}_ft.json ] || retry $PY_VLLM $L/code/judge.py ${N}_ft 0.40 > $L/eval/$N/judge2_ft.log 2>&1
  [ -f /opt/chat17/chat_eval/judge3_${N}_ft.json ] || retry $PY_VLLM $L/code/judge3.py ${N}_ft 0.40 > $L/eval/$N/judge3_ft.log 2>&1
done
python3 - >> /workspace/saga_loop/LOG.md <<'PY'
import json
print('## REEVAL_FT results (FastChat temps) vs old T=0.7:')
for n in ['deep_frontier_v2','r1_lc','r10_cpt32','r11_chat','r12_fix','m2']:
    J=lambda f: json.load(open(f)) if __import__('os').path.exists(f) else {}
    j2,j3,o2,o3=J(f'/opt/chat17/chat_eval/judge2_{n}_ft.json'),J(f'/opt/chat17/chat_eval/judge3_{n}_ft.json'),J(f'/opt/chat17/chat_eval/judge2_{n}.json'),J(f'/opt/chat17/chat_eval/judge3_{n}.json')
    rp=J(f'/opt/saga_loop/eval/{n}/rep_ft.json')
    mt=lambda j: (j.get('suites',{}).get('mt_bench',{}) or {}).get('mean')
    print(f"- {n}: judge2 {o2.get('all')} -> {j2.get('all')} (MT {mt(o2)} -> {mt(j2)}); judge3 {o3.get('all')} -> {j3.get('all')} (MT {mt(o3)} -> {mt(j3)}); loop {rp.get('loop_pct')} trunc {rp.get('trunc_pct')} template {rp.get('template_conv_pct')} signoff {rp.get('signoff_pct')}")
PY
for N in deep_frontier_v2 r1_lc r10_cpt32 r11_chat r12_fix m2; do python3 $L/code/summ.py $N > /dev/null; done
python3 $L/code/best.py r1_lc r10_cpt32 r11_chat r12_fix m2 > $L/logs/best_ft.txt 2>/dev/null; logmd "RANKING_FT $(tr '\n' ';' < $L/logs/best_ft.txt)"
logmd "REEVAL_FT_DONE"
