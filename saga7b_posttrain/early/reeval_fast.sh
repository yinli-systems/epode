#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $L; VP=/opt/saga_chat/vplug:$CHAT:$HERE
M="deep_frontier_v2 r1_lc r10_cpt32 r11_chat r12_fix m2"
[ -s /opt/chat17/chat_eval/m2_ft.jsonl ] || retry env PYTHONPATH=$VP $PY_VLLM $L/code/chat_eval_ft.py m2_ft $L/hfx/m2 --util 0.30 > $L/eval/m2/chat_ft.log 2>&1
retry $PY_VLLM $L/code/judge_batch.py 0.45 $(for n in $M; do echo ${n}_ft; done) > $L/logs/judge_batch_ft.log 2>&1
for n in $M; do $PY_VLLM $L/code/rep.py /opt/chat17/chat_eval/${n}_ft.jsonl > $L/eval/$n/rep_ft.json 2>/dev/null; done
python3 - >> /workspace/saga_loop/LOG.md <<'PY'
import json, os
J = lambda f: json.load(open(f)) if os.path.exists(f) else {}
mt = lambda j: (j.get('suites', {}).get('mt_bench') or {}).get('mean')
print('## REEVAL_FT results (FastChat temps) vs old T=0.7:')
for n in ['deep_frontier_v2', 'r1_lc', 'r10_cpt32', 'r11_chat', 'r12_fix', 'm2']:
    j2, j3, o2, o3 = J(f'/opt/chat17/chat_eval/judge2_{n}_ft.json'), J(f'/opt/chat17/chat_eval/judge3_{n}_ft.json'), J(f'/opt/chat17/chat_eval/judge2_{n}.json'), J(f'/opt/chat17/chat_eval/judge3_{n}.json')
    rp = J(f'/opt/saga_loop/eval/{n}/rep_ft.json')
    print(f"- {n}: judge2 {o2.get('all')} -> {j2.get('all')} (MT {mt(o2)} -> {mt(j2)}); judge3 {o3.get('all')} -> {j3.get('all')} (MT {mt(o3)} -> {mt(j3)}); loop {rp.get('loop_pct')} trunc {rp.get('trunc_pct')} template {rp.get('template_conv_pct')} signoff {rp.get('signoff_pct')} endq {rp.get('ends_question_pct')}")
PY
for n in $M; do python3 $L/code/summ.py $n > /dev/null; done
python3 $L/code/best.py r1_lc r10_cpt32 r11_chat r12_fix m2 > $L/logs/best_ft.txt 2>/dev/null; logmd "RANKING_FT $(tr '\n' ';' < $L/logs/best_ft.txt)"
logmd "REEVAL_FT_DONE"
