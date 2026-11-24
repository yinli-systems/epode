#!/bin/bash
# replaces the R8 control + m2 chain: after R11 eval -> R12 targeted data (teacher, verified/judged) -> R12 SFT from r11 -> eval -> m2 merge -> eval -> final ranking
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q EV_DONE $L/logs/ev_r11_chat.log 2>/dev/null; do sleep 20; done
python3 $L/code/summ.py r11_chat >> /workspace/saga_loop/LOG.md; logmd "R11_EVAL_DONE"
logmd "R12_DATA_START"
[ -s $L/data/r12_sft.jsonl ] || retry $PY_VLLM $L/code/r12_data.py $L/data/r12_sft.jsonl > $L/logs/r12_data.log 2>&1
until grep -q RAG_BUILD_DONE $L/logs/rag_build.log; do sleep 20; done
[ -s $L/data/r12_rag.jsonl ] || retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/r12_rag.py $L/data/r12_rag.jsonl > $L/logs/r12_rag.log 2>&1
logmd "R12_RAG_DONE $(tail -1 $L/logs/r12_rag.log | cut -c1-200)"
logmd "R12_DATA_DONE $(grep -E 'kept|R12_DATA' $L/logs/r12_data.log | tr '\n' ' ' | cut -c1-300)"
[ -f $L/data/pack_r12_16k/meta.json ] || $PY_TRAIN $L/code/lpack2.py $L/code/src_r12.json $L/data/pack_r12_16k --seq 16384 --workers 96 > $L/logs/pack_r12.log 2>&1
export LC_THETA_G=1000000 EV_THETA_G=1000000
bash $L/code/train_eval3.sh r12_fix lc16k $L/runs/r10_cpt32/step_000420.pt $L/data/pack_r12_16k 110 1e-5
python3 $L/code/summ.py r12_fix >> /workspace/saga_loop/LOG.md; logmd "R12_EVAL_DONE"
for N in r1_lc r12_fix; do retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/rag_eval.py $L/hfx/$N $L/eval/$N/rag_eval.json > $L/eval/$N/rag_eval.log 2>&1; logmd "RAG_EVAL $N $(tail -1 $L/eval/$N/rag_eval.log | cut -c1-400)"; done
B=$(python3 $L/code/best.py r11_chat r12_fix | head -1 | cut -d' ' -f1); BCK=$(ls -t $L/runs/$B/step_*.pt | head -1)
mkdir -p $L/runs/m2; $PY_TRAIN $L/code/merge.py $L/runs/m2/step_000001.pt $BCK:0.75 $L/runs/r1_lc/step_000300.pt:0.25 > $L/logs/merge_m2.log 2>&1
logmd "M2 = 0.75 $B + 0.25 r1_lc"
bash $L/code/ev3.sh m2 $L/runs/m2/step_000001.pt > $L/logs/ev_m2.log 2>&1
python3 $L/code/summ.py m2 >> /workspace/saga_loop/LOG.md
python3 $L/code/best.py r1_lc r5_sft r6_dpo r10_cpt32 r11_chat r12_fix m2 > $L/logs/best_final.txt; logmd "RANKING_FINAL $(tr '\n' ';' < $L/logs/best_final.txt)"
