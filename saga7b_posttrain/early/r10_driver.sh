#!/bin/bash
# R10: 32k ABF continued pretraining (natural long docs, LM loss) -> eval; backfill judge3/template; R11 chat SFT on R10 -> eval; R8 chat SFT on r1_lc if time; rank.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
until grep -q CPT_DATA $L/logs/cpt_data.log 2>/dev/null; do sleep 20; done
logmd "R10_PACK_START $(tail -1 $L/logs/cpt_data.log)"
$PY_TRAIN $L/code/lpack2.py $L/code/src_r10.json $L/data/pack_r10_32k --seq 32768 --workers 96 > $L/logs/pack_r10.log 2>&1
logmd "R10_PACKED $(grep PACKED $L/logs/pack_r10.log | head -1 | cut -c1-220)"
until grep -q "R8_MTGEN_DONE" /workspace/saga_loop/LOG.md; do sleep 20; done
export LC_THETA_G=1000000 EV_THETA_G=1000000
LC_SEQ=32768 LC_CKPT=24 ACCUM=16 bash $L/code/train_eval3.sh r10_cpt32 lc16k $L/runs/r1_lc/step_000300.pt $L/data/pack_r10_32k 420 1.5e-5
python3 $L/code/summ.py r10_cpt32 >> /workspace/saga_loop/LOG.md; logmd "R10_EVAL_DONE"
unset LC_THETA_G EV_THETA_G
for N in r1_lc r5_sft r6_dpo; do
  $PY_VLLM $L/code/rep.py /opt/chat17/chat_eval/$N.jsonl > $L/eval/$N/rep.json 2>/dev/null
  [ -f /opt/chat17/chat_eval/judge3_$N.json ] || retry $PY_VLLM $L/code/judge3.py $N 0.25 > $L/eval/$N/judge3.log 2>&1
  python3 $L/code/summ.py $N > /dev/null
done
logmd "BACKFILL_DONE"
CK10=$(ls -t $L/runs/r10_cpt32/step_*.pt | head -1)
$PY_TRAIN $L/code/lpack2.py $L/code/src_r11.json $L/data/pack_r11_16k --seq 16384 --workers 96 > $L/logs/pack_r11.log 2>&1
export LC_THETA_G=1000000 EV_THETA_G=1000000
bash $L/code/train_eval3.sh r11_chat lc16k $CK10 $L/data/pack_r11_16k 200 1e-5
python3 $L/code/summ.py r11_chat >> /workspace/saga_loop/LOG.md; logmd "R11_EVAL_DONE"
unset LC_THETA_G EV_THETA_G
bash $L/code/train_eval3.sh r8_chat lc16k $L/runs/r1_lc/step_000300.pt $L/data/pack_r11_16k 200 1e-5
python3 $L/code/summ.py r8_chat >> /workspace/saga_loop/LOG.md
python3 $L/code/best.py r1_lc r5_sft r6_dpo r10_cpt32 r11_chat r8_chat > $L/logs/best_final.txt; logmd "RANKING_FINAL $(tr '\n' ';' < $L/logs/best_final.txt)"
