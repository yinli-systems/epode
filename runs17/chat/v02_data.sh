#!/bin/bash
# Canto chat v0.2 data (2026-11-22 ~16:00). v0.1 scored 25.9% IFEval prompt-strict: 51% of its replies looped, and ~10 IFEval
# instruction formats were absent from its data. This adds, with the same teacher / best-of-4 / reward + rules / code checks:
#   if3_new   2,500 items, each with one of the 8 new formats (if_data.NEW_V02) (+0-1 other constraint)
#   if3_long  1,000 writing items with a minimum length (long replies that end cleanly)
# The GPU is shared: teacher 50%, reward model ~17 GB, and the chat model's fast MC eval (budget 8192) runs alongside.
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; V=$C/vllm/bin/python; D=$C/data/gen/v2; L=$C/logs/v02.log
say() { echo "$(date -u +%T) V02 $*" | tee -a $L; }
ulimit -n 524288
export HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0
until grep -q FASTMC_DONE $C/logs/fastmc_base.log; do sleep 15; done
kill $(pgrep -f "^bash /opt/chat17/fastmc_canto.sh") 2>/dev/null; sleep 2
for p in $(pgrep -f "fast_mc.py --kind canto3b --ckpt /opt/chat17/runs/canto_v2"); do kill $p; done; sleep 5
say "base control: $(grep FASTMC_DONE $C/logs/fastmc_base.log | cut -c1-200)"
cd $C; nohup setsid vllm/bin/vllm serve models/Qwen3-30B-A3B-Instruct-2507-FP8 --served-model-name teacher --port 8100 \
  --gpu-memory-utilization 0.50 --max-model-len 16384 --max-num-seqs 768 --max-num-batched-tokens 16384 --enable-prefix-caching > logs/teacher_srv3.log 2>&1 < /dev/null &
for i in $(seq 90); do curl -sf 127.0.0.1:8100/health > /dev/null && break; sleep 5; done
nohup setsid $V $RC/rm_server.py serve --port 8300 > logs/rm_srv3.log 2>&1 < /dev/null &
for i in $(seq 60); do curl -sf 127.0.0.1:8300/health > /dev/null && break; sleep 5; done
curl -sf 127.0.0.1:8100/health > /dev/null && curl -sf 127.0.0.1:8300/health > /dev/null || { say "servers down"; exit 1; }
say "teacher + reward servers up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
( cd $R; PYTHONPATH=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  $C/venv/bin/python $R/fast_mc.py --kind canto3b --ckpt $C/runs/canto_v2/step_000105.pt --out $C/eval/fastmc_chat_v01.json --budget 8192 \
    --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu,leaderboard_mmlu_pro > $C/logs/fastmc_chat_v01.log 2>&1
  echo "$(date -u +%T) CANTO2 fast MC chat_v01: $(grep FASTMC_DONE $C/logs/fastmc_chat_v01.log | cut -c1-200)" >> $C/logs/stage_canto_v2.log ) &
cd $RC
python3 if_data.py build $C/data/gen/v2_pool_if_f.jsonl $D/if3_new_in.jsonl 2500 --seed 51 --mode new --multi 0.25 | tee -a $L
python3 if_data.py build $C/data/gen/v2_pool_if_f.jsonl $D/if3_long_in.jsonl 1000 --seed 52 --mode long --multi 0 | tee -a $L
$V gen_v2.py if --inp $D/if3_new_in.jsonl --out $D/if3_new.jsonl --conc 256 --every 300 > $C/logs/gen_if3_new.log 2>&1 &
G1=$!
$V gen_v2.py if --inp $D/if3_long_in.jsonl --out $D/if3_long.jsonl --conc 128 --max-tokens 3072 --every 300 > $C/logs/gen_if3_long.log 2>&1 &
G2=$!
wait $G1 $G2
say "if3_new: $(tail -1 $C/logs/gen_if3_new.log) | if3_long: $(tail -1 $C/logs/gen_if3_long.log)"
cp $D/if3_new.jsonl $D/if3_long.jsonl /workspace/chat_v2_persist/
say V02_DATA_DONE
