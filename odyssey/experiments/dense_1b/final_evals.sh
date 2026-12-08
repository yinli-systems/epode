#!/bin/bash
# 1B 训练结束后自动跑的最终评测（不抢训练 GPU）：
#  GPU1：1B 最终 ckpt（step 8600）的 avg8、CLUE、CMMLU+C-Eval；main_v2 由 auto_eval 循环自动评。
#  GPU0：对照模型的 CMMLU + C-Eval(valid)，0-shot，lm-eval 0.4.13 stock hf（和 1B 同一套任务定义）。
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b; LOG=$D/final_evals.log
say() { echo "$(date -u +%T) $*" >> $LOG; }
until [ -f $OUT/step_0008600.pt ] && ! pgrep -f "$D/train_dense1b.py" > /dev/null; do sleep 60; done
sleep 30; say "training finished; final evals start"
( BATCH=32 bash $D/avg8_ckpt.sh 8600; say "avg8 8600 $(grep AVG8 $D/avg8/step_0008600.log | head -1 | cut -c1-200)"
  bash $D/zh_ckpt.sh 8600; say "clue 8600 rc=$(grep RC= $D/zh/step_0008600.log)"
  bash $D/zh_kb_ckpt.sh 8600; say "cmmlu/ceval 8600 $(grep -E 'ZHEVAL (cmmlu|ceval-valid) ' $D/zh/kb_step_0008600.log | tr '\n' ' ' | cut -c1-200)" ) &
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=0
M=/opt/pretrain_next/evalsci/models; B=/opt/pretrain_next/evalsci/nlu_bench; mkdir -p $D/zh/baselines
for mp in qwen25_0.5B:$M/Qwen2.5-0.5B qwen25_1.5B:$M/Qwen2.5-1.5B prelude1b:$M/Prelude-1B-Base note_base:$M/note_base verse_base:$M/verse_base canto_base:$M/canto_base saga7b_base:$M/saga7b_base; do
  n=${mp%%:*}; p=${mp#*:}; [ -d $p ] || { say "baseline $n: missing $p"; continue; }
  CUDA_VISIBLE_DEVICES=0 /opt/omni-tide-20261102/.venv/bin/python $B/lmeval_sdp_safe.py --model hf \
    --model_args pretrained=$p,dtype=bfloat16,trust_remote_code=True --tasks cmmlu,ceval-valid --batch_size 16 \
    --output_path $D/zh/baselines/$n > $D/zh/baselines/$n.log 2>&1
  say "baseline $n rc=$? $(grep -E '^\| *(cmmlu|ceval-valid) ' $D/zh/baselines/$n.log | tr -s ' ' | cut -c1-160 | tr '\n' ' ')"
done
wait; say "FINAL_EVALS_DONE"
