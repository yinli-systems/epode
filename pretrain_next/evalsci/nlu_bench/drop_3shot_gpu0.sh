#!/bin/bash
# DROP 3-shot (standard setting, fair format) on GPU0 after the 0-shot re-check; same symlinked Qwen dirs without max_new_tokens=2048.
# --log_samples to inspect raw answers; Saga base rerun the same way as control. Originals untouched.
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=0
B=/opt/pretrain_next/evalsci/nlu_bench; M=/opt/pretrain_next/evalsci/models; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$B/drop_fix.log; T=/opt/tmp/dropfix_models
mkdir -p $T
until grep -q DROPFIX_DONE $L; do sleep 20; done
for mp in qwen25_1.5B:$M/Qwen2.5-1.5B qwen25_3B:$M/Qwen2.5-3B qwen25_7B:$M/Qwen2.5-7B saga7b_base:$M/saga7b_base; do
  n=${mp%%:*}; src=${mp#*:}; d=$T/$n; mkdir -p $d
  for f in $src/*; do [ "$(basename $f)" = generation_config.json ] || ln -sf $f $d/; done
  python3 -c "import json;g=json.load(open('$src/generation_config.json'));g.pop('max_new_tokens',None);g.pop('max_length',None);json.dump(g,open('$d/generation_config.json','w'),indent=1)"
  echo "$(date -u +%T) start 3shot $n" >> $L
  $PY $B/lmeval_sdp_safe.py --model hf --model_args pretrained=$d,dtype=bfloat16,trust_remote_code=True --tasks drop --num_fewshot 3 --limit 500 \
    --gen_kwargs max_gen_toks=32,do_sample=False --batch_size 32 --log_samples --output_path $B/results/drop3shot/$n > $B/logs/drop3shot_$n.log 2>&1
  echo "$(date -u +%T) rc=$? 3shot $n" >> $L
done; echo DROP3_DONE >> $L
