#!/bin/bash
# full_eval_run.sh: English / Chinese / code / maths for the final 1B dense (step 5050) and, under the same harness,
# Prelude-1B-Base and Qwen2.5-0.5B. Ours on GPU1, the HF comparators on GPU0 (GPU_IGNORE 37504 holds 13.9 GB there), at the same time.
#   English MMLU 5-shot | Chinese CMMLU + C-Eval(valid) 0-shot (zh_eval_kb.py; comparators already done in zh/baselines) |
#   maths GSM8K 5-shot | code HumanEval 0-shot pass@1 greedy, MBPP 3-shot pass@1     (+ avg8 / BPB / repetition already measured)
# HumanEval / MBPP datasets are not cached: those runs are online once (public datasets, a few MB) and execute generated code (HF_ALLOW_CODE_EVAL=1).
D=/opt/pretrain_next/dense1b_20261202; O=$D/full_eval; mkdir -p $O; C=$D/eval_ckpts/cont_step_0005050.pt
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
export PYTHONPATH=$D/hfshim:/opt/pretrain_next/evalsci/models/verse_base:/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/pretrain_next/evalsci/valsuite/main_eval/run_sdp_safe.py; LE=/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/__main__.py
say(){ echo "$(date -u +%T) $*" >> $O/progress.log; }
off(){ export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; }; on(){ export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0; }
ours(){ tag=$1; tasks=$2; nfs=$3; cd /opt/keyframe-v12-20261106
  CUDA_VISIBLE_DEVICES=1 $PY $R $D/full_eval.py $C $D/cfg_dense1b.json $O/ours_$tag.json $tasks $nfs > $O/ours_$tag.log 2>&1; say "ours $tag rc=$?"; }
hf(){ name=$1; path=$2; tag=$3; tasks=$4; nfs=$5; cd /opt/tmp
  CUDA_VISIBLE_DEVICES=0 $PY $R $LE --model hf --model_args pretrained=$path,dtype=bfloat16 --tasks $tasks --num_fewshot $nfs --batch_size 32 \
    --confirm_run_unsafe_code --output_path $O/${name}_$tag > $O/${name}_$tag.log 2>&1; say "$name $tag rc=$?"; }
say "start"
( off; cd /opt/keyframe-v12-20261106
  CUDA_VISIBLE_DEVICES=1 $PY $R $D/zh_eval_kb.py $C $D/cfg_dense1b.json $O/ours_zhkb.json cmmlu,ceval-valid > $O/ours_zhkb.log 2>&1; say "ours zhkb rc=$?"
  off; ours mmlu5 mmlu 5; ours gsm8k5 gsm8k 5; on; ours humaneval0 humaneval 0; ours mbpp3 mbpp 3 ) &
( M=/opt/pretrain_next/evalsci/models
  for x in "prelude1b:$M/Prelude-1B-Base" "qwen25_0.5B:$M/Qwen2.5-0.5B"; do n=${x%%:*}; p=${x#*:}
    off; hf $n $p mmlu5 mmlu 5; hf $n $p gsm8k5 gsm8k 5; on; hf $n $p humaneval0 humaneval 0; hf $n $p mbpp3 mbpp 3; done ) &
wait; say "ALL_DONE"
