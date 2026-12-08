#!/bin/bash
# Classic NLU benchmarks: RACE, GLUE, SuperGLUE, BLiMP, CLUE(7 subtasks) then DROP. 0-shot. GPU1, new-pod GPU lock, caches on /opt.
# v2 (21:20): log-likelihood tasks for every model first (fast); DROP last, --limit 500 and max_new_tokens=32 passed explicitly
# (v1's max_gen_toks was overridden by the models' generation_config max_new_tokens=2048 -> ~1 h of DROP per model).
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  CUDA_VISIBLE_DEVICES=1 HF_ALLOW_CODE_EVAL=0 TOKENIZERS_PARALLELISM=false
B=/opt/pretrain_next/evalsci/nlu_bench; M=/opt/pretrain_next/evalsci/models; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$B/run_nlu.log
MODELS="qwen25_0.5B:$M/Qwen2.5-0.5B saga7b_mix07:/opt/saga_math/init/Saga-7B-Instruct_mix07 qwen25_1.5B:$M/Qwen2.5-1.5B qwen25_3B:$M/Qwen2.5-3B qwen25_7B:$M/Qwen2.5-7B canto_base:$M/canto_base verse_base:$M/verse_base note_base:$M/note_base prelude1b:$M/Prelude-1B-Base lyric135m:$M/Lyric-135M"
run(){ n=$1; p=$2; tag=$3; shift 3; echo "$(date -u +%T) start $tag $n" >> $L
  flock /opt/pretrain_next/.gpu_lock $PY $B/lmeval_sdp_safe.py --model hf --model_args pretrained=$p,dtype=bfloat16,trust_remote_code=True \
    --include_path $B/clue_tasks --batch_size auto:4 --output_path $B/results/$tag/$n "$@" > $B/logs/${tag}_$n.log 2>&1
  echo "$(date -u +%T) rc=$? $tag $n" >> $L; }
mkdir -p $B/results $B/logs
for mp in $MODELS; do run ${mp%%:*} ${mp#*:} ll --tasks race,glue,super-glue-lm-eval-v1,blimp,clue --limit 2000; done
for mp in $MODELS; do run ${mp%%:*} ${mp#*:} drop --tasks drop --limit 500 --gen_kwargs max_new_tokens=32,do_sample=False; done
echo NLU_DONE >> $L
