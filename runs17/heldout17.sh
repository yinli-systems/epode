#!/bin/bash
# Held-out + extended base-model suite in lm-eval 0.4.13 (same harness, same prompts for us and every competitor).
# Groups (task:fewshot, lm-eval names):
#   heldout   mmlu_pro:5 (CoT, generative)  bbh_cot_fewshot:3  minerva_math500:4  cruxeval_output:0  gsm8k:5  gsm_symbolic:5 (evals17/tasks)
#   genqa     drop:3  triviaqa:5  nq_open:5  squad_completion:0
#   code      humaneval_plus:0  mbpp_plus:0   (sandboxed code execution: --confirm_run_unsafe_code)
#   mc        agieval_en:0  gpqa_diamond_n_shot:5  truthfulqa_mc2:0  lambada_openai:0  medqa_4options:0  medmcqa:0
#             race:0  commonsense_qa:0  social_iqa:0  global_mmlu_en:5  cmmlu:5  ceval-valid:5  mmmlu:5
#   core/mmlu5 as in eval7b_watch.sh
# LIMIT caps items per (sub)task for in-run checks (fraction or count); the final scoreboard runs with LIMIT=none.
# usage: heldout17.sh epode <ckpt> <cfg> <tok> <outdir> [groups] [LIMIT]      (Epode checkpoint through the HF port)
#        heldout17.sh hf <model_id> <outdir> [groups] [LIMIT]                   (stock HF model)
R=/opt/keyframe-v12-20261106; cd $R; PY=/opt/omni-tide-20261102/.venv/bin/python; export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace OMP_NUM_THREADS=8
MODE=$1; shift
if [ "$MODE" = epode ]; then CK=$1; CFG=$2; TOK=$3; OUT=$4; GRPS=${5:-heldout,genqa,code,mc}; LIMIT=${6:-none}
else MID=$1; OUT=$2; GRPS=${3:-heldout,genqa,code,mc}; LIMIT=${4:-none}; fi
mkdir -p $OUT
tasks() { case $1 in
  heldout) echo "mmlu_pro:5 bbh_cot_fewshot:3 minerva_math500:4 cruxeval_output:0 gsm8k:5 gsm_symbolic:5" ;;
  genqa)   echo "drop:3 triviaqa:5 nq_open:5 squad_completion:0" ;;
  code)    echo "humaneval_plus:0 mbpp_plus:0" ;;
  mc)      echo "agieval_en:0 gpqa_diamond_n_shot:5 truthfulqa_mc2:0 lambada_openai:0 medqa_4options:0 medmcqa:0 race:0 commonsense_qa:0 social_iqa:0 global_mmlu_en:5 cmmlu:5 ceval-valid:5 mmmlu:5" ;;
  core)    echo "piqa,arc_easy,arc_challenge,hellaswag,winogrande,sciq,boolq,openbookqa:0" ;;
  mmlu5)   echo "mmlu:5" ;;
esac; }
L=""; [ "$LIMIT" != none ] && L="--limit $LIMIT"
for g in $(echo $GRPS | tr ',' ' '); do
  for tf in $(tasks $g); do
    T=${tf%%:*}; F=${tf##*:}; name=$(echo $T | tr ',' '+')
    [ -s $OUT/$name.json ] && { echo "skip $name (done)"; continue; }
    t0=$(date +%s)
    if [ "$MODE" = epode ]; then
      $PY lm_eval17.py --direct --mem-frac ${KF_MEM_FRAC:-0} --ckpt $CK --cfg $CFG --tok $TOK --tasks $T --fewshot $F --batch ${KF_BATCH:-16} $L \
          --out $OUT/$name.json > $OUT/$name.log 2>&1
    else
      $PY lm_eval_cli17.py --model hf --model_args pretrained=$MID,dtype=bfloat16 --tasks $T --num_fewshot $F --batch_size auto:4 $L \
          --confirm_run_unsafe_code --output_path $OUT/$name.json > $OUT/$name.log 2>&1
    fi
    echo "HELDOUT $name fewshot $F $(( $(date +%s) - t0 ))s $(grep -hE 'acc|exact_match|pass@1|bleu' $OUT/$name.log | head -6 | tr '\n' ' ' | cut -c1-400)"
  done
done
# LBPP (held-out, not in lm-eval): our own runner, same prompt for every model
if echo ",$GRPS," | grep -q ",code,\|,heldout," && [ ! -s $OUT/lbpp.json ]; then
  t0=$(date +%s)
  if [ "$MODE" = epode ]; then $PY lbpp17.py --ckpt $CK --cfg $CFG --tok $TOK --out $OUT/lbpp.json --mem-frac ${KF_MEM_FRAC:-0} > $OUT/lbpp.log 2>&1
  else $PY lbpp17.py --hf $MID --out $OUT/lbpp.json > $OUT/lbpp.log 2>&1; fi
  echo "HELDOUT lbpp $(( $(date +%s) - t0 ))s $(grep 'LBPP pass@1' $OUT/lbpp.log | tail -1)"
fi
echo HELDOUT_DONE $OUT
