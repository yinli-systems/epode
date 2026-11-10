#!/bin/bash
# Competitor base models through the same lm-eval tasks as Epode (lm_eval17.py), stock `hf` model, bf16.
# usage: comp17.sh <hf_model_id> [groups: core,mmlu5,gsm8k5]   -> runs17/comp/<model>/<group>.json
R=/opt/keyframe-v12-20261106; cd $R; MID=$1; GRPS=${2:-core,mmlu5,gsm8k5}   # not GROUPS: bash reserves it
export HF_HOME=/opt/hf17 HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH=$R
PY=/opt/omni-tide-20261102/.venv/bin/python; O=runs17/comp/$(echo $MID | tr '/' '_'); mkdir -p $O
for g in $(echo $GRPS | tr ',' ' '); do
  case $g in
    core)   T=piqa,arc_easy,arc_challenge,hellaswag,winogrande,sciq,boolq,openbookqa; F=0 ;;
    mmlu5)  T=mmlu; F=5 ;;
    gsm8k5) T=gsm8k; F=5 ;;
  esac
  [ -s $O/$g.done ] && continue
  $PY $R/lm_eval_cli17.py --model hf --model_args pretrained=$MID,dtype=bfloat16 --tasks $T --num_fewshot $F --batch_size auto:4 \
      --output_path $O/$g --seed 1234 < /dev/null > $O/$g.log 2>&1 && echo ok > $O/$g.done
  echo "COMP $MID $g $(grep -E '^\|' $O/$g.log | grep -E 'acc_norm|exact_match|acc ' | head -12 | tr -s ' ' | tr '\n' ';' | cut -c1-400)"
done
echo COMP_DONE $MID
