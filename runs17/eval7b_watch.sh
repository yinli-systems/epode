#!/bin/bash
# Score every milestone checkpoint of the 7B run beside the trainer (same GPU): lm-eval through the Epode HF port, bf16
# weights loaded directly, capped at 8% of GPU memory so it can never OOM the trainer. Same tasks and settings as the
# competitor runs (runs17/comp17.sh): core 8 at 0-shot, MMLU 5-shot. Results: runs17/eval7b/step_N_{core,mmlu5}.json
# usage: eval7b_watch.sh [every=5000]
R=/opt/keyframe-v12-20261106; cd $R; EVERY=${1:-5000}; O=runs17/eval7b; mkdir -p $O
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 PYTHONUNBUFFERED=1
PY=/opt/omni-tide-20261102/.venv/bin/python
while true; do
  for ck in $(ls runs7b/main/step_*.pt 2>/dev/null); do
    s=$(basename $ck .pt | sed 's/step_0*//'); [ -z "$s" ] && continue; [ $((s % EVERY)) -eq 0 ] || continue
    for g in core mmlu5; do
      out=$O/step_${s}_$g.json; [ -s $out ] && continue
      case $g in core) T=piqa,arc_easy,arc_challenge,hellaswag,winogrande,sciq,boolq,openbookqa; F=0 ;; mmlu5) T=mmlu; F=5 ;; esac
      nice -n 10 $PY hf17/lm_eval17.py --direct --mem-frac 0.08 --ckpt $ck --cfg kf7b65_cfg.json --tok tok17/bpe65536_r1.json \
          --tasks $T --fewshot $F --batch 16 --out $out > $O/step_${s}_$g.log 2>&1 && echo "EVAL7B step $s $g $(grep LMEVAL $O/step_${s}_$g.log | head -12 | tr '\n' ' ' | cut -c1-600)"
    done
  done
  sleep 600
done
