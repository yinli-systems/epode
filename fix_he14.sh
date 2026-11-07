#!/bin/bash
# Score HumanEval under both prompt rules (original and trailing-whitespace stripped) for every finished public model
# that lacks either, merging into its JSON; then v13 final and mid-training checkpoints the same way.
R=/opt/keyframe-v12-20261106; cd "$R"; OUT=$R/runs14/baselines
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hfcache14 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false KF_MEM_FRAC=${KF_MEM_FRAC:-0.15}
unset HF_TOKEN
PY=/opt/omni-tide-20261102/.venv/bin/python
for f in $OUT/*.json; do
  grep -q humaneval_rstrip $f && continue
  m=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['model'])" $f)
  extra=""; grep -qx "$m" $R/hf5/models.txt 2>/dev/null && extra=$R/hf5
  PYTHONPATH=${extra:+$extra:}$PYTHONPATH timeout 1800 $PY eval_hf14.py "$m" $f --tasks humaneval_raw,humaneval_rstrip > $OUT/logs/he2_${m//\//__}.log 2>&1 && echo "HE_BOTH $m"
done
echo HE_FIX_DONE
