#!/bin/bash
# Eval pod, 2026-11-15: make sure every remaining deep-eval task loads offline before its GPU step (qa failed on
# EleutherAI/coqa, mc0b on lighteval/siqa). Per task: try offline; if that fails, cache online (CPU only), then retry
# offline. One line per task in /opt/t18/deep/cache_deep.log.
R=/opt/keyframe-v12-20261106; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python; L=/opt/t18/deep/cache_deep.log
export HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 PYTHONPATH=$R TOKENIZERS_PARALLELISM=false
INC=$($PY -c "
from lm_eval.tasks import TaskManager; A = sorted(TaskManager().all_tasks)
print(','.join(a for a in A if a.startswith('include_base_44_') and a.count('_') == 3))" 2>/dev/null | tail -1)
ld() { HF_HUB_OFFLINE=$2 HF_DATASETS_OFFLINE=$2 timeout 1800 $PY -c "
from lm_eval.tasks import TaskManager; TaskManager().load('$1'.split(','))" > /opt/t18/deep/cache_$3.log 2>&1; }
for t in coqa drop minerva_math cmmlu agieval_cn ifeval mgsm_cot_native mmlu_redux_generative mmmlu humaneval_infilling INC; do
  s=$t; [ $t = INC ] && s=$INC
  if ld $s 1 $t; then echo "$(date -u +%T) CACHE $t offline ok" >> $L; continue; fi
  ld $s 0 $t; ld $s 1 $t && r=ok || r="FAIL $(grep -a -E 'Error' /opt/t18/deep/cache_$t.log | tail -1 | cut -c1-200)"
  echo "$(date -u +%T) CACHE $t cached online: $r" >> $L
done
echo "$(date -u +%T) CACHE_DEEP_DONE" >> $L
