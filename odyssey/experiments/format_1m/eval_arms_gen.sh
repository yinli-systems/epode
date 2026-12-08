#!/bin/bash
# eval_arms_gen.sh.
# After eval_arms_v2.sh (EVAL_ARMS_DONE), runs mcq_gen_diag.py on base7000 and each arm -> /opt/exp/eval/<arm>/mcq_gen.json.
# Its trivial pointing ("Which of the following is a fruit?") and pure copy ('Which option is the word "harp"?') items measure the
# content->letter binding directly: step 7000 = 24% / 23% (chance) while the cloze form of the same items is 91%. Does arm C learn it?
set -u; E=/opt/exp; D=/opt/flag_eval; L=$E/eval.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TOKENIZERS_PARALLELISM=false \
  TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
until grep -q EVAL_ARMS_DONE $L 2>/dev/null; do grep -q "queue aborted" $L 2>/dev/null && exit 1; sleep 60; done
for arm in ${ARMS:-base7000 armA armB armC}; do
  if [ $arm = base7000 ]; then CK=$E/single_step7000/step_0007000.pt; else CK=$(ls $E/runs/$arm/step_*.pt | grep -v step_0007000 | sort | tail -1); fi
  O=$E/eval/$arm; mkdir -p $O; t0=$(date +%s)
  $PY $E/mcq_gen_diag.py $CK $D/full_C.json $O/mcq_gen.json > $O/mcq_gen.log 2>&1
  say "$arm mcq_gen rc=$? $(( $(date +%s)-t0 )) s $(grep -E '^(POINT|COPY)' $O/mcq_gen.log | cut -c1-160 | tr '\n' ' ')"
done
say EVAL_ARMS_GEN_DONE
