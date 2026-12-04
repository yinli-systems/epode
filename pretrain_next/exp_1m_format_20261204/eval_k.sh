#!/bin/bash
# eval_k.sh ARM (experiment pod; 2026-12-04 23:25 Dubai): knowledge-focused evals of one K arm, same commands and shards as eval_arms_v2.sh
# so arm A (and base7000) are directly comparable: MMLU cloze 5-shot (shard 0 of 4), avg7 0-shot (ARC-e/c, PIQA, WinoGrande, BoolQ, OBQA,
# SciQ), HellaSwag (shard 0 of 2), fresh BPB (post-cutoff wiki / math / code), main_v2 BPB, mc_leak (format drift), MCQ binding
# (mcq_gen_diag: pointing / copy / content consistency). Results in /opt/exp/eval/<ARM>/.
set -u; E=/opt/exp; D=/opt/flag_eval; L=$E/eval.log; PY=/opt/omni-tide-20261102/.venv/bin/python; arm=$1
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 CUDA_VISIBLE_DEVICES=0 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
CK=$E/runs/$arm/step_0007150.pt; O=$E/eval/$arm; mkdir -p $O/units; say "$arm ckpt $CK"
run(){ local name=$1; shift; local t0=$(date +%s); "$@" > $O/$name.log 2>&1; say "$arm $name rc=$? $(( $(date +%s)-t0 )) s"; }
run mc_leak $PY $E/mc_leak_probe.py $CK $D/full_C.json $O/mc_leak.json
while IFS=$'\t' read -r name tasks nfs bs mb inc smp; do
  case " mmlu_cloze5_s0of4 avg7_0 hellaswag0_s0of2 " in *" $name "*) ;; *) continue;; esac
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""
  run unit_$name env FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb $PY $D/flag_eval.py $CK $D/full_C.json $O/units/$name.json $tasks $nfs $bs
done < $E/eval/units_plan/units.tsv
run fresh_bpb $PY $D/fresh_bpb.py $CK $D/full_C.json $D/fresh_bpb_v1 $O/fresh_bpb.json
run main_v2 $PY $D/suite_bpb.py $CK $D/full_C.json $O/suite $arm /opt/pretrain_next/evalsci/valsuite/main_v2
run mcq_gen $PY $E/mcq_gen_diag.py $CK $D/full_C.json $O/mcq_gen.json
say "$arm EVAL_K_DONE"
