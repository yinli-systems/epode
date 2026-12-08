#!/bin/bash
# eval_arms_v2.sh. After the arm queue (QUEUE_DONE),
# evaluates each arm checkpoint (and the step-7000 start point for the open-question tests) on the B300, torch path (EPODE_* fused off),
# results in /opt/exp/eval/<arm>/:
#   mc_leak.json      mc_leak_probe.py: option lists / letter answers on open questions (chat + text), letter answering WITH options
#   mcq.json          mcq_fewshot_probe.py k0, k5, k5 rotated (letter binding: accuracy, letter bias, content consistency)
#   units/*.json      flag_eval.py: MMLU 5-shot letters (shard 0 of 3), MMLU cloze 5-shot (shard 0 of 4), avg7 (all), HellaSwag (shard 0 of 2),
#                     BBH 3-shot direct (shard 0 of 2), CMMLU 0-shot letters (all)
#   stop_rep.json, probe.json/.md, fresh_bpb.json, main_v2 BPB (suite_bpb.py)
set -u; E=/opt/exp; D=/opt/flag_eval; L=$E/eval.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 CUDA_VISIBLE_DEVICES=0 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
until grep -q QUEUE_DONE $E/queue.log 2>/dev/null; do grep -q QUEUE_ABORT $E/queue.log 2>/dev/null && { say "queue aborted, no evals"; exit 1; }; sleep 60; done
say "queue done; evals start"
$PY $D/make_units.py $E/eval/units_plan "mmlu5,mmlu_cloze5,avg7_0,hellaswag0,rbbh_fs3,cmmlu0,mmlupro5,gsm8k_cot8" >> $L 2>&1
WANT="mmlu5_s0of3 mmlu_cloze5_s0of4 avg7_0 hellaswag0_s0of2 rbbh_fs3_s0of2 cmmlu0 mmlupro5_s0of4 gsm8k_cot8_s0of2"
$PY -c "import json; json.dump({'gsm8k': list(range(0, 1319, 2))}, open('$E/eval/gsm8k_half.json', 'w'))"
run(){ local name=$1; shift; local t0=$(date +%s); "$@" > $O/$name.log 2>&1; say "$arm $name rc=$? $(( $(date +%s)-t0 )) s"; }
for arm in ${ARMS:-base7000 armA armB armC}; do
  if [ $arm = base7000 ]; then CK=$E/single_step7000/step_0007000.pt; else CK=$(ls $E/runs/$arm/step_*.pt | grep -v step_0007000 | sort | tail -1); fi
  O=$E/eval/$arm; mkdir -p $O/units; say "$arm ckpt $CK"
  run mc_leak $PY $E/mc_leak_probe.py $CK $D/full_C.json $O/mc_leak.json
  run stop_rep $PY $D/stop_rep_test.py $CK $O/stop_rep.json
  [ $arm = base7000 ] && continue
  run mcq env MCQ_CONDS=0,5,5r $PY $E/mcq_fewshot_probe.py $CK $D/full_C.json $O/mcq.json
  while IFS=$'\t' read -r name tasks nfs bs mb inc smp; do
    case " $WANT " in *" $name "*) ;; *) continue;; esac
    [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""
    run unit_$name env FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb $PY $D/flag_eval.py $CK $D/full_C.json $O/units/$name.json $tasks $nfs $bs
  done < $E/eval/units_plan/units.tsv
  run mcq_many $PY $E/mcq_many_probe.py $CK $D/full_C.json $O/mcq_many.json
  run unit_gsm8k5_hash env FE_SAMPLES=$E/eval/gsm8k_half.json FE_MAXBS=0 $PY $D/flag_eval.py $CK $D/full_C.json $O/units/gsm8k5_hash.json gsm8k 5 64
  run probe env PROBE_CFG=$D/full_C.json $PY $D/capability_probe.py $CK $O/probe.json $O/probe.md
  run fresh_bpb $PY $D/fresh_bpb.py $CK $D/full_C.json $D/fresh_bpb_v1 $O/fresh_bpb.json
  run main_v2 $PY $D/suite_bpb.py $CK $D/full_C.json $O/suite $arm /opt/pretrain_next/evalsci/valsuite/main_v2
done
say EVAL_ARMS_DONE
