#!/bin/bash
# b300_fill_missing.sh STEP: b300_step_eval.sh that queues only units without a result json and
# only the ref_bpb / ueval / router_tie probes if their result is missing; starts staggered 8 s instead of 20 s.
# b300_step_eval.sh STEP  (1x B300 peer-eval pod; 2026-12-05 18:15 Dubai

# The eval pod's full per-checkpoint eval of a flagship checkpoint, run on the one B300 with NPAR processes sharing the GPU:
# same code (copied from the eval pod), same venv (/opt/omni-tide-20261102/.venv, from the flagship pod), same units (make_units.py),
# same env switches (np2 port + fused Triton paths, FastHFLM), plus every side probe and the reasoning / language extras.
# Queue order: the standard units longest first, then the probes, then the extras. Out-of-memory -> retry with half the batch.
# Results: /opt/flag_eval/results/step_NNNNNNN/units/*.json (+ results/*_STEP.json for probes), summary SUMMARY_b300.tsv.
set -u; STEP=$1; S=$(printf %07d $STEP); D=/opt/flag_eval; O=$D/results/step_$S; C=$D/ckpt/step_$S.pt; CFG=$D/full_C.json
PY=/opt/omni-tide-20261102/.venv/bin/python; NPAR=${NPAR:-6}; R=$D/results; L=$O/b300.log; V=/opt/pretrain_next/evalsci/valsuite
mkdir -p $O/units $O/extra/units $R/suite_bpb $D/ueval_v1/results /opt/tmp /opt/cache
source /opt/peer_eval/env.sh
export PATH=/opt/omni-tide-20261102/.venv/bin:/usr/local/cuda/bin:$PATH HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 \
  EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1 LL_MAXBS=64 FE_FASTLL=1 CUDA_VISIBLE_DEVICES=0
say(){ echo "$(date -u +%T) $*" >> $L; }
[ -s $C ] || { say "no checkpoint $C"; exit 1; }
$PY $D/make_units.py $O all >> $L 2>&1 || { say "make_units failed"; exit 1; }
$PY $D/make_units.py $O/extra rbbh_fs3,ragi_logic0,ranli0,rbbh_cot3,lblimp0,lambada0,mmlupro5,mmluproc5 >> $L 2>&1 || say "make_units extra failed"
JOBS=$O/jobs.txt; : > $JOBS
# standard units (units.tsv is longest first)
while IFS=$'\t' read -r name tasks nfs bs mb inc smp; do [ -s $O/units/$name.json ] || echo "U $O $name" >> $JOBS; done < $O/units.tsv
[ -s $R/ref_bpb_$STEP.json ] || echo "P ref_bpb" >> $JOBS; [ -s $D/ueval_v1/results/ueval_step$S.json ] || echo "P ueval" >> $JOBS; [ -s $R/router_tie_$STEP.json ] || echo "P router_tie" >> $JOBS
[ -s $O/extra/units.tsv ] && while IFS=$'\t' read -r name rest; do [ -s $O/extra/units/$name.json ] || echo "U $O/extra $name" >> $JOBS; done < $O/extra/units.tsv
run_unit(){ local OD=$1 name=$2 tasks nfs bs mb inc smp t0=$(date +%s) rc
  IFS=$'\t' read -r _ tasks nfs bs mb inc smp < <(awk -F'\t' -v n=$name '$1 == n' $OD/units.tsv)
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""
  [ -s $OD/units/$name.json ] && { say "$name done before"; return; }
  while :; do
    FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb $PY $D/flag_eval.py $C $CFG $OD/units/$name.json $tasks $nfs $bs > $OD/units/$name.log 2>&1; rc=$?
    say "$name rc=$rc $(( $(date +%s) - t0 )) s (batch $bs cap $mb)"
    [ $rc -eq 0 ] && return
    grep -q OutOfMemoryError $OD/units/$name.log || return
    if [ "$bs" = auto ]; then mb=$((mb / 2)); [ $mb -lt 4 ] && return; else bs=$((bs / 2)); [ $bs -lt 4 ] && return; fi
    mv $OD/units/$name.log $OD/units/$name.oom.$(date +%s).log; say "$name OOM, retry batch $bs cap $mb"
  done; }
run_probe(){ local p=$1 t0=$(date +%s)
  case $p in
    ref_bpb) $PY $D/ref_bpb.py $C $CFG $D/ref_bpb_v1/items_math.jsonl $D/tasks_epodecode/data $R/ref_bpb_$STEP.json > $R/ref_bpb_$STEP.log 2>&1;;
    ueval) rm -f $D/ueval_v1/results/items_step$S.jsonl
      UEVAL_LOG=$D/ueval_v1/results/items_step$S.jsonl FE_INCLUDE=$D/ueval_v1/lm_tasks FE_MAXBS=64 $PY $D/flag_eval.py $C $CFG \
        $D/ueval_v1/results/ueval_step$S.json ueval,ueval_blind 0 auto > $D/ueval_v1/results/ueval_step$S.log 2>&1;;
    stop_rep) $PY $D/stop_rep_test.py $C $R/stop_rep_step$S.json > $R/stop_rep_step$S.log 2>&1;;
    math_probe) $PY $D/math_probe.py $C $R/math_probe_$STEP.json > $R/math_probe_$STEP.log 2>&1;;
    fresh_bpb) $PY $D/fresh_bpb.py $C $CFG $D/fresh_bpb_v1 $R/fresh_bpb_$STEP.json > $R/fresh_bpb_$STEP.log 2>&1;;
    router_tie) $PY $D/router_tie_probe.py $C $CFG $R/router_tie_$STEP.json > $R/router_tie_$STEP.log 2>&1;;
    suite_bpb) $PY $D/suite_bpb.py $C $CFG $R/suite_bpb step$S $V/paloma_val_v1 $V/main_v2 > $R/suite_bpb/suite_step$S.log 2>&1;;
    gpqa) FE_INCLUDE=$D/gpqa_local/lm_tasks FE_MAXBS=32 $PY $D/flag_eval.py $C $CFG $D/gpqa_local/step$STEP.json \
        gpqa_diamond_letter0,gpqa_diamond_letter5,gpqa_diamond_cloze0,gpqa_main_letter0,gpqa_main_letter5,gpqa_main_cloze0,supergpqa3k_letter0,supergpqa3k_letter5,supergpqa3k_cloze0 0 auto \
        > $D/gpqa_local/step$STEP.log 2>&1;;
  esac
  say "probe $p rc=$? $(( $(date +%s) - t0 )) s"; }
say "start step $STEP: $(wc -l < $JOBS) jobs, $NPAR at a time"
T0=$(date +%s)
while read -r kind a b; do
  while [ $(jobs -rp | wc -l) -ge $NPAR ]; do sleep 2; done
  if [ $kind = U ]; then run_unit $a $b < /dev/null & else run_probe $a < /dev/null & fi
  sleep 8     # stagger model loads (each process reads the 31 GB checkpoint)
done < $JOBS
wait
$PY $D/summarize_step.py "$O" "$STEP" >> $R/SUMMARY_b300.tsv 2>> $L
say "ALL_DONE step $STEP in $(( $(date +%s) - T0 )) s: $(tail -1 $R/SUMMARY_b300.tsv)"
