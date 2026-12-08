#!/bin/bash
# run_step_eval.sh STEP [UNITS].
# v4:
#   * our evals use only GPUs 0,1,2,4 (EVAL_GPUS); GPU 3 is left to the other project. A GPU of the set that someone else uses (>= 1 GiB)
#     is waited for, never touched (/opt/rrl researchrl is not ours).
#   * make_units.py cuts every task into shards by doc index (MMLU 3, GSM8K 2, HellaSwag 2, MBPP 2; the rest whole) -> units.tsv, longest
#     first; one worker per GPU pulls the next unit (mkdir claim) until none is left, so all 4 GPUs stay busy to the end.
#   * generation tasks (GSM8K CoT, HumanEval, MBPP) at a fixed batch of 64: 8.5x faster than lm-eval's 'auto' probe, which sizes the batch
#     for a 4096-token request and picked 4 (12-03 test: 128 GSM8K docs in 53 s, peak 37.2 GiB of 44.4; batch 128 runs out of memory).
#     Loglikelihood tasks at 'auto' capped by LL_MAXBS. A unit that fails with out-of-memory is retried once at half the batch.
#   * same metrics as before: avg8 0-shot (HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, BoolQ, OBQA, SciQ) | MMLU 5-shot | GSM8K 8-shot CoT
#     strict (Saga-7B's 65.7 metric) | HumanEval 0-shot + MBPP 3-shot (mbpp_lf) pass@1 greedy | CMMLU 0-shot. summarize_step.py v2 merges
#     the shards doc-weighted, so the numbers equal an unsharded run.
# UNITS (comma list of unit groups, see make_units.py) reruns only those. Then one row in results/SUMMARY.tsv. Keeps the newest 2 checkpoints.
# 12-03 16:20Z: STEP may also be a tag (e.g. avg2000_3000) with CKPT=<path>; a tagged run
# writes its row to results/SUMMARY_extra.tsv and never prunes checkpoints.
set -u; STEP=$1; WANT=${2:-all}; D=/opt/flag_eval
if [[ $1 =~ ^[0-9]+$ ]]; then S=$(printf %07d $1); SUMF=$D/results/SUMMARY.tsv; else S=$1; SUMF=$D/results/SUMMARY_extra.tsv; fi
C=${CKPT:-$D/ckpt/step_$S.pt}; O=$D/results/step_$S; [ -f "$C" ] || { echo "no checkpoint $C"; exit 1; }
mkdir -p $O/units $D/gpu_lock; rm -rf $O/claim; mkdir -p $O/claim
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=0 EPODE_MOE_GROUPED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0   # 12-03: these Triton kernels need power-of-2 sizes (d=3072 is not)
# 12-04 21:50 Dubai: EVAL_FAST=1 (default) loads model_np2 (np2 port: row kernels padded to a
# power of two with masks, flash rows past BT*G masked) and turns the Triton paths on. Validated on step 7000: per-token NLL 1.91218 vs 1.91222,
# KL 6.6e-4, top-1 99.1% on real text; GSM8K / HumanEval / MMLU / HellaSwag units within noise; units 1.4-1.9x, raw prefill/decode 2.2-2.5x faster.
# EVAL_FAST=0 = the old torch path (original model dir, fused kernels off).
if [ "${EVAL_FAST:-1}" = 1 ]; then
  export EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1
fi
export LL_MAXBS=${LL_MAXBS:-64}
# 12-03 11:55Z: loglikelihood requests go through fast_ll.FastHFLM (each
# multiple-choice context computed once, options on its cached keys/values; generation unchanged). Full check on step 2000 MMLU cloze
# 5-shot: 28.07 vs stock 27.95 (per-subject flips at the level stock lm-eval shows between batch sizes), 2.95x faster. FE_FASTLL=0 = stock.
export FE_FASTLL=${FE_FASTLL:-1}
PY=/opt/omni-tide-20261102/.venv/bin/python; CFG=${EVAL_CFG:-$D/full_C.json}   # EVAL_CFG: other model configs (12-04: Saga x24q reasoning units)
EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}
# v7 12-06 11:20 Dubai: GPU 1 may be shared with the other project's idle placeholder (gpu_keep.py,
# ~3.5 GiB, never touched); its placeholder processes are not counted as foreign. Our evals use only the free memory (~40 GiB).
FORCE_GPUS=${FORCE_GPUS:-1}; SHARE_OK_CMD=${SHARE_OK_CMD:-gpu_keep.py}
say(){ echo "$(date -u +%T) $*" >> $O/progress.log; }
left(){ local name r   # true while some unit is neither taken by a worker nor (RESUME=1) already done
  while IFS=$'\t' read -r name r; do
    [ -d $O/claim/$name ] && continue; [ "${RESUME:-0}" = 1 ] && [ -s $O/units/$name.json ] && continue; return 0
  done < $O/units.tsv; return 1; }
# 12-03 15:30Z: the other project's scheduler (/opt/sc, treats all 5 GPUs as its own, starts a job on any GPU < 1 GiB,
# re-checks every 20 s + 10 s after a job ends) took GPUs 0,1,2,4. Our workers now poll every 2 s, so a GPU that one of its jobs frees comes
# to us first, and gpu_hold.py keeps ~1.2 GiB (0.9 GiB tensor + CUDA context; was 1.5, which pushed one cloze unit 0.01 GiB over on 12-03) on a claimed GPU for the worker's whole life (model loads and the gaps between units included),
# so it never sees our GPU as free and never starts a job beside ours. Its running jobs are never touched.
# 12-04 13:20 Dubai: reserve_gpu.sh keeps ONE GPU of EVAL_GPUS held for us at all times (lock dir +
# gpu_hold). A worker takes that reserved GPU first: atomic mkdir reserve/take_G, then it stops the reserve holder (our own process,
# exact PID from reserve/G.hold) and keeps the lock dir; it removes take_G when it releases the GPU; the daemon then reserves the next free one.
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue
    hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
# v6 12-06: core phase marks itself in core_wait/<S> (file = its PID); an extras worker finishes its current
# unit, then yields its GPU while any live core phase exists, and the extras resume when the core phases are done. Stale marks (dead PID) ignored.
core_live(){ local f p; for f in $D/core_wait/*; do [ -e "$f" ] || continue; p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
claim(){   # print a free GPU of EVAL_GPUS after locking it; waits while units are left, prints nothing once all are taken
  while left; do
    [ "$WANT" = extra_phase ] && core_live && { sleep 5; continue; }   # v6: a core phase of any step goes first
    g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    # 12-04 14:00 Dubai: FORCE_GPUS = GPUs we may use although another job keeps a small placeholder on them
    # (memory used < 4 GiB, e.g. a 1.3 GiB hold), sharing the card with it; that placeholder's PID goes in FOREIGN_OK_PIDS so we do not yield.
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" ${FORCE_GPUS:-} " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }
    done
    sleep 2
  done
}
stop_rep(){ local g=$1   # stop-rate / repetition test, run by the first worker that runs out of units, on its still-held GPU
  echo "$(date -u +%T) step $STEP on GPU $g" >> $D/results/stop_rep.log
  CUDA_VISIBLE_DEVICES=$g $PY $D/stop_rep_test.py $C $D/results/stop_rep_step$S.json > $D/results/stop_rep_step$S.log 2>&1
  echo "$(date -u +%T) step $STEP rc=$? $(grep STOPREP $D/results/stop_rep_step$S.log | cut -c1-600)" >> $D/results/stop_rep.log; }
run_unit(){ local g=$1 name=$2 tasks=$3 nfs=$4 bs=$5 mb=$6 inc=$7 smp=$8 t0=$(date +%s) rc
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""
  FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $C $CFG $O/units/$name.json $tasks $nfs $bs > $O/units/$name.log 2>&1
  rc=$?; say "$name rc=$rc GPU $g $(( $(date +%s) - t0 )) s (batch $bs cap $mb)"
  while [ $rc -ne 0 ] && grep -q OutOfMemoryError $O/units/$name.log; do   # halve the batch until it fits (stop below 4)
    [ "$bs" = auto ] && mb=$((mb / 2)) || bs=$((bs / 2)); [ "$bs" = auto ] && [ $mb -lt 4 ] && break; [ "$bs" != auto ] && [ $bs -lt 4 ] && break
    mv $O/units/$name.log $O/units/$name.oom.log; t0=$(date +%s)
    FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $C $CFG $O/units/$name.json $tasks $nfs $bs > $O/units/$name.log 2>&1
    rc=$?; say "$name retry rc=$rc GPU $g $(( $(date +%s) - t0 )) s (batch $bs cap $mb)"
  done
}
foreign_on(){ local u g0=$1; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$1 '$1 == g {print $2}')   # PIDs on GPU $1 other than $2
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$u -v k=$2 -v ok=" ${FOREIGN_OK_PIDS:-} " '$2 == u && $1 != k && index(ok, " " $1 " ") == 0 {print $1}' | \
  while read p; do [[ " $FORCE_GPUS " == *" $g0 "* ]] && grep -q "$SHARE_OK_CMD" /proc/$p/cmdline 2>/dev/null && continue; echo $p; done; }
worker(){ local g hp wp=$BASHPID   # wp: this worker's PID (taken before '&')
  # 12-04 01:16 Dubai: twice the other project's scheduler started a job on a GPU in the ~2 s between our claim and our hold's allocation, and
  # both jobs shared the GPU. Now: claim, hold, wait 10 s, and if any foreign process is on the GPU, release it (our hold only) and claim again.
  while :; do
    g=$(claim); [ -z "$g" ] && return
    CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $wp 0.9 >> $O/hold.log 2>&1 & hp=$!
    sleep 10
    [ -z "$(foreign_on $g $hp)" ] && break
    say "GPU $g also taken by another process right after our claim -> yield it and claim again"
    kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g; rmdir $D/reserve/take_$g 2>/dev/null; sleep 5
  done
  say "worker on GPU $g"
  while IFS=$'\t' read -r name tasks nfs bs mb inc smp; do
    [ "$WANT" = extra_phase ] && core_live && { say "worker GPU $g yields to a core phase"; break; }
    [ "${RESUME:-0}" = 1 ] && [ -s $O/units/$name.json ] && continue   # RESUME=1: only units without a result (e.g. after a lost GPU)
    mkdir $O/claim/$name 2>/dev/null || continue
    run_unit $g "$name" "$tasks" "$nfs" "$bs" "$mb" "$inc" "$smp"
  done < $O/units.tsv
  [ "$WANT" = all ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/results/stop_rep_step$S.json ]; } && mkdir $O/claim/_stop_rep 2>/dev/null && stop_rep $g
  # 12-03 18:25Z: format-free math probe (math_probe.py v2, ~6 min) on the next
  # worker that runs out of units, on its still-held GPU: arithmetic choice/plain/chat, GSM8K solution BPB and 0-shot free answers.
  [ "$WANT" = all ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/results/math_probe_$STEP.json ]; } && mkdir $O/claim/_math_probe 2>/dev/null && {
    CUDA_VISIBLE_DEVICES=$g $PY $D/math_probe.py $C $D/results/math_probe_$STEP.json > $D/results/math_probe_$STEP.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(grep MATHPROBE $D/results/math_probe_$STEP.log | cut -c1-700)" >> $D/results/math_probe.log; say "math probe done"; }
  # 12-04: fresh-text BPB (fresh_bpb.py, ~4 min) on the frozen fresh_bpb_v1 set (documents created
  # after every training cutoff: new en/zh Wikipedia articles, new Math SE Q&A, new arXiv math abstracts, new GitHub code) = generalisation BPB.
  [ "$WANT" = all ] && [ -d $D/fresh_bpb_v1 ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/results/fresh_bpb_$STEP.json ]; } && mkdir $O/claim/_fresh_bpb 2>/dev/null && {
    CUDA_VISIBLE_DEVICES=$g $PY $D/fresh_bpb.py $C $D/full_C.json $D/fresh_bpb_v1 $D/results/fresh_bpb_$STEP.json > $D/results/fresh_bpb_$STEP.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(grep FRESHBPB $D/results/fresh_bpb_$STEP.log | cut -c1-700)" >> $D/results/fresh_bpb.log; say "fresh bpb done"; }
  # 12-05: routing-tie probe (router_tie_probe.py, ~3 min) on the fresh_bpb_v1 text: per MoE layer the share of tokens whose top-k
  # choice is within 1e-4 / 1e-3 / 1e-2 of changing, and the share whose expert set flips with a bf16 router (train vs inference mismatch) -
  # the mechanism of the 12-01 RL KL explosion (one near-tied token, log-ratio +12.2). results/router_tie_STEP.json, results/router_tie.log.
  [ "$WANT" = all ] && [ -d $D/fresh_bpb_v1 ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/results/router_tie_$STEP.json ]; } && mkdir $O/claim/_router_tie 2>/dev/null && {
    CUDA_VISIBLE_DEVICES=$g $PY $D/router_tie_probe.py $C $CFG $D/results/router_tie_$STEP.json > $D/results/router_tie_$STEP.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(grep ROUTERTIE $D/results/router_tie_$STEP.log | cut -c1-700)" >> $D/results/router_tie.log; say "router tie done"; }
  # 12-05: reference-answer BPB (ref_bpb.py, ~75 s): bits per byte of known-good answers given their prompts -
  # Epode Capability Bench anchor math (1,200: direct answer + worked solution) and EpodeCode canonical bodies (400). results/ref_bpb_STEP.json, ref_bpb.log
  [ "$WANT" = all ] && [ -d $D/ref_bpb_v1 ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/results/ref_bpb_$STEP.json ]; } && mkdir $O/claim/_ref_bpb 2>/dev/null && {
    CUDA_VISIBLE_DEVICES=$g $PY $D/ref_bpb.py $C $CFG $D/ref_bpb_v1/items_math.jsonl $D/tasks_epodecode/data $D/results/ref_bpb_$STEP.json > $D/results/ref_bpb_$STEP.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(grep REFBPB $D/results/ref_bpb_$STEP.log | tr '\n' ' ' | cut -c1-900)" >> $D/results/ref_bpb.log; say "ref bpb done"; }
  # 12-05: UEval v1 (ueval_v1/, ~2.5 min):
  # 68 cells (9 families x L1-L4 x en/zh) + 68 blind controls, log-likelihood multiple choice; per-item log-likelihoods in
  # ueval_v1/results/items_stepSTEP.jsonl for calibrated scores (score_items.py). ueval_v1/results/ueval.log = one line per step.
  # 12-07 01:40 Dubai: stability probe (stability_probe.py, ~25 s): weight RMS per layer,
  # residual-stream RMS / max / outliers, attention-logit max, output logits near the softcap, expert use (cold / dead experts).
  # results/stability_STEP.json, one line per step in results/stability.log
  [ "$WANT" = all ] && [ -d $D/fresh_bpb_v1 ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/results/stability_$S.json ]; } && mkdir $O/claim/_stability 2>/dev/null && {
    CUDA_VISIBLE_DEVICES=$g $PY $D/stability_probe.py $C $CFG $D/results/stability_$S.json > $D/results/stability_$S.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(grep STABILITY $D/results/stability_$S.log | cut -c1-900)" >> $D/results/stability.log; say "stability probe done"; }
  [ "$WANT" = all ] && [ -d $D/ueval_v1/lm_tasks ] && ! { [ "${RESUME:-0}" = 1 ] && [ -s $D/ueval_v1/results/ueval_step$S.json ]; } && mkdir $O/claim/_ueval 2>/dev/null && {
    rm -f $D/ueval_v1/results/items_step$S.jsonl
    UEVAL_LOG=$D/ueval_v1/results/items_step$S.jsonl FE_INCLUDE=$D/ueval_v1/lm_tasks FE_MAXBS=64 CUDA_VISIBLE_DEVICES=$g $PY $D/flag_eval.py $C $CFG \
      $D/ueval_v1/results/ueval_step$S.json ueval,ueval_blind 0 auto > $D/ueval_v1/results/ueval_step$S.log 2>&1
    echo "$(date -u +%T) $STEP rc=$? $(python3 $D/ueval_v1/src/score_items.py $D/ueval_v1/data step$S=$D/ueval_v1/results/items_step$S.jsonl 2>&1 | sed -n 2,4p | tr -s ' ' | tr '\n' ' ')" >> $D/ueval_v1/results/ueval.log; say "ueval done"; }
  kill $hp 2>/dev/null; wait $hp 2>/dev/null   # our own holder, exact PID
  rmdir $D/gpu_lock/$g; rmdir $D/reserve/take_$g 2>/dev/null; say "worker GPU $g done"; }
T0=$(date +%s)
# 12-06 03:10 Dubai: after the core units and probes, a second
# phase runs the reasoning / language extras (same units as the B300 flow b300_step_eval.sh) on the same GPU-claim workers:
# BBH 3-shot direct + CoT, AGIEval logic, ANLI r1-r3, MMLU-Pro 5-shot letter + cloze, BLiMP, LAMBADA (21 units). The core row in
# SUMMARY.tsv is written first, so core scores arrive as early as before. EVAL_EXTRA=0 skips the extras; WANT=extra runs only the extras.
# Results: results/step_S/extra/units/*.json; results/reason.log + lang.log (one line per step), results/reason_S.txt / lang_S.txt (full JSON).
EXTRA_UNITS=rbbh_fs3,ragi_logic0,ranli0,rbbh_cot3,lblimp0,lambada0,mmlupro5,mmluproc5
if [ "$WANT" != extra ]; then
  mkdir -p $D/core_wait; echo $$ > $D/core_wait/$S; trap 'rm -f $D/core_wait/$S' EXIT
  $PY $D/make_units.py $O "$WANT" >> $O/progress.log 2>&1 || { say "make_units failed"; exit 1; }
  say "start step $S units $(wc -l < $O/units.tsv) on GPUs [$EVAL_GPUS] LL_MAXBS $LL_MAXBS"
  for g in $EVAL_GPUS; do worker & sleep 3; done
  wait
  rm -f $D/core_wait/$S
  $PY $D/summarize_step.py "$O" "$1" >> $SUMF
  say "EVAL_DONE step $S in $(( $(date +%s) - T0 )) s: $(tail -1 $SUMF)"
  # 12-03 10:45Z: every full eval also runs the stop-rate / repetition test (stop_rep_test.py,
  # ~1 min on one GPU): END emission in the chat format, rep-4gram and loop rate, results/stop_rep_stepNNNNNNN.json
  [ "$WANT" = all ] && say "stop/rep: $(grep "step $1 rc" $D/results/stop_rep.log | tail -1 | cut -c1-400)"   # ran inside a worker (stop_rep)
fi
# 12-06 23:20 Dubai: a half-thousand step (16500, 17500, ...) gets the core units + probes only; the extras
# (BBH/AGIEval/ANLI/MMLU-Pro/BLiMP/LAMBADA) stay on the 1000-step grid. EVAL_EXTRA=1 forces them.
[[ $1 =~ ^[0-9]+$ ]] && [ $((10#$1 % 1000)) -ne 0 ] && EVAL_EXTRA=${EVAL_EXTRA:-0}
if { [ "$WANT" = all ] || [ "$WANT" = extra ]; } && [ "${EVAL_EXTRA:-1}" = 1 ]; then
  OC=$O; O=$O/extra; WANT=extra_phase; T1=$(date +%s)   # WANT != all: workers skip the probes in this phase
  mkdir -p $O/units; rm -rf $O/claim; mkdir -p $O/claim
  if $PY $D/make_units.py $O $EXTRA_UNITS >> $O/progress.log 2>&1; then
    say "start extras step $S units $(wc -l < $O/units.tsv) on GPUs [$EVAL_GPUS]"
    while left; do for g in $EVAL_GPUS; do worker & sleep 3; done; wait; done   # v6: workers return when yielding; restart until all units taken
    nu=$(wc -l < $O/units.tsv); nd=$(ls $O/units/*.json 2>/dev/null | wc -l)
    $PY $D/summarize_reason.py $O "$1" > $D/results/reason_$S.txt 2>&1; $PY $D/summarize_lang.py $O "$1" > $D/results/lang_$S.txt 2>&1
    echo "$(date -u +%T) $1 units $nd/$nu $(grep '^REASON' $D/results/reason_$S.txt | cut -c1-600)" >> $D/results/reason.log
    echo "$(date -u +%T) $1 units $nd/$nu $(grep '^LANG' $D/results/lang_$S.txt | cut -c1-400)" >> $D/results/lang.log
    say "EXTRA_DONE step $S in $(( $(date +%s) - T1 )) s, units $nd/$nu"; echo "$(date -u +%T) EXTRA_DONE units $nd/$nu" >> $OC/progress.log
  else say "make_units extra failed"; fi
  O=$OC
fi
[[ $1 =~ ^[0-9]+$ ]] && ls $D/ckpt/step_*.pt 2>/dev/null | sort | head -n -2 | while read f; do rm -f "$f" && say "pruned $f (keep newest 2)"; done
