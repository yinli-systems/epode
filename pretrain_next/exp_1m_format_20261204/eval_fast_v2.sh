#!/bin/bash
# eval_fast.sh.
# Replaces eval_arms_v2.sh / eval_arms_gen.sh / eval_k.sh with the same tests, but:
#   1 fast path: the np2 port (model_np2: Triton fused MoE / prefill / decode step, CUDA-graph greedy decode), validated on the A40 (NLL 1.91218
#     vs 1.91222, units 1.4-1.9x faster). Gate on THIS GPU first (fast_check.py torch vs np2 on the first checkpoint): |mean NLL diff| <= 0.002
#     nats/token, top-1 agreement >= 98%, greedy continuations identical on >= 9 of 12 prompts; otherwise the torch path is used.
#   2 NW workers share the one B300 (weights ~31 GB per process, 275 GB on the card), pulling jobs from one queue (mkdir claim), most
#     important first; loglikelihood batches fixed at 32 so concurrent processes cannot mis-size 'auto'.
#   3 resume: a job whose output JSON already exists is skipped (base7000 / armA mc_leak and stop_rep ran before the pause).
# Usage: eval_fast_v2.sh WAIT_ARM "ARM:SET ..." (SET = full | base | k | r; v2 12-04 23:50: set r = router arms: fresh/main_v2 BPB, MMLU cloze, avg7, HellaSwag). Writes EVAL_FAST_DONE <tag> to /opt/exp/eval.log, and the
# markers EVAL_ARMS_DONE / EVAL_ARMS_GEN_DONE when tag = main (the K queue waits for them).
set -u; E=/opt/exp; D=/opt/flag_eval; L=$E/eval.log; PY=/opt/omni-tide-20261102/.venv/bin/python
WAIT_ARM=$1; SPEC=$2; TAG=${TAG:-main}; NW=${NW:-4}; Q=$E/eval/q_$TAG; mkdir -p $Q
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 CUDA_VISIBLE_DEVICES=0 PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv
TORCHENV="EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0 EPODE_FAST_GEN=0"
FASTENV="EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1"
ckpt(){ [ $1 = base7000 ] && echo $E/single_step7000/step_0007000.pt || ls $E/runs/$1/step_*.pt | grep -v step_0007000 | sort | tail -1; }   # K arms stop at 7030
# ---- wait for the arm being trained (its trainer must have exited: ARM_DONE in its log)
if [ "$WAIT_ARM" != none ]; then until grep -q "ARM_DONE $WAIT_ARM" $E/runs/$WAIT_ARM.log 2>/dev/null; do sleep 20; done; fi
say "eval_fast[$TAG] start: $SPEC (NW=$NW)"
# ---- fast-path gate (once per pod; result cached in $E/eval/fastpath.ok / .bad)
if [ ! -e $E/eval/fastpath.ok ] && [ ! -e $E/eval/fastpath.bad ]; then
  first=$(echo $SPEC | awk '{print $1}' | cut -d: -f1); CK=$(ckpt $first)
  env $TORCHENV $PY $E/fast_check.py $CK $E/eval/fc_torch.json > $E/eval/fc_torch.log 2>&1
  env $FASTENV $PY $E/fast_check.py $CK $E/eval/fc_fast.json > $E/eval/fc_fast.log 2>&1
  v=$($PY - <<'PY'
import json
try:
    a = json.load(open("/opt/exp/eval/fc_torch.json")); b = json.load(open("/opt/exp/eval/fc_fast.json"))
except Exception as e:
    print("BAD missing", e); raise SystemExit
nt = sum(len(x) for x in a["top1"]); dn = abs(sum(a["nll"]) - sum(b["nll"])) / nt
agree = sum(p == q for x, y in zip(a["top1"], b["top1"]) for p, q in zip(x, y)) / nt
same = sum(x == y for x, y in zip(a["gen"], b["gen"]))
ok = dn <= 0.002 and agree >= 0.98 and same >= 9
print(("OK" if ok else "BAD"), json.dumps(dict(nll_diff_per_tok=round(dn, 5), top1_agree=round(agree, 4), gen_identical=f"{same}/12",
      fwd_s=(a["fwd_s"], b["fwd_s"]), gen_s=(a["gen_s"], b["gen_s"]))))
PY
)
  say "fast-path gate: $v"; case "$v" in OK*) echo "$v" > $E/eval/fastpath.ok;; *) echo "$v" > $E/eval/fastpath.bad;; esac
fi
[ -e $E/eval/fastpath.ok ] && MODELENV=$FASTENV || MODELENV=$TORCHENV; say "eval_fast[$TAG] model path: $( [ -e $E/eval/fastpath.ok ] && echo np2-fast || echo torch )"
# ---- job list (priority order, interleaved over arms)
unit(){ awk -F'\t' -v n=$1 '$1==n' $E/eval/units_plan/units.tsv; }
J=$Q/jobs.tsv; : > $J
add(){ echo -e "$1\t$2\t$3\t$4" >> $J; }   # arm  name  output  command
for kind in ${KINDS:-mcq_gen mc_leak mcq mmlu5_s0of3 mmlupro5_s0of4 mcq_many fresh_bpb gsm8k5_hash avg7_0 mmlu_cloze5_s0of4 main_v2 hellaswag0_s0of2 rbbh_fs3_s0of2 cmmlu0 gsm8k_cot8_s0of2 probe stop_rep}; do   # KINDS (12-04 23:59): subset, user deadline 04:00 Dubai
  for as in $SPEC; do arm=${as%%:*}; set_=${as##*:}; CK=$(ckpt $arm); O=$E/eval/$arm; mkdir -p $O/units
    case "$set_:$kind" in
      base:mcq_gen|base:mcq|base:mcq_many|full:*) ;;
      k:mcq_gen|k:mc_leak|k:fresh_bpb|k:avg7_0|k:mmlu_cloze5_s0of4|k:main_v2|k:hellaswag0_s0of2|k:mcq) ;;
      r:fresh_bpb|r:avg7_0|r:mmlu_cloze5_s0of4|r:main_v2|r:hellaswag0_s0of2) ;;
      *) continue;;
    esac
    case $kind in
      mcq_gen)  add $arm $kind $O/mcq_gen.json "$PY $E/mcq_gen_diag.py $CK $D/full_C.json $O/mcq_gen.json";;
      mc_leak)  add $arm $kind $O/mc_leak.json "$PY $E/mc_leak_probe.py $CK $D/full_C.json $O/mc_leak.json";;
      mcq)      add $arm $kind $O/mcq.json "env MCQ_CONDS=0,5,5r $PY $E/mcq_fewshot_probe.py $CK $D/full_C.json $O/mcq.json";;
      mcq_many) add $arm $kind $O/mcq_many.json "$PY $E/mcq_many_probe.py $CK $D/full_C.json $O/mcq_many.json";;
      fresh_bpb) add $arm $kind $O/fresh_bpb.json "$PY $D/fresh_bpb.py $CK $D/full_C.json $D/fresh_bpb_v1 $O/fresh_bpb.json";;
      main_v2)  add $arm $kind $O/suite/DONE "bash -c '$PY $D/suite_bpb.py $CK $D/full_C.json $O/suite $arm /opt/pretrain_next/evalsci/valsuite/main_v2 && touch $O/suite/DONE'";;
      gsm8k5_hash) add $arm unit_$kind $O/units/gsm8k5_hash.json "env FE_SAMPLES=$E/eval/gsm8k_half.json FE_MAXBS=0 $PY $D/flag_eval.py $CK $D/full_C.json $O/units/gsm8k5_hash.json gsm8k 5 64";;
      probe)    add $arm $kind $O/probe.json "env PROBE_CFG=$D/full_C.json $PY $D/capability_probe.py $CK $O/probe.json $O/probe.md";;
      stop_rep) add $arm $kind $O/stop_rep.json "$PY $D/stop_rep_test.py $CK $O/stop_rep.json";;
      *) IFS=$'\t' read -r name tasks nfs bs mb inc smp <<< "$(unit $kind)"; [ -n "${name:-}" ] || continue
         [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""; [ "$bs" = auto ] && bs=32
         add $arm unit_$kind $O/units/$kind.json "env FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb $PY $D/flag_eval.py $CK $D/full_C.json $O/units/$kind.json $tasks $nfs $bs";;
    esac
  done
done
say "eval_fast[$TAG] $(wc -l < $J) jobs"
worker(){ local w=$1 i=0 arm name out cmd t0
  while IFS=$'\t' read -r arm name out cmd; do i=$((i+1))
    mkdir $Q/claim_$i 2>/dev/null || continue
    if [ -s "$out" ]; then say "eval_fast[$TAG] $arm $name skipped (exists)"; continue; fi
    t0=$(date +%s); env $MODELENV bash -c "$cmd" > $E/eval/$arm/$name.log 2>&1
    say "eval_fast[$TAG] w$w $arm $name rc=$? $(( $(date +%s)-t0 )) s"
  done < $J; }
for w in $(seq 1 $NW); do worker $w & sleep 25; done; wait
say "EVAL_FAST_DONE $TAG"
[ $TAG = main ] && { say EVAL_ARMS_DONE; say EVAL_ARMS_GEN_DONE; }
