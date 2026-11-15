#!/bin/bash
# New eval pod, 2026-11-15: radar numbers for va9_t (best average: v_a 2/3 + 31k 1/6 + 32k 1/6; full suite avg8 69.00, MMLU 51.79, Pro 29.87, GSM8K 60.88) in the OLMo protocol,
# exactly as olmo_vb.sh did for v_b: ARC-E / ARC-C / OBQA unconditional normalisation and HellaSwag / PIQA per-token
# (unc_score.py, batch 1, no BOS, control = lm-eval acc / acc_norm reproduced), TruthfulQA MC2 0-shot, COPA 0-shot, and
# MBPP 3-shot for the code axis. WinoGrande / BoolQ / SciQ / GSM8K / MMLU / HumanEval come from va9_t's full eval.
# First caches COPA / TruthfulQA / MBPP online (they were cached on the old pod only). Log /opt/t18/unc/run_va9t.log
R=/opt/keyframe-v12-20261106; O=/opt/t18/unc; CK=/opt/t18/soup2728/va9_t.f16.pt; mkdir -p $O; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
say() { echo "$(date -u +%T) OLMOVA9T $*" >> $O/run_va9t.log; }
HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 $PY -c "
from lm_eval.tasks import TaskManager; TaskManager().load(['copa', 'truthfulqa_mc2', 'truthfulqa_mc1', 'mbpp', 'mbpp_plus'])" > $O/cache_va9t.log 2>&1
say "cache rc=$?"
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
[ -s $O/va9t_unc.json ] || { gpu $PY $O/unc_score_v3.py --ckpt $CK --out $O/va9t_unc.json --mem-frac 0.5 --batch 1 --bos 0 > $O/run_va9t_unc.log 2>&1; say "unc rc=$? $(tr -d '\n ' < $O/va9t_unc.json 2>/dev/null)"; }
[ -s $O/va9t_ptok.json ] || { gpu $PY $O/unc_score_v3.py --ckpt $CK --out $O/va9t_ptok.json --tasks piqa,hellaswag --uncond 0 --batch 1 --mem-frac 0.5 > $O/run_va9t_ptok.log 2>&1; say "ptok rc=$? $(tr -d '\n ' < $O/va9t_ptok.json 2>/dev/null)"; }
ls $O/extra_va9t/*.json > /dev/null 2>&1 || { gpu $PY runs17/fulleval7b.py --ckpt $CK --out $O/extra_va9t --mem-frac 0.5 --specs truthfulqa_mc2,truthfulqa_mc1,copa:0:16 mbpp:3:32 > $O/extra_va9t.log 2>&1; say "extra rc=$? $(grep -a '^FULLEVAL_DONE' $O/extra_va9t.log | cut -c1-200 | tr '\n' ' ')"; }
say OLMOVA9T_DONE
