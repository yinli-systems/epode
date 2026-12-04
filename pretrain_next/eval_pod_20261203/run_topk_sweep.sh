#!/bin/bash
# run_topk_sweep.sh STEP: inference-time top-k sweep of one
# checkpoint (no retraining): held-out BPB at top-1/2/3/4/6/8 (topk_bpb_sweep.py), then the capability probe at each top-k != 2
# (top-2 already ran via run_capability_probe.sh). Configs full_C_k<K>.json differ from full_C.json only in top_k. GPU must be free.
set -u; S=$(printf %07d $1); D=/opt/flag_eval; O=$D/results/topk; mkdir -p $O; LOG=$O/sweep_step$S.log
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy" >> $LOG; exit 3; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_HUB_OFFLINE=1 \
  TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
PY=/opt/omni-tide-20261102/.venv/bin/python
for K in 1 3 4 6 8; do $PY -c "import json; c = json.load(open('$D/full_C.json')); c['top_k'] = $K; json.dump(c, open('$D/full_C_k$K.json', 'w'), indent=1)"; done
echo "$(date -u +%T) bpb sweep" > $LOG
CUDA_VISIBLE_DEVICES=0 $PY $D/topk_bpb_sweep.py $D/ckpt/step_$S.pt $O/bpb_step$S.json 1,2,3,4,6,8 >> $LOG 2>&1; echo "$(date -u +%T) bpb rc=$?" >> $LOG
for K in 1 3 4 6 8; do
  PROBE_CFG=$D/full_C_k$K.json CUDA_VISIBLE_DEVICES=0 $PY $D/capability_probe.py $D/ckpt/step_$S.pt $O/probe_step${S}_k$K.json $O/probe_step${S}_k$K.md > $O/probe_step${S}_k$K.log 2>&1
  echo "$(date -u +%T) probe k=$K rc=$? $(grep PROBE_DONE $O/probe_step${S}_k$K.log | cut -c12-)" >> $LOG
done
echo "$(date -u +%T) TOPK_SWEEP_DONE" >> $LOG
