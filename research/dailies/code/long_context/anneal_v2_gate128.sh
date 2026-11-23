#!/usr/bin/env bash
set -euo pipefail
# Wait for the exact v2 4-GPU torchrun PID, then gate all four GPUs in parallel.
TRAIN_PID=${TRAIN_PID:-3672181}
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 15; done
ROOT=/workspace/video-model/keyframe/lc_1m_r84_20261102
CK=/root/keyframe/lc_1m_r84_20261102_anneal_avg8_v2_long10/post_s000128.pt
test -s "$CK"
export PYTHONPATH=/root/keyframe:/root/keyframe/runs/deploy78
export PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR=/root/keyframe/lc_inductor_r84
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/keyframe/.venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$PY" /root/keyframe/unibench_ropeaware.py \
 --model "kf:$CK" --name v2_long10_s64 \
 --out "$ROOT/anneal_v2_long10_s128_mc.json" --tasks mc \
 > "$ROOT/anneal_v2_long10_s128_mc.out" 2>&1 & P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" /root/keyframe/lc_1m_r84_20261102_eval_multisource.py \
 "$CK" "$ROOT/val_pack_quality_v2" "$ROOT/anneal_v2_long10_s128_nll.json" \
 --seq 32768 --windows 8 --seed 918217 --theta_global 1000000 \
 > "$ROOT/anneal_v2_long10_s128_nll.out" 2>&1 & P1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" /root/keyframe/lc_1m_r84_20261102_eval_grounded_stream_gate.py \
 "$CK" "$ROOT/grounded_sft_v1/val" "$ROOT/anneal_v2_long10_s128_qa12.json" \
 --seq 32768 --max_examples 12 --skip_examples 0 --prompt_format plain \
 --theta_global 1000000 --max_new 16 \
 > "$ROOT/anneal_v2_long10_s128_qa12.out" 2>&1 & P2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" /root/keyframe/lc_ext_eval/longbench_v2_sampled_eval.py run \
 --dataset /root/keyframe/lc_ext_eval/longbenchv2/data.json \
 --manifest /root/keyframe/lc_ext_eval/longbenchv2/sampled_manifest.json \
 --ckpt "$CK" --out "$ROOT/anneal_v2_long10_s128_longbench27.json" \
 --budgets 32768,131072,1048576 \
 > "$ROOT/anneal_v2_long10_s128_longbench27.out" 2>&1 & P3=$!
wait "$P0"; wait "$P1"; wait "$P2"; wait "$P3"
echo "GATE_V2_128_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
