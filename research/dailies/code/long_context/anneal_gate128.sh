#!/usr/bin/env bash
set -euo pipefail
# Wait for the 128-step, 4-GPU training pilot to exit before scheduling full GPU gates.
# Multiple-choice evaluation is RoPE-metadata-aware (see unibench_ropeaware.patch).
TRAIN_PID=3648617
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 15; done
ROOT=/workspace/video-model/keyframe/lc_1m_r84_20261102
ACTIVE=/root/keyframe/lc_1m_r84_20261102_anneal_avg8_v1
PACK="$ROOT/val_pack_quality_v2"
VAL="$ROOT/grounded_sft_v1/val"
export PYTHONPATH=/root/keyframe:/root/keyframe/runs/deploy78
export PYTHONHASHSEED=0
export TORCHINDUCTOR_CACHE_DIR=/root/keyframe/lc_inductor_r84
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/keyframe/.venv/bin/python
for STEP in 000064 000128; do test -s "$ACTIVE/post_s${STEP}.pt"; done
CUDA_VISIBLE_DEVICES=0 "$PY" /root/keyframe/unibench_ropeaware.py --model "kf:$ACTIVE/post_s000064.pt" --name "anneal_avg8_s64" --out "$ROOT/anneal_avg8_s64_mc.json" --tasks mc > "$ROOT/anneal_avg8_s64_mc.out" 2>&1 & P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" /root/keyframe/unibench_ropeaware.py --model "kf:$ACTIVE/post_s000128.pt" --name "anneal_avg8_s128" --out "$ROOT/anneal_avg8_s128_mc.json" --tasks mc > "$ROOT/anneal_avg8_s128_mc.out" 2>&1 & P1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" /root/keyframe/lc_1m_r84_20261102_eval_multisource.py "$ACTIVE/post_s000064.pt" "$PACK" "$ROOT/anneal_avg8_s64_nll.json" --seq 32768 --windows 8 --seed 918217 --theta_global 1000000 > "$ROOT/anneal_avg8_s64_nll.out" 2>&1 & P2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" /root/keyframe/lc_1m_r84_20261102_eval_multisource.py "$ACTIVE/post_s000128.pt" "$PACK" "$ROOT/anneal_avg8_s128_nll.json" --seq 32768 --windows 8 --seed 918217 --theta_global 1000000 > "$ROOT/anneal_avg8_s128_nll.out" 2>&1 & P3=$!
wait "$P0"; wait "$P1"; wait "$P2"; wait "$P3"
CUDA_VISIBLE_DEVICES=0 "$PY" /root/keyframe/lc_1m_r84_20261102_eval_grounded_stream_gate.py "$ACTIVE/post_s000064.pt" "$VAL" "$ROOT/anneal_avg8_s64_qa12.json" --seq 32768 --max_examples 12 --skip_examples 0 --prompt_format plain --theta_global 1000000 --max_new 16 > "$ROOT/anneal_avg8_s64_qa12.out" 2>&1 & Q0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" /root/keyframe/lc_1m_r84_20261102_eval_grounded_stream_gate.py "$ACTIVE/post_s000128.pt" "$VAL" "$ROOT/anneal_avg8_s128_qa12.json" --seq 32768 --max_examples 12 --skip_examples 0 --prompt_format plain --theta_global 1000000 --max_new 16 > "$ROOT/anneal_avg8_s128_qa12.out" 2>&1 & Q1=$!
wait "$Q0"; wait "$Q1"
echo "GATE128_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
