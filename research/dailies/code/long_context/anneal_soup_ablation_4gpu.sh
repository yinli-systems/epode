#!/usr/bin/env bash
set -euo pipefail
# Reproduce the four ablations launched on 4 H100s after v2 step64 gate.
# Fixed 28,157 MC examples in each job; exact checkpoint-native RoPE.
ROOT=/workspace/video-model/keyframe/lc_1m_r84_20261102
BASE=/root/keyframe/lc_1m_r84_20261102_anneal_seed_lc64.pt
BRANCH_B=/root/keyframe/lc_1m_r84_20261102_anneal_avg8_v2_long10/post_s000064.pt
BRANCH_A="$ROOT/anneal_avg8_v1_ckpts/post_s000064.pt"
PY=/root/keyframe/.venv/bin/python
for src in "$BASE" "$BRANCH_A" "$BRANCH_B"; do test -s "$src"; done
export PYTHONPATH=/root/keyframe:/root/keyframe/runs/deploy78
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=4
cd /root/keyframe
for name in soup_seed_v2_alpha25 soup_seed_v2_alpha50 soup_seed_v2_alpha75 soup_v1v2_alpha50; do
    test ! -e "$ROOT/${name}_mc.json"
done
CUDA_VISIBLE_DEVICES=0 "$PY" /root/keyframe/soup_eval.py --base "$BASE" --target "$BRANCH_B" --alpha 0.25 --out "$ROOT/soup_seed_v2_alpha25_mc.json" > "$ROOT/soup_seed_v2_alpha25_mc.out" 2>&1 & P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" /root/keyframe/soup_eval.py --base "$BASE" --target "$BRANCH_B" --alpha 0.50 --out "$ROOT/soup_seed_v2_alpha50_mc.json" > "$ROOT/soup_seed_v2_alpha50_mc.out" 2>&1 & P1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" /root/keyframe/soup_eval.py --base "$BASE" --target "$BRANCH_B" --alpha 0.75 --out "$ROOT/soup_seed_v2_alpha75_mc.json" > "$ROOT/soup_seed_v2_alpha75_mc.out" 2>&1 & P2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" /root/keyframe/soup_eval.py --base "$BRANCH_A" --target "$BRANCH_B" --alpha 0.50 --out "$ROOT/soup_v1v2_alpha50_mc.json" > "$ROOT/soup_v1v2_alpha50_mc.out" 2>&1 & P3=$!
wait "$P0"; wait "$P1"; wait "$P2"; wait "$P3"
echo "SOUP_ABLATION4_COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
