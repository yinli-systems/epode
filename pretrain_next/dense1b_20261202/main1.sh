#!/bin/bash
# 1B dense 正式跑：8600 步 × 1,048,576 token ≈ 9.0B，bf16，micro32×accum4×2 卡，LR 1.2e-3 WSD（末 20% 衰减）
# 数据：硬链接冻结视图 $D/reels（= reels_s1 当前 38 个 chunk，旗舰 s1 配比）。每 500 步存 ckpt，只保留最新 2 个 + 最终。
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b
( while true; do ls $OUT/step_*.pt 2>/dev/null | head -n -2 | while read f; do rm -f "$f" && echo "$(date -u +%FT%TZ) retain: removed $f" >> $D/ckpt_retain.log; done; sleep 120; done ) & RP=$!
flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b 8600 32 4 REELS=$D/reels KF_OPT17=2 KF_GUARD=4 KF_VAL_EVERY=1000 SAVE_EVERY=500 RESUME=${RESUME:-}
kill $RP
