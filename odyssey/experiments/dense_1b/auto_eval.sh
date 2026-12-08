#!/bin/bash
# 每个新的 main1b checkpoint 落盘 60 s 后用 main_v2 打分（约 2 分钟，GPU1），结果追加到 eval_curve.tsv。保留循环只删 2 个之前的 ckpt，来得及。
D=/opt/pretrain_next/dense1b_20261202; V=/opt/pretrain_next/evalsci/valsuite/main_v2_scores; T=$D/eval_curve.tsv
[ -f $T ] || echo -e "step\tmain_bpb\ten\tzh\tcode\tmath\tutc" > $T
while [ ! -f $D/auto_eval.stop ]; do
  for f in $(ls $D/runs/main1b/step_*.pt 2>/dev/null); do
    s=$((10#$(basename $f .pt | cut -d_ -f2))); [ -f $V/dense1b_s$s.main.json ] && grep -q "\"main_bpb\"" $V/dense1b_s$s.main.json && continue
    [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 60 ] && continue
    bash $D/eval_ckpt.sh $s
    python3 -c "
import json,time; d=json.load(open('$V/dense1b_s$s.main.json'))
print('\t'.join([str($s)]+['%.4f'%d[k] for k in ('main_bpb','bpb_en','bpb_zh','bpb_code','bpb_math')]+[time.strftime('%H:%M')]))" >> $T 2>/dev/null
  done
  sleep 60
done
