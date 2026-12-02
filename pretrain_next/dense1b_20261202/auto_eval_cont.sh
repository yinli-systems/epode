#!/bin/bash
# auto main_v2 eval for a 1B continuation run: auto_eval_cont.sh RUN_NAME (scores named dense1b_RUN_s<step>, curve in eval_curve_RUN.tsv)
D=/opt/pretrain_next/dense1b_20261202; RUN=$1; V=/opt/pretrain_next/evalsci/valsuite/main_v2_scores; T=$D/eval_curve_$RUN.tsv; P=dense1b_${RUN}_s
[ -f $T ] || echo -e "step\tmain_bpb\ten\tzh\tcode\tmath\tutc" > $T
while [ ! -f $D/auto_eval_$RUN.stop ]; do
  for f in $(ls $D/runs/$RUN/step_*.pt 2>/dev/null); do
    s=$((10#$(basename $f .pt | cut -d_ -f2))); [ -f $V/$P$s.main.json ] && grep -q '"main_bpb"' $V/$P$s.main.json && continue
    [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 60 ] && continue
    CKPT=$f NAMEP=$P bash $D/eval_ckpt.sh $s
    python3 -c "
import json,time; d=json.load(open('$V/$P$s.main.json'))
print('\t'.join([str($s)]+['%.4f'%d[k] for k in ('main_bpb','bpb_en','bpb_zh','bpb_code','bpb_math')]+[time.strftime('%H:%M')]))" >> $T 2>/dev/null
  done
  sleep 60
done
