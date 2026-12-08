#!/bin/bash
D=/opt/pretrain_next/dense1b_20261202
echo -e "step\tmain_bpb\ten\tzh\tcode\tmath\tutc\n500\t1.2450\t1.2920\t1.7550\t1.0970\t0.8360\t03:09" > $D/eval_curve.tsv
setsid nohup bash $D/auto_eval.sh > $D/auto_eval.out 2>&1 < /dev/null &
echo started $!
