#!/bin/bash
# also score steps 24000 / 25000 / 26000 and their merges with x14m (1/2 + 1/2, the x21q / x27q recipe).
# 24000 is read from its sha256-verified /workspace backup (pruned locally), 25000 / 26000 from runs7b/mid41.
# Exports run on the CPU now; scoring starts when final27b_M.sh is done (GPU), two waves of three, same queues as final27b
# (fast_mc with the shared tokenization cache + fulleval7b gen). Rows: /opt/t18ev/final27/full27.jsonl
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/final27; X=/workspace/kf_eval41; C=$O/ckpt; T=$O/exp_tmp; mkdir -p $T
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FASTMC_ENGINE=$E/fused
say() { echo "$(date -u +%T) FINAL24 $*" | tee -a $O/run.log; }
cd $R
exp() { S=$1; src=$2; mkdir -p $T/$S
  nice -n 10 $PY $R/runs17/mid41/export41.py $T/$S $S $src > $T/$S.log 2>&1 && mv $T/$S/s$S.f16.pt $C/m41s$S.f16.pt \
    && md5sum $C/m41s$S.f16.pt | cut -c1-32 > $C/m41s$S.f16.pt.md5 && say "exported m41s$S $(cut -c1-12 $C/m41s$S.f16.pt.md5)" || say "EXPORT_FAIL $S"
  rm -f $T/$S/a$S.f16.pt; rmdir $T/$S 2>/dev/null; }                 # a<S> of a single input = the same weights: our own temp copy
exp 24000 /workspace/keyframe_v12_20261106/ckpt7b/w1/step_0024000.pt &
exp 25000 $R/runs7b/mid41/step_0025000.pt &
exp 26000 $R/runs7b/mid41/step_0026000.pt &
wait
for S in 24000 25000 26000; do q=x${S:0:2}q
  CUDA_VISIBLE_DEVICES= nice -n 5 $PY $E/soup2728/soup3.py $C/$q.f16.pt $C/x14m.f16.pt:1/2 $C/m41s$S.f16.pt:1/2 > $O/merge_$q.log 2>&1 \
    && md5sum $C/$q.f16.pt | cut -c1-32 > $C/$q.f16.pt.md5 && say "built $q = x14m 1/2 + s$S 1/2 $(cut -c1-12 $C/$q.f16.pt.md5)" || say "MERGE_FAIL $q" &
done; wait
one() { n=$1; f=$C/$n.f16.pt; mkdir -p $O/$n
  $PY $R/fast_mc.py --ckpt $f --out $O/$n/mc.json --budget 65536 > $O/$n/mc.log 2>&1
  EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $f --out $O/$n/genA --mem-frac 0.12 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $O/$n/genA.log 2>&1 < /dev/null
  python3 /opt/ev/full_row.py $O/$n $n | tee -a $O/full27.jsonl >> $X/full27.jsonl; say "row $n $(tail -1 $O/full27.jsonl | cut -c1-900)"; }
until grep -q FINAL27_DONE $O/run.log; do sleep 20; done
say "GPU free: scoring 6 models"
for n in x24q x25q x26q; do one $n & sleep 10; done; wait
for n in m41s24000 m41s25000 m41s26000; do one $n & sleep 10; done; wait
for n in x24q x25q x26q; do cp $C/$n.f16.pt $X/$n.f16.pt.part && mv $X/$n.f16.pt.part $X/$n.f16.pt && cp $C/$n.f16.pt.md5 $X/$n.f16.pt.md5; done
say FINAL24_DONE
