#!/bin/bash
# merge the best checkpoints further. Three recipes fixed BEFORE any of their scores are seen (no search on
# test sets): x21q is stronger on code / MMLU-Pro, x27q on avg8 / MMLU, so combine them:
#   xq21_27 = x14m 1/2 + a21000 1/4 + a27000 1/4     (= mean of x21q and x27q)
#   xt3     = x14m 1/3 + a21000 1/3 + a27000 1/3
#   xq_late = x14m 1/2 + a23000 1/4 + a27000 1/4
# Scored after final24_26_M.sh (FINAL24_DONE), same queues. a21000 / a23000 are read from /workspace (md5-checked).
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/final27; X=/workspace/kf_eval41; C=$O/ckpt
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 FASTMC_ENGINE=$E/fused
say() { echo "$(date -u +%T) SOUPS $*" | tee -a $O/run.log; }
cd $R
A21=$X/m41a21000.f16.pt; A23=$X/m41a23000.f16.pt        # read straight from /workspace (M disk: no local copies)
for f in $A21 $A23; do [ "$(md5sum $f | cut -c1-32)" = "$(cut -c1-32 $f.md5)" ] && say "md5 ok $(basename $f)" || { say "MD5 mismatch $f"; exit 1; }; done
mk() { o=$1; shift; CUDA_VISIBLE_DEVICES= nice -n 5 $PY $E/soup2728/soup3.py $C/$o.f16.pt "$@" > $O/merge_$o.log 2>&1 \
  && md5sum $C/$o.f16.pt | cut -c1-32 > $C/$o.f16.pt.md5 && say "built $o ($*) $(cut -c1-12 $C/$o.f16.pt.md5)" || say "MERGE_FAIL $o"; }
mk xq21_27 $C/x14m.f16.pt:1/2 $A21:1/4 $C/m41a27000.f16.pt:1/4 &
mk xt3 $C/x14m.f16.pt:1/3 $A21:1/3 $C/m41a27000.f16.pt:1/3 &
mk xq_late $C/x14m.f16.pt:1/2 $A23:1/4 $C/m41a27000.f16.pt:1/4 &
wait
one() { n=$1; f=$C/$n.f16.pt; mkdir -p $O/$n
  $PY $R/fast_mc.py --ckpt $f --out $O/$n/mc.json --budget 65536 > $O/$n/mc.log 2>&1
  EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $f --out $O/$n/genA --mem-frac 0.12 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $O/$n/genA.log 2>&1 < /dev/null
  python3 /opt/ev/full_row.py $O/$n $n | tee -a $O/full27.jsonl >> $X/full27.jsonl; say "row $n $(tail -1 $O/full27.jsonl | cut -c1-900)"; }
until grep -q FINAL24_DONE $O/run.log; do sleep 20; done
for n in xq21_27 xt3 xq_late; do one $n & sleep 10; done; wait
for n in xq21_27 xt3 xq_late; do cp $C/$n.f16.pt $X/$n.f16.pt.part && mv $X/$n.f16.pt.part $X/$n.f16.pt && cp $C/$n.f16.pt.md5 $X/$n.f16.pt.md5; done
say SOUPS_DONE
