#!/bin/bash
# Mid-training data on both pods: wait for this pod's half of the download, filter and tokenize it, publish the reels
# to /workspace, then pull the other pod's half, so both pods end with the full set locally.
# usage: mid14_data.sh <A|B>
ME=$1; OTHER=$([ "$ME" = A ] && echo B || echo A)
R=/opt/keyframe-v12-20261106; D=/opt/data14; W=/workspace/keyframe_v12_20261106/reels14mid
DOMS=fc_mmlu,fc_mmlu_cf,synth_qa,wiki_rcqa,flan,tulu_sft,gen_reason,math_reason,omr_reason,tiny_math
BENCH=bench_mmlu,bench_mmlu_cf,bench_en,bench_zh,bench_zh_cf,bench_gsm,bench_mbpp
while pgrep -f fetch_data14.py >/dev/null; do sleep 20; done
grep -q FETCH_DONE $D/logs/fetch_mid.log || { echo "FETCH_NOT_DONE"; exit 1; }
echo "BUILD_START $(date -u +%H:%M:%S)"
cd $D && PYTHONPATH=$D:$R nice -n 5 /opt/omni-tide-20261102/.venv/bin/python build_text14.py --raw $D/raw --out $D/reels \
  --table $R/reels/_eval_ngrams.npy --tokenizer $R/tok/bpe49152.json --workers 20 --only $DOMS > $D/logs/build_mid.log 2>&1 || { echo BUILD_FAILED; tail -5 $D/logs/build_mid.log; exit 1; }
grep BUILD_DONE $D/logs/build_mid.log
mkdir -p $W
for d in ${DOMS//,/ }; do
  [ -d $D/reels/$d ] || continue
  mkdir -p $W/$d; for f in $D/reels/$d/*.u16; do [ -s $W/$d/$(basename $f) ] || cp $f $W/$d/; done
done
touch $W/DONE_$ME; echo "PUBLISHED $(date -u +%H:%M:%S)"
if [ "$ME" = B ]; then      # benchmark train splits are small: one pod builds them for both
  cd $D && PYTHONPATH=$D:$R /opt/omni-tide-20261102/.venv/bin/python build_bench14.py --out $D/reels --table $R/reels/_eval_ngrams.npy --tokenizer $R/tok/bpe49152.json > $D/logs/build_bench.log 2>&1 || { echo BENCH_FAILED; tail -5 $D/logs/build_bench.log; exit 1; }
  grep -E '^BENCH ' $D/logs/build_bench.log
  for d in ${BENCH//,/ }; do mkdir -p $W/$d; cp $D/reels/$d/bench.u16 $W/$d/; done
  touch $W/DONE_BENCH; echo "BENCH_PUBLISHED $(date -u +%H:%M:%S)"
fi
until [ -f $W/DONE_BENCH ]; do sleep 20; done
until [ -f $W/DONE_$OTHER ]; do sleep 20; done
for d in ${DOMS//,/ } ${BENCH//,/ }; do
  [ -d $W/$d ] || continue
  mkdir -p $D/reels/$d; for f in $W/$d/*.u16; do [ -s $D/reels/$d/$(basename $f) ] || cp $f $D/reels/$d/; done
done
du -sh $D/reels/* | tr '\n' ' '; echo
echo "MID_DATA_READY $(date -u +%H:%M:%S)"
