#!/bin/bash
# Exchange the two pods' mid-training reels as one tar each instead of ~10K small files on /workspace.
ME=$1; OTHER=$([ "$ME" = A ] && echo B || echo A)
R=/opt/keyframe-v12-20261106; D=/opt/data14; W=/workspace/keyframe_v12_20261106
DOMS="fc_mmlu fc_mmlu_cf synth_qa wiki_rcqa flan tulu_sft gen_reason math_reason omr_reason tiny_math"
cd $D/reels
mkdir -p $D/mine_$ME; for d in $DOMS; do ls $d > $D/mine_$ME/$d.list; done
tar cf $D/reels_$ME.tar $DOMS && cp $D/reels_$ME.tar $W/reels14mid_$ME.tar.part && mv $W/reels14mid_$ME.tar.part $W/reels14mid_$ME.tar && rm -f $D/reels_$ME.tar
echo "TAR_PUBLISHED $(date -u +%H:%M:%S) $(stat -c %s $W/reels14mid_$ME.tar)"
if [ "$ME" = B ]; then
  cd $D && PYTHONPATH=$D:$R /opt/omni-tide-20261102/.venv/bin/python build_bench14.py --out $D/reels --table $R/reels/_eval_ngrams.npy --tokenizer $R/tok/bpe49152.json > $D/logs/build_bench.log 2>&1 || { echo BENCH_FAILED; tail -5 $D/logs/build_bench.log; exit 1; }
  grep -E '^BENCH ' $D/logs/build_bench.log | cut -c1-160
  cd $D/reels && tar cf $W/reels14bench.tar.part bench_* && mv $W/reels14bench.tar.part $W/reels14bench.tar
  echo "BENCH_PUBLISHED $(date -u +%H:%M:%S)"
fi
until [ -f $W/reels14mid_$OTHER.tar ] && [ -f $W/reels14bench.tar ]; do sleep 15; done
cd $D/reels; cp $W/reels14mid_$OTHER.tar $D/other.tar && tar xf $D/other.tar && rm -f $D/other.tar
[ "$ME" = A ] && tar xf $W/reels14bench.tar
for d in $DOMS bench_mmlu bench_mmlu_cf bench_en bench_zh bench_zh_cf bench_gsm bench_mbpp; do echo -n "$d:$(ls $d | wc -l) "; done; echo
echo "MID_DATA_READY $(date -u +%H:%M:%S)"
