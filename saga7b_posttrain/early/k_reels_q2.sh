#!/bin/bash
# Finish reels_q (2026-11-25): the first pass had one 3.9 GB file (smollm fineweb-edu dedup inside know_parts) as a single job and it
# would have taken hours; the pass was stopped with 204/205 jobs done. That file is split into 256 MB shards and only those run now
# (finished jobs are skipped through their reports). Same builder and quality gate; writes the completion line k_fast2.sh waits for.
source /opt/saga_loop/code/env.sh; set -u
SH=$L/kshards; SH2=$L/kshards2; OUT=$L/reels_q; LG=$L/logs/k_reels_q.log; C=$L/data/kcpt2; K=$L/data/big/know_parts
mkdir -p $SH2/know_smol; [ -n "$(ls $SH2/know_smol 2>/dev/null)" ] || ( cd $SH2/know_smol && nice -n 19 split -C 256m -d -a 3 --additional-suffix=.jsonl $K/smollm_corpus_fineweb_edu_dedup_train_00001_of_00234_parquet.jsonl part_ )
EXTRA="know_hq=$K/_opt_data40_nemo_hq_raw_High_Quality_part_*.jsonl,know_hq=$SH2/know_smol/part_*.jsonl"
for n in wiki_en wiki_zh zh_edu fineweb_edu nemo_hq_med pg19 fw2_deu fw2_fra fw2_hin fw2_ind fw2_ita fw2_jpn fw2_kor fw2_por fw2_rus fw2_spa fw2_tha fw2_tur fw2_vie; do
  EXTRA="$EXTRA,$n=$SH2/$n/part_*.jsonl"; done
for n in numina_text finemath knowhq flan stackexchange dolmino_math cos_textbooks cos_wikihow cos_stories cos_web cos_math zhihu coig qa_train logic_text; do
  EXTRA="$EXTRA,$n=$SH/$n/part_*.jsonl"; done
echo "$(date -u +%T) PASS2 (split smollm file)" >> $LG
nice -n 10 $PY_TRAIN $L/code/build_reels_q.py --out $OUT --tokenizer /opt/keyframe-v12-20261106/tok17/bpe65536_r1.json --workers 160 --domains '' --extra "$EXTRA" >> $LG 2>&1
grep -q '^COMPLETE' $LG && echo "$(date -u +%T) K_REELS_Q_DONE" >> $LG
