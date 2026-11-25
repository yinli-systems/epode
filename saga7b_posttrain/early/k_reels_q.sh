#!/bin/bash
# High-quality reels for the K stage v2 (2026-11-25): full local corpora (kcpt2: whole wiki_en / wiki_zh / zh_edu / fineweb_edu /
# nemo_hq_med / pg19 / fineweb-2 x13 without Arabic; know_parts: 15 GB Nemotron high-quality web) + the K3 knowledge / logic /
# math sources (existing kshards), no kodcode, through build_reels_q.py (original builder + stricter quality / repetition gate).
# Inputs read-only; new shards under kshards2/, output reels_q/. CPU only.
source /opt/saga_loop/code/env.sh; set -u
SH=$L/kshards; SH2=$L/kshards2; OUT=$L/reels_q; LG=$L/logs/k_reels_q.log; C=$L/data/kcpt2; mkdir -p $SH2
NEW="wiki_en=$C/wiki_en.jsonl wiki_zh=$C/wiki_zh.jsonl zh_edu=$C/zh_edu.jsonl fineweb_edu=$C/fineweb_edu.jsonl nemo_hq_med=$C/nemo_hq_med.jsonl pg19=$C/pg19.jsonl"
for x in deu_Latn fra_Latn hin_Deva ind_Latn ita_Latn jpn_Jpan kor_Hang por_Latn rus_Cyrl spa_Latn tha_Thai tur_Latn vie_Latn; do NEW="$NEW fw2_${x%%_*}=$C/fw2_$x.jsonl"; done
EXTRA="know_hq=$L/data/big/know_parts/*.jsonl"
for kv in $NEW; do
  n=${kv%%=*}; f=${kv#*=}; [ -s "$f" ] || { echo "MISSING $f" >> $LG; continue; }
  mkdir -p $SH2/$n; [ -n "$(ls $SH2/$n 2>/dev/null)" ] || ( cd $SH2/$n && nice -n 19 split -C 256m -d -a 3 --additional-suffix=.jsonl "$f" part_ )
  EXTRA="$EXTRA,$n=$SH2/$n/part_*.jsonl"
done
for n in numina_text finemath knowhq flan stackexchange dolmino_math cos_textbooks cos_wikihow cos_stories cos_web cos_math zhihu coig qa_train logic_text; do
  EXTRA="$EXTRA,$n=$SH/$n/part_*.jsonl"
done
echo "$(date -u +%T) JOBS_LIST ready" >> $LG
nice -n 10 $PY_TRAIN $L/code/build_reels_q.py --out $OUT --tokenizer /opt/keyframe-v12-20261106/tok17/bpe65536_r1.json --workers 160 --domains '' --extra "$EXTRA" >> $LG 2>&1
grep -q COMPLETE $LG && echo "$(date -u +%T) K_REELS_Q_DONE" >> $LG
