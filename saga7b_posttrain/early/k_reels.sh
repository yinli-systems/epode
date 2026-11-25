#!/bin/bash
# K-stage reels for the fast trainer (2026-11-25. Inputs are read-only: each K1 / K3 lm source
# is split into ~256 MB jsonl shards (new files under kshards/), then tokenized by the original authors' build_reels_v12.py
# (13-gram eval decontamination, exact dedup per shard, EOT-led documents, uint16) into /opt/saga_loop/reels_k. CPU only, niced.
source /opt/saga_loop/code/env.sh; set -u
SH=$L/kshards; OUT=$L/reels_k; LG=$L/logs/k_reels.log; mkdir -p $SH
D=$L/data; K=$D/kmix; K3=$D/k3
SRC="zh_edu=$K/zh_edu.jsonl wiki_zh=$K/wiki_zh.jsonl wiki_en=$K/wiki_en.jsonl fineweb_edu=$K/fineweb_edu.jsonl nemo_hq_med=$K/nemo_hq_med.jsonl
pg19=$K/pg19.jsonl knowhq=$K/knowhq.jsonl numina_text=$K/numina_text.jsonl kodcode_text=$K/kodcode_text.jsonl finemath=$K/finemath.jsonl
fw2_spa=$K/fw2_spa_Latn.jsonl fw2_fra=$K/fw2_fra_Latn.jsonl fw2_deu=$K/fw2_deu_Latn.jsonl fw2_por=$K/fw2_por_Latn.jsonl fw2_ita=$K/fw2_ita_Latn.jsonl
fw2_ind=$K/fw2_ind_Latn.jsonl fw2_rus=$K/fw2_rus_Cyrl.jsonl fw2_vie=$K/fw2_vie_Latn.jsonl fw2_jpn=$K/fw2_jpn_Jpan.jsonl fw2_kor=$K/fw2_kor_Hang.jsonl
flan=$K3/flan.jsonl stackexchange=$K3/stackexchange.jsonl dolmino_math=$K3/dolmino_math_f.jsonl cos_textbooks=$K3/cos_textbooks.jsonl
cos_wikihow=$K3/cos_wikihow.jsonl cos_stories=$K3/cos_stories.jsonl cos_web=$K3/cos_web.jsonl cos_math=$K3/cos_math.jsonl zhihu=$K3/zhihu_f.jsonl
coig=$K3/coig.jsonl qa_train=$K3/qa_train.jsonl logic_text=$K3/logic_text.jsonl"
EXTRA=""
for kv in $SRC; do
  n=${kv%%=*}; f=${kv#*=}; [ -s "$f" ] || { echo "MISSING $f" >> $LG; continue; }
  mkdir -p $SH/$n; [ -n "$(ls $SH/$n 2>/dev/null)" ] || ( cd $SH/$n && nice -n 19 split -C 256m -d -a 3 --additional-suffix=.jsonl "$f" part_ )
  EXTRA="$EXTRA,$n=$SH/$n/part_*.jsonl"
done
echo "$(date -u +%T) SHARDS $(ls $SH/*/part_*.jsonl | wc -l) files" >> $LG
cd $ROOT && nice -n 10 $PY_TRAIN build_reels_v12.py --out $OUT --tokenizer $ROOT/tok17/bpe65536_r1.json --workers 128 --domains '' \
  --extra "${EXTRA#,}" >> $LG 2>&1
grep -q COMPLETE $LG && echo "$(date -u +%T) K_REELS_DONE" >> $LG
