#!/bin/bash
# "Remove from code_c000"：写 code_c000 的去重副本（复制模式，原 chunk 不动）到 reels_clean/code_c000_dedup
D=/opt/fd1t/fix_blockers/dedup_code_c000_20261202; cd /opt/fd1t
nice -n 10 ionice -c3 /opt/fd1t/venv/bin/python code/fix_blockers/compact_reels_chunk.py --chunk code_c000 --extra $D/DUPS_code_c000.jsonl \
  --out-root /opt/fd1t/fix_blockers/reels_clean --out-name code_c000_dedup > $D/compact.log 2>&1
echo "RC=$?" >> $D/compact.log
