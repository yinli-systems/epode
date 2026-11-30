#!/bin/bash
# value-ordered ingest queue: one source at a time, 4 procs (<=4 downloads), cores 158-161, nice 19; stops < 800 GB free.
cd /opt/fd1t; source code/env.sh
while pgrep -f "ingest_hf.py run dclm_hq" > /dev/null; do sleep 60; done
for q in "nemotron_cc_v21_hq 1" "nemotron_cc_v1_hq 2" "cci3_hq 1" "finepdfs_edu_en 1" "txt360_pg19 1" "txt360_arxiv 1" "txt360_wikiext 2" "txt360_freelaw 2" "txt360_se 1" \
         "txt360_pmc 2" "txt360_phil 1" "txt360_uspto 2" "txt360_hn 1" "swallow_math_v2_textbook 1" "swallow_math_v2_qa 1" "openwebmath 1" "mathcode_pile 1" \
         "swallow_code_v2 3" "nemotron_cc_code 4" "industry2_zh_hq 1" "industry2_en_hq 2" "nemotron_cc_v21_hq_tr 1" "chinesewebtext2 4" "fineweb2_cmn 4" \
         "nemotron_cc_v21_dqa 1" "nemotron_cc_v1_dqa 20" "nemotron_cc_v21_hq_syn 4" "txt360_dmmath 4" "cosmopedia_v2 2"; do
  set -- $q; [ -f logs/qnew_$1.done ] && continue
  df -B1 --output=avail /opt | tail -1 | awk '{ exit ($1 < 800e9) }' || { echo "$(date -u +%T) LOW DISK before $1"; break; }
  echo "$(date -u +%T) start $1 every $2"; nice -n 19 taskset -c 158-161 $PY code/ingest_hf.py run $1 --procs 4 --every $2 > logs/ingest_$1.log 2>&1 && touch logs/qnew_$1.done
done; echo QUEUE_ALL_DONE
