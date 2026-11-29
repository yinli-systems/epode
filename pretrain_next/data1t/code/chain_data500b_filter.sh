#!/bin/bash
# filter_docs v1.2 over data500b norm (read-only input) -> data1t/clean, 2 sources at a time x 24 procs, after math filters finish
cd /opt/pretrain_next/data1t; P=/opt/pretrain_next/data500b
for f in logs/filter_nemotron_cc_math_4plus.pid logs/filter_megamath_web_pro.pid; do while kill -0 $(cat $f) 2>/dev/null; do sleep 60; done; done
run() { taskset -c 64-127,192-255 $P/venv/bin/python $P/pipeline/filter_docs.py --in $P/norm/$1 --out clean/$1 --audit audit/$1/filter --procs 24 > logs/filter_${1//\//__}.log 2>&1; }
L=(en_web/fineweb_edu code/stack_edu en_ref/pes2o code/starcoderdata en_ref/wikipedia en_ref/arxiv_papers math/amt_arxiv ar/aw24 ar/fw2 en_ref/doab en_ref/gutenberg en_ref/stackexchange en_ref/stackoverflow zh/wikipedia_zh zh/cci4_zh zh/cci3_hq ar/hplt ar/wikipedia_ar ar/open_arabic_books code/qa_opencodereasoning code/commitpackft code/qa_code_contests code/qa_code_contests_verified code/qa_apps code/qa_apps_verified code/qa_codeforces code/qa_taco code/qa_swe_bench_train code/qa_swe_gym code/qa_swe_rebench math/algstack_formal math/amt_web math/lean_numina math/lean_workbook math/qa_mathinstruct math/qa_metamathqa math/qa_numinamath15 math/qa_openmathinstruct2 en_ref/peps en_ref/public_domain_review)
i=0; for s in "${L[@]}"; do run $s & i=$((i+1)); if [ $((i%2)) = 0 ]; then wait; fi; echo "$(date -u) $s"; done; wait; echo ALLDONE
