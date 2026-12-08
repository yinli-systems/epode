#!/bin/bash
# third pass: doab (boilerplate cut), gutenberg (cut after THE END), wikisource (drop-cap / metadata tail)
cd /opt/pretrain_next/data500b
export HF_HOME=/opt/hf_home PYTHONPATH=/opt/pretrain_next/data500b/worker_lib
P="taskset -c 64-127,192-255 venv/bin/python sources/en_ref/adapt_commonpile.py"
$P doab --workers 3
$P gutenberg --workers 3
$P wikisisters --workers 3
echo RERUN3_ALL_DONE
