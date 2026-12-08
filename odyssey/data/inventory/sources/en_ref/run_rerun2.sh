#!/bin/bash
# second pass after the first audit round (tighter selectors): gutenberg, libretexts, pressbooks, doab, wikisource
cd /opt/pretrain_next/data500b
export HF_HOME=/opt/hf_home PYTHONPATH=/opt/pretrain_next/data500b/worker_lib
P="taskset -c 64-127,192-255 venv/bin/python sources/en_ref/adapt_commonpile.py"
for s in libretexts pressbooks; do $P $s --workers 2; done
$P doab --workers 3
$P gutenberg --workers 3
$P wikisisters --workers 3
echo RERUN2_ALL_DONE
