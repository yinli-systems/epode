#!/bin/bash
# sequential small en_ref sources (resumable: each adapter skips finished shards)
cd /opt/pretrain_next/data500b
export HF_HOME=/opt/hf_home PYTHONPATH=/opt/pretrain_next/data500b/worker_lib
P="taskset -c 64-127,192-255 venv/bin/python sources/en_ref/adapt_commonpile.py"
for s in peps libretexts pressbooks oercommons doab; do $P $s --workers 2; done
$P wikisisters --workers 3
echo SMALL_ALL_DONE
