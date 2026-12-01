#!/bin/bash
# dedup_group.sh GROUP: global exact+MinHash clustering over every signed shard of the group (dedup/sig/<G>__*), priority code/dedup_priority.txt
# -> dedup_g/<G>/keep/*.npz (+ DEDUP_MANIFEST.json). Re-run whenever new shards are signed (recomputes the whole group; masks of shards
# already turned into reels are never changed retroactively: build_reels records used shards).
source /opt/fd1t/code/env.sh; G=$1; W=dedup_g/$G; mkdir -p $W/sig; CORES=${CORES:-174-177}
for f in dedup/sig/${G}__*.npz; do [ -e $W/sig/$(basename $f) ] || ln -s /opt/fd1t/$f $W/sig/$(basename $f); done
nice -n 19 taskset -c $CORES $PY $C/pipeline/neardup_join.py cluster --work $W --priority code/dedup_priority.txt --frozen-used "reels_s1/_used/*.txt"
