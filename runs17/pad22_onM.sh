#!/bin/bash
# mcq_pad22.py (correctness-first version) on pod M, which has spare CPU quota while it trains (36.5 cores, load ~7);
# pod N has none (13.6 cores). Lowest CPU / IO priority, tokenizer single-threaded, 6 jobs at a time.
# Sources: worker 1's sets from /opt/data17/reels65, worker 0's sets copied to /opt/data22/src/N. Output /opt/data22/pad4/<N|M>/<set>_p<k>.
R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
run() { case $1 in N) src=/opt/data22/src/N/${2}_c;; M) src=$(readlink -f /opt/data17/reels65/${2}_c);; esac
        ionice -c 3 nice -n 19 $PY /opt/data22/code/mcq_pad22.py --src $src --out /opt/data22/pad4/$1/${2}_p$3 --tok $R/tok17/bpe65536_r1.json --seed $4 2>&1 | tail -1 | cut -c1-700; }
n=0
for pod in N M; do for set in b18_mcq4 b17_medmcqa b17_medqa b17_logic_mc b17_aqua b17_mmlu_aux b17_race b18_mcq10; do
  run $pod $set 1 22 & run $pod $set 2 1022 & n=$((n + 2)); [ $((n % 6)) -eq 0 ] && wait
done; done; wait; echo "PAD4_ALL_DONE $(du -sh /opt/data22/pad4 | cut -f1)"
