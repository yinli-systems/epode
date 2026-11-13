#!/bin/bash
# mcq_pad22.py on the EVAL pod's CPU (never on a pod that is training): the cleaned human-written sets of both workers
# were copied to /opt/data22/src/<N|M>/<set>_c ; two shuffles each -> /opt/data22/pad4/<N|M>/<set>_p<k>. 6 jobs at a time, low priority.
R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python; export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
run() { nice -n 15 $PY /opt/data22/code/mcq_pad22.py --src /opt/data22/src/$1/${2}_c --out /opt/data22/pad4/$1/${2}_p$3 --tok $R/tok17/bpe65536_r1.json --seed $4 2>&1 | tail -1 | cut -c1-700; }
n=0
for pod in N M; do for set in b18_mcq4 b17_medmcqa b17_medqa b17_logic_mc b17_aqua b17_mmlu_aux b17_race b18_mcq10; do
  run $pod $set 1 22 & run $pod $set 2 1022 & n=$((n + 2)); [ $((n % 6)) -eq 0 ] && wait
done; done; wait; echo "PAD4_ALL_DONE $(du -sh /opt/data22/pad4 | cut -f1)"
