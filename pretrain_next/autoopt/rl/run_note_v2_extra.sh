#!/bin/bash
# extra evals: base vs v2 step_400 on mmlu (limit 20/subject) + lambada_openai (1000), slices 2 and 3 in parallel
. /opt/autoopt/env.sh
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1
cd /opt/autoopt
PY=/opt/autoopt/evenv/bin/python
O=/opt/autoopt/rl/note_grpo_v2/extra; mkdir -p $O
OPT=$(/usr/bin/python3 -c "import json;print(json.dumps(json.load(open(\"/opt/autoopt/runs/note_np2_v1/best_env.json\"))))")
ev() { CUDA_VISIBLE_DEVICES=$1 nice -n 5 $PY infer/eval_cfg.py --model $2 --cfg "$OPT" --tasks mmlu --limit 20 --fewshot 5 --out $3/mmlu > $3.mmlu.log 2>&1
       CUDA_VISIBLE_DEVICES=$1 nice -n 5 $PY infer/eval_cfg.py --model $2 --cfg "$OPT" --tasks lambada_openai --limit 1000 --out $3/lam > $3.lam.log 2>&1; }
ev 2 /opt/autoopt/models/note_np2 $O/base &
ev 3 /opt/autoopt/rl/note_grpo_v2/step_400 $O/s400
wait
for k in mmlu lam; do $PY infer/compare_evals.py $O/base/$k $O/s400/$k >> $O/compare.txt 2>&1; done
echo X_DONE >> $O/compare.txt
