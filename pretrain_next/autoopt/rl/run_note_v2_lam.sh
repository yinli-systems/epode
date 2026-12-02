#!/bin/bash
# lambada_openai (1000) on v2 step_100/200/300 + v1 step_400, to locate where the regression starts
. /opt/autoopt/env.sh
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1
cd /opt/autoopt
PY=/opt/autoopt/evenv/bin/python
O=/opt/autoopt/rl/note_grpo_v2/extra
OPT=$(/usr/bin/python3 -c "import json;print(json.dumps(json.load(open(\"/opt/autoopt/runs/note_np2_v1/best_env.json\"))))")
ev() { CUDA_VISIBLE_DEVICES=$1 nice -n 5 $PY infer/eval_cfg.py --model $2 --cfg "$OPT" --tasks lambada_openai --limit 1000 --out $3/lam > $3.lam.log 2>&1
       $PY infer/compare_evals.py $O/base/lam $3/lam > $3.cmp.txt 2>&1; }
( ev 2 /opt/autoopt/rl/note_grpo_v2/step_100 $O/s100; ev 2 /opt/autoopt/rl/note_grpo_v2/step_300 $O/s300 ) &
( ev 3 /opt/autoopt/rl/note_grpo_v2/step_200 $O/s200; ev 3 /opt/autoopt/rl/note_grpo_v1/step_400 $O/v1s400 ) &
wait
echo LAM_DONE > $O/LAM_DONE
