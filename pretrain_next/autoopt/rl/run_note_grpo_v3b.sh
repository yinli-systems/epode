#!/bin/bash
# Note GRPO v3 continued 400 -> 1000 (policy from v3 step_400, ref + LM pool = original Note; fresh AdamW state)
# training on slice 3; each new checkpoint evaluated on slice 2 as soon as it is saved (7 tasks vs Note base)
. /opt/autoopt/env.sh
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
cd /opt/autoopt
PY=/opt/autoopt/evenv/bin/python
O=/opt/autoopt/rl/note_grpo_v3; B1=/opt/autoopt/rl/note_grpo_v1/eval_base; BL=/opt/autoopt/rl/note_grpo_v2/extra/base/lam
OPT=$(/usr/bin/python3 -c "import json;print(json.dumps(json.load(open(\"/opt/autoopt/runs/note_np2_v1/best_env.json\"))))")
CUDA_VISIBLE_DEVICES=3 nice -n 5 $PY rl/grpo_train.py --model /opt/autoopt/models/note_np2 --init $O/step_400 --start_step 400 --steps 1000 \
  --out $O --temp 0.7 --lr 2e-6 --beta 0.2 --lm_coef 0.1 --skip_zero --mb 4 > $O/train_b.out 2>&1 &
TP=$!
export HF_HUB_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1 CUDA_VISIBLE_DEVICES=2
for s in 500 600 700 800 900 1000; do
  until grep -q "SAVED $O/step_$s\$" $O/train_b.out; do kill -0 $TP 2>/dev/null || break 2; sleep 30; done
  E=$O/eval_step_$s
  nice -n 5 $PY infer/eval_cfg.py --model $O/step_$s --cfg "$OPT" --tasks lambada_openai --limit 1000 --out $E/lam > $E.lam.log 2>&1
  nice -n 5 $PY infer/eval_cfg.py --model $O/step_$s --cfg "$OPT" --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande --limit 1000 --out $E/ll > $E.ll.log 2>&1
  nice -n 5 $PY infer/eval_cfg.py --model $O/step_$s --cfg "$OPT" --tasks gsm8k --fewshot 5 --out $E/gen > $E.gen.log 2>&1
  { $PY infer/compare_evals.py $BL $E/lam; $PY infer/compare_evals.py $B1/ll $E/ll; $PY infer/compare_evals.py $B1/gen $E/gen; } > $O/compare_step_$s.txt 2>&1
done
wait
echo RUN_DONE > $O/RUN_B_DONE
