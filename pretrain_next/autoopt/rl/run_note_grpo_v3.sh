#!/bin/bash
# Note GRPO v3 (T0.7 lr2e-6 beta0.2 lm_coef0.1 skip_zero mb4): train on GPU slice 3, eval each checkpoint (ll 5 tasks x1000 + gsm8k full 5-shot) vs Note base (best cfg)
. /opt/autoopt/env.sh
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
cd /opt/autoopt
PY=/opt/autoopt/evenv/bin/python
O=/opt/autoopt/rl/note_grpo_v3; mkdir -p $O
OPT=$(/usr/bin/python3 -c "import json;print(json.dumps(json.load(open(\"/opt/autoopt/runs/note_np2_v1/best_env.json\"))))")
ev() {  # ev <gpu> <model> <outdir>
  HF_HUB_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1 CUDA_VISIBLE_DEVICES=$1 nice -n 5 $PY infer/eval_cfg.py --model $2 --cfg "$OPT" --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande --limit 1000 --out $3/ll > $3.ll.log 2>&1
  HF_HUB_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1 CUDA_VISIBLE_DEVICES=$1 nice -n 5 $PY infer/eval_cfg.py --model $2 --cfg "$OPT" --tasks gsm8k --fewshot 5 --out $3/gen > $3.gen.log 2>&1
}
cp -r /opt/autoopt/rl/note_grpo_v1/eval_base $O/eval_base
CUDA_VISIBLE_DEVICES=3 nice -n 5 $PY rl/grpo_train.py --model /opt/autoopt/models/note_np2 --out $O --temp 0.7 --lr 2e-6 --beta 0.2 --lm_coef 0.1 --skip_zero --mb 4 > $O/train.out 2>&1
wait
for s in 100 200 300 400; do
  [ -d $O/step_$s ] || continue
  ev 3 $O/step_$s $O/eval_step_$s
  CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1 nice -n 5 $PY infer/eval_cfg.py --model $O/step_$s --cfg "$OPT" --tasks lambada_openai --limit 1000 --out $O/eval_step_$s/lam > $O/eval_step_$s.lam.log 2>&1
  $PY infer/compare_evals.py /opt/autoopt/rl/note_grpo_v2/extra/base/lam $O/eval_step_$s/lam >> $O/compare_step_$s.txt 2>&1
  for k in ll gen; do $PY infer/compare_evals.py $O/eval_base/$k $O/eval_step_$s/$k >> $O/compare_step_$s.txt 2>&1; done
done
echo RUN_DONE > $O/RUN_DONE
