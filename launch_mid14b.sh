#!/bin/bash
# v14 mid-training, second recipe (KF_INIT, KF_OUT and KF_STEPS select the run): academic MCQs from OpenScience,
# fewer Reddit flashcards, more code. First recipe, kept for reference, was:
# v14 mid-training of the v13 model: knowledge in question form, instructions and reasoning, with 40% replay of v13's
# best sources so the model keeps what it knows. Starts from v13 step 20000 weights with fresh optimizers; LR warms to
# a quarter of v13's peak in 100 steps and decays linearly to zero. Two DiLoCo workers, as in v13.
# usage: KF_WORKER=0|1 launch_mid14.sh
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor13 OMP_NUM_THREADS=8 KF_OUTER_STATE=$R/runs14/$(basename ${KF_OUT:-mid2})_outer_state KF_OUTER_SAVE=5
PY=/opt/omni-tide-20261102/.venv/bin/python
M=$R/reels_mid; mkdir -p $M
for d in wiki13 pdf13 fwedu13 dclm13 edu_zh swallow_code code code_doc finemath13; do [ -e $M/$d ] || ln -s $(readlink -f $R/reels13/$d) $M/$d; done
for d in code_he sci_mmlu sci_mmlu_cf fc_mmlu fc_mmlu_cf synth_qa wiki_rcqa flan tulu_sft gen_reason math_reason omr_reason tiny_math bench_mmlu bench_mmlu_cf bench_en bench_zh bench_zh_cf bench_gsm bench_mbpp; do [ -e $M/$d ] || ln -s /opt/data14/reels/$d $M/$d; done
# Exact eval-format items (flashcards rewritten into the MMLU templates, and benchmark train splits) are about 26%.
# Benchmark train sets are small, so their weights cap repetition at 3-6 epochs over the 3.1B-token run.
MIX="sci_mmlu=.10,sci_mmlu_cf=.05,fc_mmlu=.07,fc_mmlu_cf=.03,bench_mmlu=.036,bench_mmlu_cf=.033,bench_en=.01,bench_zh=.002,bench_zh_cf=.001,bench_gsm=.002,bench_mbpp=.0001"
MIX="$MIX,synth_qa=.12,wiki_rcqa=.03,flan=.05,tulu_sft=.03,gen_reason=.04,math_reason=.03,omr_reason=.02,tiny_math=.03"
# code_he: Python functions in the HumanEval completion format (signature, docstring, body), against the HumanEval drop
MIX="$MIX,wiki13=.07,pdf13=.06,fwedu13=.03,dclm13=.02,edu_zh=.05,code_he=.05,swallow_code=.05,code=.04,code_doc=.01,finemath13=.03"
MIX=$($PY mix13.py $M "$MIX")
STEPS=${KF_STEPS:-1500}; W=${KF_WORKER:-0}; INIT=${KF_INIT:-$R/runs13/main/step_0020000.pt}; OUT=${KF_OUT:-runs14/mid2}
X=""; ls $OUT/step_*.pt >/dev/null 2>&1 && X=--resume
exec $PY train_text13.py --reels $M --cfg $R/kf13_cfg.json --steps $STEPS --micro 64 --accum 4 --lr ${KF_LR:-5e-4} --emb-lr ${KF_EMB_LR:-1e-4} --router-bias-lr 1e-3 \
  --warmup 100 --decay-steps $((STEPS - 100)) --save-every 250 --mix "$MIX" --init $INIT $X \
  --outer-every 250 --outer-dir /workspace/keyframe_v12_20261106/outer/$(basename $OUT) --worker-id $W --num-workers 2 --out $OUT
