#!/bin/bash
# v14 mid-training of the v13 model: knowledge in question form, instructions and reasoning, with 40% replay of v13's
# best sources so the model keeps what it knows. Starts from v13 step 20000 weights with fresh optimizers; LR warms to
# a quarter of v13's peak in 100 steps and decays linearly to zero. Two DiLoCo workers, as in v13.
# usage: KF_WORKER=0|1 launch_mid14.sh
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor13 OMP_NUM_THREADS=8 KF_OUTER_STATE=$R/runs14/mid_outer_state KF_OUTER_SAVE=5
PY=/opt/omni-tide-20261102/.venv/bin/python
M=$R/reels_mid; mkdir -p $M
for d in wiki13 pdf13 fwedu13 dclm13 edu_zh swallow_code code finemath13; do [ -e $M/$d ] || ln -s $(readlink -f $R/reels13/$d) $M/$d; done
for d in fc_mmlu fc_mmlu_cf synth_qa wiki_rcqa flan tulu_sft gen_reason math_reason omr_reason tiny_math bench_mmlu bench_mmlu_cf bench_en bench_zh bench_zh_cf bench_gsm bench_mbpp; do [ -e $M/$d ] || ln -s /opt/data14/reels/$d $M/$d; done
# Exact eval-format items (flashcards rewritten into the MMLU templates, and benchmark train splits) are about 26%.
# Benchmark train sets are small, so their weights cap repetition at 3-6 epochs over the 3.1B-token run.
MIX="fc_mmlu=.12,fc_mmlu_cf=.06,bench_mmlu=.036,bench_mmlu_cf=.033,bench_en=.01,bench_zh=.002,bench_zh_cf=.001,bench_gsm=.002,bench_mbpp=.0001"
MIX="$MIX,synth_qa=.14,wiki_rcqa=.04,flan=.06,tulu_sft=.03,gen_reason=.05,math_reason=.03,omr_reason=.02,tiny_math=.03"
MIX="$MIX,wiki13=.07,pdf13=.06,fwedu13=.04,dclm13=.03,edu_zh=.05,swallow_code=.04,code=.03,finemath13=.03"
MIX=$($PY mix13.py $M "$MIX")
STEPS=${KF_STEPS:-1500}; W=${KF_WORKER:-0}
X=""; ls runs14/mid/step_*.pt >/dev/null 2>&1 && X=--resume
exec $PY train_text13.py --reels $M --cfg $R/kf13_cfg.json --steps $STEPS --micro 64 --accum 4 --lr 5e-4 --emb-lr 1e-4 --router-bias-lr 1e-3 \
  --warmup 100 --decay-steps $((STEPS - 100)) --save-every 250 --mix "$MIX" --init $R/runs13/main/step_0020000.pt $X \
  --outer-every 250 --outer-dir /workspace/keyframe_v12_20261106/outer/v14mid --worker-id $W --num-workers 2 --out runs14/mid
