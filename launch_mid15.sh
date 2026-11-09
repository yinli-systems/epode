#!/bin/bash
# v15 mid-training of the 1B MoE (config A), aimed at HellaSwag and OpenBookQA without giving back MMLU, math or code.
# Starts from the decayed step-24000 weights with fresh optimizers; LR warms to 3e-4 (20% of the 1.5e-3 peak) in 100
# steps and decays linearly to zero. 2000 steps x 2.1M tokens = 4.2B tokens (about 8% of pretraining), two DiLoCo workers.
# Why these shares (per worker 2.1B tokens; passes over each pod's copy in brackets):
#  - HellaSwag gap (50 vs 54-64 in class) comes from edu-filtered pretraining text, not from missing HellaSwag train
#    (bench_en, which holds it, was already in the decay mix). So 17% is new general web (DCLM-baseline top half,
#    dclm_base, ~0.9 pass) plus WikiHow articles (cs15_howto, 5%), SWAG/ROC stories and commonsense MC/cloze.
#  - OBQA: QASC two-fact items in the OBQA "{stem} {answer}" pattern (~4.7 passes), ARC/SciQ train (~3), GenericsKB,
#    ConceptNet and ATOMIC facts (cs15_facts).
#  - 40% replay of the 1B's knowledge text and ~21% question-format knowledge keep MMLU; math and code stay at the decay
#    level with the verified v15 sets (answer-checked solutions, test-passing code).
# Step 750 restart: at step 500 HumanEval fell 15.9 -> 2.4 because the model wrote the MBPP template ("Tests: ... Answer: ```python")
# after a docstring, learned from code15_mbpp; from step 750 code15_mbpp .025 -> .006 and code_he .015 -> .035, outer dir mid15b.
# usage: KF_WORKER=0|1 [KF_OUTER_NAME=mid15b] launch_mid15.sh
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor14 OMP_NUM_THREADS=8 KF_OUTER_STATE=$R/runs14/mid15_outer_state KF_OUTER_SAVE=5
export KF_FUSED_SWIGLU=1 TORCHINDUCTOR_MIX_ORDER_REDUCTION_AUTOTUNE_SPLIT_SIZE=1
PY=/opt/omni-tide-20261102/.venv/bin/python
MIX="dclm_base=.17,dclm13=.04,fwedu13=.04,wiki13=.05,pdf13=.03,sci_pdf=.03,cc_top=.02,cosmo13=.02"
MIX="$MIX,cs15_howto=.05,cs15_story=.008,cs15_facts=.012,cs15_mc=.03,cs15_cf=.012,bench_en=.006,obqa15_qasc=.0022,obqa15_arcsci=.0017"
MIX="$MIX,synth_qa=.04,fc_mmlu=.015,fc_mmlu_cf=.008,sci_mmlu=.02,sci_mmlu_cf=.01,flan=.025,wiki_rcqa=.01,bench_mmlu=.006,bench_mmlu_cf=.005,sci15_qa=.03,sci15_sol=.04"
MIX="$MIX,math15_gsm=.012,math15_sol=.03,math15_r1=.03,crane_math=.012,finemath13=.012,tiny_math=.005,bench_gsm=.0006"
MIX="$MIX,code15_mbpp=.006,code15_inst=.006,code15_comp=.008,code_he=.035,crane_code=.02,stack_edu_top=.012,swallow_code=.01,code_doc=.005,bench_mbpp=.00003"
MIX="$MIX,zh_edu=.02,edu_zh=.01,tulu_sft=.01,gen_reason=.01"
M=$R/reels_mid15; mkdir -p $M
for d in $(echo "$MIX" | tr ',' '\n' | cut -d= -f1); do
  [ -e $M/$d ] && continue
  if [ -e /opt/data14/reels15/$d ]; then ln -s /opt/data14/reels15/$d $M/$d; elif [ -e $R/reels_1b/$d ]; then ln -s $(readlink -f $R/reels_1b/$d) $M/$d; fi
done
MIX=$($PY mix13.py $M "$MIX")
STEPS=${KF_STEPS:-2000}; W=${KF_WORKER:-0}; INIT=${KF_INIT:-$R/runs14/1b/step_0024000.pt}; OUT=${KF_OUT:-runs14/mid15}
X=""; ls $OUT/step_*.pt >/dev/null 2>&1 && X=--resume
exec $PY train_text13.py --reels $M --cfg $R/kf14_A_cfg.json --steps $STEPS --micro 32 --accum 8 --lr ${KF_LR:-3e-4} --emb-lr ${KF_EMB_LR:-6e-5} --router-bias-lr 1e-3 \
  --warmup 100 --decay-steps $((STEPS - 100)) --save-every 250 --mix "$MIX" --init $INIT $X ${KF_EXTRA:-} \
  --outer-every 250 --outer-dir /workspace/keyframe_v12_20261106/outer/${KF_OUTER_NAME:-$(basename $OUT)} --worker-id $W --num-workers 2 --out $OUT
