#!/bin/bash
# 500M text model. Usage: launch_text.sh smoke|stable|decay
R=/opt/keyframe-v12-20261106; cd "$R"
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor OMP_NUM_THREADS=8
PY=/opt/omni-tide-20261102/.venv/bin/python
STEPS=40000; DECAY=6000; END=$((STEPS-DECAY))
STABLE="edu=.20,finepdfs_edu=.08,wiki_en=.06,wiki_zh=.03,edu_zh=.09,code=.14,swallow_code=.09,code_doc=.03,math=.08,math_web=.03,swallow_math_qa=.09,swallow_math_text=.08"
DECAYMIX="kd=.30,swallow_math_qa=.14,swallow_math_text=.08,hq_math=.06,swallow_code=.12,opc_anneal=.10,hq_code=.02,hq_instruct=.06,finepdfs_edu=.05,edu=.04,wiki_en=.02,edu_zh=.01"
C="--reels $R/reels --cfg $R/kf12t_cfg.json --steps $STEPS --micro 32 --accum 8 --lr 2e-3 --emb-lr 3e-4 --decay-steps $DECAY --out $R/runs/text_main"
case "$1" in
  smoke)  $PY train_text_kf12.py --reels $R/reels --cfg $R/kf12t_cfg.json --steps 40 --micro 8 --accum 2 --mix "$2" --warmup 5 --out $R/runs/text_smoke_$$ --no-save --share-gpu ;;
  stable) X=""; ls runs/text_main/step_*.pt >/dev/null 2>&1 && X=--resume; $PY train_text_kf12.py $C $X --mix "$STABLE" --stop-step $END ;;
  decay)  $PY train_text_kf12.py $C --resume --mix "$DECAYMIX" ;;
  *) exit 2 ;;
esac
