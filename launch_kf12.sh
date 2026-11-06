#!/bin/bash
# Keyframe v12 full run. Usage: launch_kf12.sh smoke|stable|decay [lr]
# The trainer refuses to start beside any other CUDA client and exits 75 if one appears; rerun with `stable` to resume.
set -u
R=/opt/keyframe-v12-20261106; cd "$R"
PY=/opt/omni-tide-20261102/.venv/bin/python
TR=/opt/omni-tide-20261102/.venv/bin/torchrun
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor OMP_NUM_THREADS=8 KF_VIT_FA4=1
MM=$R/mm/curated,$R/mm/docci,$R/mm/finevision,$R/mm/finevision_hq,$R/mm/libri360,$R/mm/vqa_chart_libri100,$R/mm/wit
STEPS=30000; DECAY=4500; STABLE_END=$((STEPS-DECAY))
TEXT_STABLE="edu=.20,finepdfs_edu=.08,wiki_en=.05,wiki_zh=.03,edu_zh=.10,legacy_en=.06,legacy_zh=.02,code=.12,swallow_code=.08,code_doc=.03,math=.07,math_web=.03,swallow_math_qa=.07,swallow_math_text=.06"
TEXT_DECAY="swallow_math_qa=.16,swallow_math_text=.10,hq_math=.08,swallow_code=.13,opc_anneal=.12,hq_code=.03,hq_instruct=.12,finepdfs_edu=.08,edu=.07,wiki_en=.04,edu_zh=.05,wiki_zh=.02"
MM_STABLE="chart=.12,doc=.12,natural=.12,general=.10,math=.10,science=.08,vqa=.06,gui=.02,complex=.02,audio=.14,interleaved=.12"
MM_DECAY="chart=.15,doc=.15,natural=.07,general=.12,math=.15,science=.09,vqa=.08,gui=.01,complex=.01,audio=.09,interleaved=.08"
COMMON=(--tokenizer $R/tok/bpe49152.json --cfg-json $R/kf12_cfg.json --text-reels $R/reels --mm "$MM" --seq 4096 --micro_bs 32 --accum 8
        --text-micro-per-step 6 --text-loss-weight .75 --router-bias-lr 1e-3 --audio-task-weights asr=.6,caption=.15,sound_events=.25
        --schedule wsd --decay-steps $DECAY --warmup 300 --save-every 500 --async-save --workers 12 --attention fa4 --proj-lr 3e-4 --aud-lr 1e-4)
LR=${2:-1e-3}
case "$1" in
  smoke)  $TR --standalone --nproc_per_node 1 train_kf12.py --from-scratch "${COMMON[@]}" --text-mix "$TEXT_STABLE" --weights "$MM_STABLE" --lr $LR --emb-lr $LR \
            --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt --out runs/smoke_$(date +%H%M%S) --steps 30 --bench-no-save ;;
  stable) X=(--from-scratch --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt)
          ls runs/main/step_*.pt >/dev/null 2>&1 && X=(--from-scratch --resume)
          $TR --standalone --nproc_per_node 1 train_kf12.py "${X[@]}" "${COMMON[@]}" --text-mix "$TEXT_STABLE" --weights "$MM_STABLE" --lr $LR --emb-lr $LR --out runs/main --steps $STEPS --stop-step $STABLE_END ;;
  decay)  $TR --standalone --nproc_per_node 1 train_kf12.py --from-scratch --resume "${COMMON[@]}" --text-mix "$TEXT_DECAY" --weights "$MM_DECAY" --lr $LR --emb-lr $LR --out runs/main --steps $STEPS ;;
  *) echo "usage: $0 smoke|stable|decay [lr]"; exit 2 ;;
esac
