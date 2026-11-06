#!/bin/bash
# Keyframe v12 full run. Usage: launch_kf12.sh smoke|stable|decay [lr]
# The trainer refuses to start beside any other CUDA client and exits 75 if one appears; rerun with `stable` to resume.
set -u
R=/opt/keyframe-v12-20261106; cd "$R"
PY=/opt/omni-tide-20261102/.venv/bin/python
TR=/opt/omni-tide-20261102/.venv/bin/torchrun
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor OMP_NUM_THREADS=8 KF_VIT_FA4=1 KF12_DROP=$R/mm/drop_all.json
MM=$R/mm/curated,$R/mm/docci,$R/mm/finevision,$R/mm/finevision_hq,$R/mm/finevision_hq2,$R/mm/vqa_chart_libri100,$R/mm/wit
[ -d $R/mm/libri360 ] && MM=$MM,$R/mm/libri360       # only pod B has room for it
# Two pods: KF_WORKER=0 on B, KF_WORKER=1 on A. No NCCL path exists between them, so DiLoCo exchanges deltas through /workspace.
RE=$R/reels; [ -d $R/reels_final ] && RE=$R/reels_final    # filtered domains override the raw reels
OUTER=()
[ -n "${KF_WORKER:-}" ] && { export KF_OUTER_STATE=$R/runs/outer_state KF_OUTER_SAVE=500
  OUTER=(--outer-every ${KF_OUTER_EVERY:-250} --outer-dir ${KF_OUTER_DIR:-/workspace/keyframe_v12_20261106/outer/main} --worker-id $KF_WORKER --num-workers 2); }
STEPS=${KF_STEPS:-30000}; DECAY=$((STEPS*3/20)); STABLE_END=$((STEPS-DECAY))
TEXT_STABLE="edu=.11,finepdfs_edu=.05,wiki_en=.05,wiki_zh=.03,edu_zh=.07,q20b_en=.27,q20b_zh=.03,code=.09,swallow_code=.09,code_doc=.015,math=.05,math_web=.03,swallow_math_qa=.07,swallow_math_text=.045"
TEXT_DECAY="swallow_math_qa=.14,swallow_math_text=.08,hq_math=.08,q20b_en=.20,swallow_code=.10,opc_anneal=.10,hq_code=.03,hq_instruct=.10,finepdfs_edu=.06,edu=.05,wiki_en=.03,edu_zh=.03"
MM_STABLE="chart=.19,doc=.15,natural=.10,general=.06,math=.12,science=.065,vqa=.05,gui=.015,complex=.015,audio=.11,interleaved=.125"
MM_DECAY="chart=.20,doc=.17,natural=.06,general=.08,math=.17,science=.08,vqa=.08,gui=.01,complex=.01,audio=.07,interleaved=.07"
COMMON=(--tokenizer $R/tok/bpe49152.json --cfg-json $R/kf12_cfg.json --text-reels $RE --mm "$MM" --seq 4096 --micro_bs 32 --accum 8
        --text-micro-per-step 6 --text-loss-weight .75 --router-bias-lr 3e-3 --audio-task-weights asr=.6,caption=.15,sound_events=.25
        --schedule wsd --decay-steps $DECAY --warmup 300 --save-every 500 --async-save --workers 12 --attention fa4 --proj-lr 3e-4 --aud-lr 1e-4 --vit-lr ${KF_VIT_LR:-0})
LR=${2:-2e-3}; EMB=${3:-6e-4}
case "$1" in
  smoke)  $TR --standalone --nproc_per_node 1 train_kf12.py --from-scratch "${COMMON[@]}" "${OUTER[@]}" --text-mix "$TEXT_STABLE" --weights "$MM_STABLE" --lr $LR --emb-lr $EMB \
            --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt --out runs/smoke_$(date +%H%M%S) --steps 30 --bench-no-save ;;
  stable) X=(--from-scratch --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt)
          ls runs/main/step_*.pt >/dev/null 2>&1 && X=(--from-scratch --resume)
          $TR --standalone --nproc_per_node 1 train_kf12.py "${X[@]}" "${COMMON[@]}" "${OUTER[@]}" --text-mix "$TEXT_STABLE" --weights "$MM_STABLE" --lr $LR --emb-lr $EMB --out runs/main --steps $STEPS --stop-step $STABLE_END ;;
  ab)     $TR --standalone --nproc_per_node 1 train_kf12.py --from-scratch "${COMMON[@]}" --text-mix "$TEXT_STABLE" --weights "$MM_STABLE" --lr $LR --emb-lr $EMB \
            --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt --out runs/ab_single --steps $STEPS --stop-step ${KF_AB_STEPS:-600} ;;
  decay)  $TR --standalone --nproc_per_node 1 train_kf12.py --from-scratch --resume "${COMMON[@]}" "${OUTER[@]}" --text-mix "$TEXT_DECAY" --weights "$MM_DECAY" --lr $LR --emb-lr $EMB --out runs/main --steps $STEPS ;;
  *) echo "usage: $0 smoke|stable|decay [lr]"; exit 2 ;;
esac
