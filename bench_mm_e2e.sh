#!/bin/bash
# End-to-end multimodal A/B on real data: micro-batch sizes, FP8 modes, then a kernel profile. Runs after the LR sweep.
R=/opt/keyframe-v12-20261106; cd $R
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor OMP_NUM_THREADS=8 KF12_DROP=$R/mm/drop_v1.json
until grep -q SWEEP_DONE logs/sweep3.log; do sleep 20; done
MM=$R/mm/curated,$R/mm/docci,$R/mm/finevision,$R/mm/finevision_hq,$R/mm/libri360,$R/mm/vqa_chart_libri100,$R/mm/wit
MIX=edu=0.28,wiki_en=0.06,wiki_zh=0.04,edu_zh=0.1,code_doc=0.17,math=0.12
W=chart=.12,doc=.12,natural=.12,general=.12,math=.08,science=.07,vqa=.07,audio=.16,interleaved=.14
run() { n=$1; micro=$2; acc=$3; tm=$4; extra=$5
  /opt/omni-tide-20261102/.venv/bin/torchrun --standalone --nproc_per_node 1 train_kf12.py --from-scratch --tokenizer $R/tok/bpe49152.json --cfg-json $R/kf12_cfg.json --text-reels $R/reels_sweep --text-mix "$MIX" --mm "$MM" --weights "$W" \
   --audio-task-weights asr=.6,caption=.15,sound_events=.25 --seq 4096 --micro_bs $micro --accum $acc --text-micro-per-step $tm --text-loss-weight .75 --router-bias-lr 1e-3 --schedule wsd --warmup 5 --lr 1e-3 --emb-lr 3e-4 --proj-lr 3e-4 --aud-lr 1e-4 --workers 12 --attention fa4 --seed 11 \
   --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt --out runs/e2e_$n --steps 40 --bench-no-save $extra > logs/e2e_$n.log 2>&1
  echo "$n exit $?"; }
run m32 32 8 6
run m40 40 6 4
run m48 48 5 4
run m64 64 4 3
run fp8d 32 8 6 "--fp8 dense"
run fp8m 32 8 6 "--fp8 moe"
KF_PROF=$R/logs/e2e_kernels.json run prof 32 8 6
echo E2E_DONE
