#!/bin/bash
# Short equal-data runs; compare text and multimodal NLL at the same step. Usage: sweep_kf12.sh "<text mix>" <steps>
R=/opt/keyframe-v12-20261106; cd $R
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/keyframe-mm-quality-v11-20261106 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor OMP_NUM_THREADS=8
MM=$R/mm/curated,$R/mm/docci,$R/mm/finevision,$R/mm/libri360,$R/mm/vqa_chart_libri100
MIX=$1; STEPS=${2:-300}
for spec in "1e-3 3e-4 1e-3" "2e-3 3e-4 1e-3" "5e-4 3e-4 1e-3" "1e-3 1e-3 1e-3" "1e-3 3e-4 3e-3"; do
  set -- $spec; LR=$1; EMB=$2; RB=$3; N=lr${LR}_emb${EMB}_rb${RB}
  [ -d runs/sweep_$N ] && continue
  /opt/omni-tide-20261102/.venv/bin/torchrun --standalone --nproc_per_node 1 train_kf12.py --from-scratch --tokenizer $R/tok/bpe49152.json --cfg-json $R/kf12_cfg.json \
    --text-reels $R/reels --text-mix "$MIX" --mm "$MM" --weights chart=.15,doc=.15,natural=.15,general=.15,math=.08,science=.07,vqa=.07,audio=.18 \
    --audio-task-weights asr=.6,caption=.15,sound_events=.25 --seq 4096 --micro_bs 32 --accum 8 --text-micro-per-step 6 --text-loss-weight .75 --router-bias-lr $RB \
    --schedule wsd --warmup 100 --lr $LR --emb-lr $EMB --proj-lr 3e-4 --aud-lr 1e-4 --workers 12 --attention fa4 --seed 11 \
    --vit-init $R/encoders/vit_body.pt --aud-body-init $R/encoders/audio_body.pt --out runs/sweep_$N --steps $STEPS --bench-no-save > logs/sweep_$N.log 2>&1
done
echo SWEEP_DONE
