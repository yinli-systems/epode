#!/bin/bash
# Chat starts at once (its scores are ready) while coder scoring shares the GPU; coder follows. Math waits for rejection sampling.
R=/opt/keyframe-v12-20261106; O=/opt/omni-tide-20261102; PY=$O/.venv/bin/python
BASE=$O/runs/dpo/rep2e6/final.pt
export PYTHONPATH=$R:$O/source/ace:$O/source/kfv3 KEYFRAME_HOME=$O/data HF_HOME=$O/cache/huggingface PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {
  t=$1; pack=$2; lr=$3; ep=$4; micro=$5; acc=$6; frac=$7; out=$R/runs_pt/${t}_v1; mkdir -p $R/runs_pt
  cd $O
  [ -f $out/final.pt ] || .venv/bin/torchrun --standalone --nproc_per_node 1 source/ace/video_model_post.py --mode sft --init $BASE --out $out --seq 8192 --sft $pack \
    --epochs $ep --micro_bs $micro --accum $acc --lr $lr --emb_lr 2e-6 --warmup 30 --decay_frac .35 --ckpt_every 100000 --optimized --cpu_threads 8 --gpu_memory_fraction $frac --attention fa4 || return 1
  $PY source/ace/unibench_fast.py --init $out/final.pt --out $out/uni.json --tasks mc,gen,code || $PY source/ace/unibench_fast.py --init $out/final.pt --out $out/uni.json --tasks mc,gen
  cd $R
}
cd $R
[ -d pt/pack_chat_v1c ] || $PY pt_pick.py --root $R/pt --budget chat=100e6,math=40e6 --tag v1c || exit 1
train chat $R/pt/pack_chat_v1c 1e-5 2 10 4 .78 || exit 1
until grep -q ALL_SCORED logs/pt_score.log; do sleep 20; done
[ -d pt/pack_coder_v1 ] || $PY pt_pick.py --root $R/pt --budget coder=300e6,chat=60e6,math=40e6 --tag v1 || exit 1
train coder $R/pt/pack_coder_v1 1e-5 1 10 4 .94 || exit 1
echo SPECIALISTS_DONE
