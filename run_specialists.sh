#!/bin/bash
# Waits for scoring, then pick -> train -> evaluate. Math waits for rejection-sampled short solutions.
R=/opt/keyframe-v12-20261106; O=/opt/omni-tide-20261102; PY=$O/.venv/bin/python
BASE=$O/runs/dpo/rep2e6/final.pt
export PYTHONPATH=$R:$O/source/ace:$O/source/kfv3 KEYFRAME_HOME=$O/data HF_HOME=$O/cache/huggingface PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R
until grep -q ALL_SCORED logs/pt_score.log; do sleep 20; done
[ -d pt/pack_coder_v1 ] || $PY pt_pick.py --root $R/pt --budget chat=100e6,coder=300e6,math=120e6 --tag v1 || exit 1
train() {
  t=$1; lr=$2; ep=$3; out=$R/runs_pt/${t}_v1; mkdir -p $R/runs_pt
  cd $O
  [ -f $out/final.pt ] || .venv/bin/torchrun --standalone --nproc_per_node 1 source/ace/video_model_post.py --mode sft --init $BASE --out $out --seq 8192 --sft $R/pt/pack_${t}_v1 \
    --epochs $ep --micro_bs 10 --accum 4 --lr $lr --emb_lr 2e-6 --warmup 30 --decay_frac .35 --ckpt_every 100000 --optimized --cpu_threads 8 --gpu_memory_fraction .94 --attention fa4 || return 1
  $PY source/ace/unibench_fast.py --init $out/final.pt --out $out/uni.json --tasks mc,gen,code || $PY source/ace/unibench_fast.py --init $out/final.pt --out $out/uni.json --tasks mc,gen
  cd $R
}
train coder 1e-5 1 && train chat 1e-5 2
echo SPECIALISTS_DONE
