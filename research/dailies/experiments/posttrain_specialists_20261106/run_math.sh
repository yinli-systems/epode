#!/bin/bash
R=/opt/keyframe-v12-20261106; O=/opt/omni-tide-20261102; PY=$O/.venv/bin/python; BASE=$O/runs/dpo/rep2e6/final.pt
export PYTHONPATH=$R:$O/source/ace:$O/source/kfv3 KEYFRAME_HOME=$O/data HF_HOME=$O/cache/huggingface PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R
until grep -q SPECIALISTS_DONE logs/specialists.log; do sleep 30; done
cd $O; [ -f $R/pt/math_rft.done ] || { $PY $R/pt_rft.py --base $BASE --input $R/pt/math.jsonl --out $R/pt/math_rft.jsonl && touch $R/pt/math_rft.done; } || exit 1
cd $R; [ -d pt/pack_math_v2 ] || $PY pt_pack_math.py --root $R/pt || exit 1
cd $O; out=$R/runs_pt/math_v2
.venv/bin/torchrun --standalone --nproc_per_node 1 source/ace/video_model_post.py --mode sft --init $BASE --out $out --seq 8192 --sft $R/pt/pack_math_v2 --epochs 2 --micro_bs 10 --accum 4 \
  --lr 1e-5 --emb_lr 2e-6 --warmup 30 --decay_frac .35 --ckpt_every 100000 --optimized --cpu_threads 8 --gpu_memory_fraction .94 --attention fa4 || exit 1
$PY source/ace/unibench_fast.py --init $out/final.pt --out $out/uni.json --tasks mc,gen,code || $PY source/ace/unibench_fast.py --init $out/final.pt --out $out/uni.json --tasks mc,gen
echo MATH_DONE
