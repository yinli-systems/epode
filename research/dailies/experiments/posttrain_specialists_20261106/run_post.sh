#!/bin/bash
# After SFT: RL with verifiable rewards, task-vector merge, distillation data, then the 500M text model.
R=/opt/keyframe-v12-20261106; O=/opt/omni-tide-20261102; PY=$O/.venv/bin/python; BASE=$O/runs/dpo/rep2e6/final.pt
export PYTHONPATH=$R:$O/source/ace:$O/source/kfv3 KEYFRAME_HOME=$O/data HF_HOME=$O/cache/huggingface PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R; until grep -q MATH_DONE logs/math.log; do sleep 30; done
cd $O
uni() { $PY source/ace/unibench_fast.py --init $1 --out $2 --tasks mc,gen,code || $PY source/ace/unibench_fast.py --init $1 --out $2 --tasks mc,gen; }
$PY $R/pt_grpo.py $R/runs_pt/coder_v1/final.pt $R/runs_pt/coder_rl --mix code=1 --B 64 --G 8 --max-new 768 --steps 100 --micro 16 --lr 1e-6 --save-every 50 && uni $R/runs_pt/coder_rl/step100.pt $R/runs_pt/coder_rl/uni.json
$PY $R/pt_grpo.py $R/runs_pt/math_v2/final.pt $R/runs_pt/math_rl --mix pmath=.7,gsm=.3 --B 64 --G 8 --max-new 1024 --steps 100 --micro 16 --lr 1e-6 --save-every 50 && uni $R/runs_pt/math_rl/step100.pt $R/runs_pt/math_rl/uni.json
$PY $R/pt_merge.py --base $BASE --parts $R/runs_pt/chat_v1/final.pt=.5,$R/runs_pt/coder_v1/final.pt=.25,$R/runs_pt/math_v2/final.pt=.25 --out $R/runs_pt/merged_v1.pt && uni $R/runs_pt/merged_v1.pt $R/runs_pt/merged_v1.uni.json
$PY $R/pt_kd.py --coder $R/runs_pt/coder_v1/final.pt --root $R/pt --out $R/pt/kd.jsonl
cd $O; PYTHONPATH=$R OMP_NUM_THREADS=1 $PY $R/build_reels_v12.py --out $R/reels --tokenizer $R/tok/bpe49152.json --workers 16 --domains '' --extra "kd=$R/pt/kd.jsonl"
echo POST_DONE
