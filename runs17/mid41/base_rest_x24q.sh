#!/bin/bash
# Re-plan of base_full_x24q.sh W2/W3 (2026-11-22 22:55): the served long-generation wave is bound by client concurrency
# (~80 min for BBH), so the frontier and OLMo runs start NOW beside it instead of after it; lm-eval HFLM still waits for
# the GPU-heavy served wave to finish. Same outputs as base_full_x24q.sh.
N=x24q; CK=/opt/ev41/ckpt/x24q.f16.pt; O=/opt/ev41/base_x24q; X=/workspace/kf_eval41/base_x24q; mkdir -p $O $X
R=/opt/keyframe-v12-20261106; B=/opt/ev1120/ev1120_bundle; PY=/opt/ev1120/venv/bin/python; L=/opt/ev41/base_x24q.log
export PYTHONPATH=/opt/t18/mathlibs:$R:$B/kfv3:$B/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 KF_ATTN=flex
say() { echo "$(date -u +%T) BASEFULL $*" | tee -a $L; }
cd $R
( $PY $R/eval_frontier18.py --ckpt $CK --out $O/frontier18.json --size small --mem-frac 0.30 --batch 8 > $O/frontier18.log 2>&1; say "W2 frontier rc=$? $(tail -1 $O/frontier18.log | cut -c1-300)" ) &
( /opt/ev/venv/bin/python $R/olmo_fast.py --ckpt $CK --out $O/olmo_fast.json > $O/olmo_fast.log 2>&1; say "W2 olmo rc=$? $(tail -1 $O/olmo_fast.log | cut -c1-200)" ) &
until grep -q "SERVE22 x24q SERVED_DONE" /opt/ev41/run.log; do sleep 30; done
cp /opt/ev41/full/$N/served.jsonl $O/served.jsonl; say "W1 served done"
bash $R/runs17/mid41/eval41_score.sh x24q_lmeval $CK >> $O/lmeval.log 2>&1; cp -r /opt/ev41/res_x24q_lmeval $O/lmeval 2>/dev/null
say "W3 lm-eval: $(grep x24q_lmeval /opt/ev41/summary.jsonl | tail -1)"
wait
cp -r $O/* $X/ 2>/dev/null; say BASEFULL_DONE
