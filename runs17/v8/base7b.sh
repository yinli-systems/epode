#!/bin/bash
# Eval pod (2026-11-14): public 7B base models through the same benchmarks as our checkpoints (fulleval_hf.py = fulleval7b.py
# for a Hugging Face id: avg8 0-shot every item, MMLU 5-shot, MMLU-Pro 5-shot, GSM8K 8-shot CoT, HumanEval), then a speed
# test alone on the GPU (bench_speed.py). Downloads run ahead in the background; GPU work takes /opt/t18/gpu.lock, the same
# lock as evalpod_avg8.sh, so a model and one of our checkpoints never share the GPU. Our own speed is measured first
# (the six-step average, with and without our CUDA-graph decoder).
# Our checkpoints have priority: the first model waits for our step FIRST_AFTER (27000), later ones for any pending one.
# Results: /opt/t18/base7b/<tag>/, one line per model in /opt/t18/base7b/summary.jsonl. usage: base7b.sh <models.txt>
LIST=$1; LN=$(basename $LIST .txt); R=/opt/keyframe-v12-20261106; O=/opt/t18/base7b; mkdir -p $O; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_DISABLE_PROGRESS_BARS=1
say() { echo "$(date -u +%T) BASE7B $*"; }
models=$(grep -v '^#' $LIST | awk 'NF {print $1}')
# downloads (network only), one after another, safetensors when the repo has them
( for m in $models; do
    HF_HOME=/opt/hf17 $PY -c "
import sys
from huggingface_hub import HfApi, snapshot_download
m = sys.argv[1]; files = [s.rfilename for s in HfApi().model_info(m).siblings]
st = any(f.endswith('.safetensors') for f in files)
snapshot_download(m, allow_patterns=['*.json', '*.model', '*.txt', '*.py', '*.tiktoken', '*.safetensors' if st else '*.bin'])
print('downloaded', m, 'safetensors' if st else 'bin')" $m > $O/dl_${m//\//__}.log 2>&1 && touch $O/dl_${m//\//__}.ok && say "downloaded $m" || say "DOWNLOAD FAILED $m"
  done; touch $O/dl_all_$LN.done ) &
pending() {  # one of our published checkpoints waits for its eval: ours go first, a baseline starts only after it
  for s in $(seq 27000 1000 71000); do
    for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done
  done; return 1
}
gpu() {  # run "$@" holding the GPU lock, after any unlocked eval of ours (the first control run) has finished
  ( flock 9; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done; "$@" ) 9> /opt/t18/gpu.lock
}
ours() {
  [ -s $O/ours_speed.json ] && [ -s $O/ours_speed_fastgen.json ] && return
  EPODE_MOE_GROUPED=1 $PY /opt/t18/bench_speed.py --ckpt /opt/t18/xw23/soup6_21500_26000.f16.pt --label "Epode Saga 7B (6.9B, 1.4B active), HF generate" --out $O/ours_speed.json > $O/ours_speed.log 2>&1
  EPODE_MOE_GROUPED=1 EPODE_FAST_GEN=1 $PY /opt/t18/bench_speed.py --ckpt /opt/t18/xw23/soup6_21500_26000.f16.pt --label "Epode Saga 7B, CUDA-graph decoder" --out $O/ours_speed_fastgen.json > $O/ours_speed_fastgen.log 2>&1
  say "our speed: $(cat $O/ours_speed.json $O/ours_speed_fastgen.json | tr -d '\n ' | cut -c1-400)"
}
one() {
  m=$1; t=${m//\//__}; o=$O/$t; mkdir -p $o; t0=$(date +%s)
  q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $PY /opt/t18/fulleval_hf.py --model $m --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 20; }
  q avg8 0.24 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
  q mmlu 0.22 mmlu:5:16
  q pro 0.22 leaderboard_mmlu_pro:5:16
  q gen 0.22 gsm8k_cot:8:32 humaneval:0:32
  wait
  [ -s $o/speed.json ] || HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 $PY /opt/t18/bench_speed.py --model $m --out $o/speed.json > $o/speed.log 2>&1
  python3 - $o $m $(( $(date +%s) - t0 )) <<'PY' >> $O/summary.jsonl
import json, os, sys
o, m, sec = sys.argv[1], sys.argv[2], int(sys.argv[3]); r = {}; secs = {}
for k in ('avg8', 'mmlu', 'pro', 'gen'):
    p = f'{o}/{k}/summary.json'
    if os.path.exists(p): [r.update(v) for v in json.load(open(p)).values()]
    for f in (os.listdir(f'{o}/{k}') if os.path.isdir(f'{o}/{k}') else []):
        if f.endswith('.json') and f != 'summary.json': secs[f[:-5]] = json.load(open(f'{o}/{k}/{f}')).get('seconds')
pick = lambda t: r[t].get('acc_norm,none', r[t].get('acc,none')) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
row = dict(model=m, items='all', wall_s=sec, task_seconds=secs)
row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
for t, key, name in (('mmlu', 'acc,none', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'acc,none', 'mmlu_pro_5shot'),
                     ('gsm8k_cot', 'exact_match,strict-match', 'gsm8k_8shot_cot'), ('humaneval', 'pass@1,create_test', 'humaneval')):
    if t in r and key in r[t]: row[name] = round(100 * r[t][key], 2)
if os.path.exists(f'{o}/speed.json'): row['speed'] = json.load(open(f'{o}/speed.json'))
print(json.dumps(row))
PY
  say "done $m in $(( ($(date +%s) - t0) / 60 )) min: $(tail -1 $O/summary.jsonl | cut -c1-300)"
}
say "start: $(echo $models | wc -w) models"
gpu ours
FIRST_AFTER=${FIRST_AFTER:-27000}       # the first baseline waits for our step FIRST_AFTER to be scored
until [ -e /opt/t18/avg8q/res_avg_$FIRST_AFTER/DONE ] || [ -e /opt/t18/avg8q/res_w1_$FIRST_AFTER/DONE ]; do sleep 60; done
for m in $models; do
  t=${m//\//__}; grep -q "\"model\": \"$m\"" $O/summary.jsonl 2>/dev/null && continue
  until [ -e $O/dl_$t.ok ] || [ -e $O/dl_all_$LN.done ]; do sleep 30; done
  [ -e $O/dl_$t.ok ] || { say "skip $m (no download)"; continue; }
  while pending; do sleep 60; done
  gpu one $m
done
wait
say "BASE7B_DONE"
