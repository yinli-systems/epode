#!/bin/bash
# mid41 periodic evaluation, eval-pod half (2026-11-21). Same lm-eval 0.4.13 queues and specs as score_model.sh on pod M
# (avg8 0-shot, MMLU 5-shot, MMLU-Pro 5-shot, GSM8K 8-shot CoT + HumanEval 0-shot), all four at once (the GPU is ours).
#   score41.sh <name> <model.f16.pt>   -> /opt/ev41/res_<name>, row in /opt/ev41/summary.jsonl and /workspace/kf_eval41/summary.jsonl
#   eval41_score.sh watch [FIRST EVERY LAST]   waits for /workspace/kf_eval41/READY_<S>, copies (md5-checked), scores m41s<S>, m41a<S>
B=/opt/ev1120/ev1120_bundle; R=/opt/keyframe-v12-20261106; O=/opt/ev41; X=/workspace/kf_eval41; mkdir -p $O
PY=/opt/ev1120/venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:$B/kfv3:$B/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date -u +%T) EV41 $*" | tee -a $O/run.log; }
score() {
  n=$1; f=$2; o=$O/res_$n; mkdir -p $o; [ -e $o/DONE ] && return 0; cd $R; t0=$(date +%s)
  q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; $PY /opt/t18ev/fulleval7b.py --ckpt $f --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 5; }
  if [ "${SHARED:-0}" = 1 ]; then   # GPU shared with another tenant: two waves of two queues (as score_model.sh SHARED=1)
    q avg8 0.25 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
    EPODE_FAST_GEN=1 q gen 0.28 gsm8k_cot:8:64 humaneval:0:64
    wait
    q mmlu 0.25 mmlu:5:32
    q pro 0.25 leaderboard_mmlu_pro:5:32
    wait
  else
    q avg8 0.22 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
    q mmlu 0.20 mmlu:5:32
    q pro 0.20 leaderboard_mmlu_pro:5:32
    EPODE_FAST_GEN=1 q gen 0.30 gsm8k_cot:8:64 humaneval:0:64
    wait
  fi
  # a queue that died (CUDA OOM on the shared GPU) is rerun alone once >= 60 GB are free, up to 3 times
  for try in 1 2 3; do
    miss=""; for k in avg8 mmlu pro gen; do [ -s $o/$k/summary.json ] || miss="$miss $k"; done
    [ -z "$miss" ] && break
    say "$n missing:$miss (try $try): waiting for 60 GB free"
    for w in $(seq 240); do fr=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "${fr:-0}" -ge 61440 ] && break; sleep 30; done
    for k in $miss; do case $k in
      avg8) q avg8 0.25 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16" ;;
      mmlu) q mmlu 0.25 mmlu:5:32 ;;
      pro) q pro 0.25 leaderboard_mmlu_pro:5:32 ;;
      gen) EPODE_FAST_GEN=1 q gen 0.28 gsm8k_cot:8:64 humaneval:0:64 ;;
    esac; done; wait
  done
  miss=""; for k in avg8 mmlu pro gen; do [ -s $o/$k/summary.json ] || miss="$miss $k"; done
  row=$(python3 - $o $n <<'PY'
import json, os, sys
o, n = sys.argv[1:3]; r = {}
for k in ('avg8', 'mmlu', 'pro', 'gen'):
    p = f'{o}/{k}/summary.json'
    if os.path.exists(p): [r.update(v) for v in json.load(open(p)).values()]
pick = lambda t: r[t].get('acc_norm,none', r[t].get('acc,none')) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
row = dict(name=n); row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
for t, key, name in (('mmlu', 'acc,none', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'acc,none', 'mmlu_pro_5shot'),
                     ('gsm8k_cot', 'exact_match,strict-match', 'gsm8k_8shot_cot'), ('humaneval', 'pass@1,create_test', 'humaneval')):
    if t in r and key in r[t]: row[name] = round(100 * r[t][key], 2)
print(json.dumps(row))
PY
)
  echo "$row" >> $O/summary.jsonl; [ -z "$miss" ] && touch $o/DONE || touch $o/PARTIAL
  say "$n done in $(( ($(date +%s) - t0) / 60 )) min: $row"
}
if [ "$1" = watch ]; then
  FIRST=${2:-15000}; EVERY=${3:-6000}; LAST=${4:-27000}; S=$FIRST; C=/opt/ev41/ckpt; mkdir -p $C
  while [ $S -le $LAST ]; do
    until [ -e $X/READY_$S ]; do sleep 60; done
    for n in m41s$S m41a$S; do
      [ -e $X/$n.f16.pt ] || continue
      cp $X/$n.f16.pt $C/$n.f16.pt; [ "$(md5sum $C/$n.f16.pt | cut -c1-32)" = "$(cat $X/$n.f16.pt.md5)" ] || { say "md5 mismatch $n"; continue; }
      score $n $C/$n.f16.pt
    done
    say "step $S: SCORED"; S=$((S + EVERY))
  done
  say EVAL41_DONE
else
  score "$1" "$2"
fi
