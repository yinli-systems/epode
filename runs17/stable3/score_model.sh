#!/bin/bash
# Score one f16 model file on pod M with the same queues and specs as eval_mid39.sh / eval_pause.sh (lm-eval 0.4.13):
# avg8 0-shot, MMLU 5-shot, MMLU-Pro 5-shot, GSM8K 8-shot CoT + HumanEval 0-shot, in parallel. The trainer must be stopped.
# usage: score_model.sh <name> <model.f16.pt>      row -> /opt/t18ev/stable3_eval/summary.jsonl
n=$1; f=$2; R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/stable3_eval; o=$O/res_$n; mkdir -p $o; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date -u +%T) S3EV $*" | tee -a $O/run.log; }
[ -e $o/DONE ] && exit 0
t0=$(date +%s)
q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; $PY $E/fulleval7b.py --ckpt $f --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 5; }
if [ "${SHARED:-0}" = 1 ]; then   # GPU shared with other services (~100 GB taken): two waves of two queues, same specs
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
python3 - $o $n <<'PY' >> $O/summary.jsonl
import json, os, sys
o, n = sys.argv[1:3]; r = {}
for k in ('avg8', 'mmlu', 'pro', 'gen'):
    p = f'{o}/{k}/summary.json'
    if os.path.exists(p): [r.update(v) for v in json.load(open(p)).values()]
pick = lambda t: r[t].get('acc_norm,none', r[t].get('acc,none')) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
row = dict(name=n)
row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
for t, key, name in (('mmlu', 'acc,none', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'acc,none', 'mmlu_pro_5shot'),
                     ('gsm8k_cot', 'exact_match,strict-match', 'gsm8k_8shot_cot'), ('humaneval', 'pass@1,create_test', 'humaneval')):
    if t in r and key in r[t]: row[name] = round(100 * r[t][key], 2)
print(json.dumps(row))
PY
touch $o/DONE; say "$n done in $(( ($(date +%s) - t0) / 60 )) min: $(tail -1 $O/summary.jsonl)"
