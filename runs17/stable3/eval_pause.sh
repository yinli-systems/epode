#!/bin/bash
# Paused evaluation of one stable3 checkpoint on pod M (the trainer must be stopped), then training resumes.
# Control first: mxs rescored must match its 2026-11-16 scores on this machine (avg8 70.03, MMLU 53.24, MMLU-Pro 30.93,
# GSM8K 62.09, HumanEval 30.49); it is scored once and reused for later pauses. Same queues and specs as eval_mid39.sh.
# usage: eval_pause.sh <step>     results: /opt/t18ev/stable3_eval/summary.jsonl
S=$1; R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/stable3_eval; W=$O/weights; mkdir -p $O $W; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date -u +%T) S3EV $*" | tee -a $O/run.log; }
pgrep -f "train_text13.py --reels" >/dev/null && { say "trainer is running: not evaluating"; exit 1; }
C=$(printf "runs7b/stable3/step_%07d.pt" $S); F=$W/s$S.f16.pt
[ -s $C ] || { say "missing $C"; exit 1; }
[ -s $F ] || $PY - $C $F <<'PYX'
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
torch.save(dict(model={k: (v.half() if torch.is_floating_point(v) else v) for k, v in c['model'].items()}, step=c.get('step'), source=sys.argv[1]), sys.argv[2])
PYX
score() {  # name file
  local n=$1 f=$2 o=$O/res_$1; mkdir -p $o; [ -e $o/DONE ] && return; t0=$(date +%s)
  q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; $PY $E/fulleval7b.py --ckpt $f --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 5; }
  q avg8 0.22 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
  q mmlu 0.20 mmlu:5:32
  q pro 0.20 leaderboard_mmlu_pro:5:32
  EPODE_FAST_GEN=1 q gen 0.30 gsm8k_cot:8:64 humaneval:0:64
  wait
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
  touch $o/DONE; say "$n done in $(( ($(date +%s) - t0) / 60 )) min: $(tail -1 $O/summary.jsonl)"; }
score mxs $E/mid39_eval/weights/mxs.f16.pt
c=$(python3 -c "
import json
x = [json.loads(l) for l in open('$O/summary.jsonl') if '\"mxs\"' in l][-1]
ref = dict(avg8=70.03, mmlu_5shot=53.24, mmlu_pro_5shot=30.93, gsm8k_8shot_cot=62.09, humaneval=30.49)
tol = dict(avg8=0.3, mmlu_5shot=0.3, mmlu_pro_5shot=0.4, gsm8k_8shot_cot=1.5, humaneval=2.5)
bad = {k: (x.get(k), v) for k, v in ref.items() if x.get(k) is None or abs(x[k] - v) > tol[k]}
print('CONTROL_OK' if not bad else f'CONTROL_FAIL {bad}')")
say "positive control (mxs): $c"
[ "${c%% *}" = CONTROL_OK ] && score s$S $F || say "control failed: step $S not scored"
rm -f $F
say "S3EV_DONE step $S; resuming training"
cd $R && (nohup setsid bash runs17/stable3/run_stable3.sh > /dev/null 2>&1 < /dev/null &)
