#!/bin/bash
# Scores mid39 on pod M once training has finished (the GPU only trains while the trainer runs).
# Candidates, in order:
#   vx39   the start point, scored again here as the positive control: must match the eval pod (avg8 69.75, MMLU 52.26,
#          MMLU-Pro 30.08, GSM8K 61.87, HumanEval 30.49) within noise, or the rest is not reported
#   m1500  last checkpoint                       ms3   mean of steps 1000 / 1250 / 1500
#   mx     vx39 1/2 + m1500 1/2                  mxs   vx39 1/2 + ms3 1/2
# Same queues and specs as the eval pod (evalpod_avg8.sh): avg8 0-shot batch 16, MMLU 5-shot, MMLU-Pro 5-shot,
# GSM8K 8-shot CoT + HumanEval 0-shot, in parallel. Rows: /opt/t18ev/mid39_eval/summary.jsonl.
# Afterwards the public-baseline runner (bench26n.sh) resumes.
R=/opt/keyframe-v12-20261106; E=/opt/t18ev; O=$E/mid39_eval; W=$O/weights; mkdir -p $O $W; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date -u +%T) MID39EV $*" | tee -a $O/run.log; }
until tail -n 3 runs7b/mid39/log.jsonl 2>/dev/null | grep -q '"event": "done"' && ! pgrep -f "train_text13.py --reels" >/dev/null; do sleep 60; done
say "training finished; building candidates"
exp() {  # trainer checkpoint -> f16 model file
  [ -s $2 ] || $PY - $1 $2 <<'PYX'
import sys, torch
c = torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)
torch.save(dict(model={k: (v.half() if torch.is_floating_point(v) else v) for k, v in c['model'].items()}, step=c.get('step'), source=sys.argv[1]), sys.argv[2])
PYX
}
C=runs7b/mid39; V=$R/runs7b/init_mid39/vx39.f16.pt
for s in 1000 1250 1500; do exp $C/step_000$s.pt $W/m$s.f16.pt; done
[ -s $W/ms3.f16.pt ] || $PY $E/soup2728/soup3.py $W/ms3.f16.pt $W/m1000.f16.pt:1/3 $W/m1250.f16.pt:1/3 $W/m1500.f16.pt:1/3 >> $O/soup.log 2>&1
[ -s $W/mx.f16.pt ] || $PY $E/soup2728/soup3.py $W/mx.f16.pt $V:1/2 $W/m1500.f16.pt:1/2 >> $O/soup.log 2>&1
[ -s $W/mxs.f16.pt ] || $PY $E/soup2728/soup3.py $W/mxs.f16.pt $V:1/2 $W/ms3.f16.pt:1/2 >> $O/soup.log 2>&1
md5sum $W/*.f16.pt > $W/MD5SUMS; say "candidates: $(ls $W | tr '\n' ' ')"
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
score vx39 $V
c=$(python3 -c "
import json
x = [json.loads(l) for l in open('$O/summary.jsonl') if '\"vx39\"' in l][-1]
ref = dict(avg8=69.75, mmlu_5shot=52.26, mmlu_pro_5shot=30.08, gsm8k_8shot_cot=61.87, humaneval=30.49)
tol = dict(avg8=0.3, mmlu_5shot=0.3, mmlu_pro_5shot=0.4, gsm8k_8shot_cot=1.5, humaneval=2.5)
bad = {k: (x.get(k), v) for k, v in ref.items() if x.get(k) is None or abs(x[k] - v) > tol[k]}
print('CONTROL_OK' if not bad else f'CONTROL_FAIL {bad}')")
say "positive control (vx39 on M vs eval pod): $c"
[ "${c%% *}" = CONTROL_OK ] || { say "STOP: harness differs from the eval pod"; exit 1; }
for n in m1500 ms3 mx mxs; do score $n $W/$n.f16.pt; done
say MID39_EVAL_DONE
cd /opt/t18e/bench26 && echo "$(date -u +%T) BENCH26 --- resumed after mid39 eval ---" >> run.log && nohup setsid bash bench26n.sh /opt/t18e/bench26/models26.txt > bench26n.out 2>&1 < /dev/null &
