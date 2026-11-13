#!/bin/bash
# Pause at a checkpoint: score the TWO-WORKER MEAN of that step on the free trainer GPU, all items, same specs as the
# earlier full suites (0-shot avg8 + CSQA, 5-shot MMLU and MMLU-Pro, 8-shot GSM8K CoT, 4-shot Minerva MATH, HumanEval(+), MBPP(+)).
# usage: ev23.sh <N|M> <step> <export|eval|sum|kill>
ME=$1; S=$2; PH=$3; R=/opt/keyframe-v12-20261106; X=/opt/t18/xw23; O=/opt/t18/ev23_$S; mkdir -p $X $O; cd $R
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
PY=/opt/omni-tide-20261102/.venv/bin/python; ulimit -n 524288
[ $ME = N ] && PEER=M || PEER=N
own=$X/${ME}_$S.f16.pt; peer=$X/${PEER}_$S.f16.pt; avg=$X/avg_$S.f16.pt
running() { ps -eo args | grep "train_text13.py" | grep -v grep | grep -q .; }
case $PH in
export)
  running && { echo "REFUSED: the trainer is running"; exit 1; }
  ck=runs7b/main/step_$(printf %07d $S).pt; [ -s $ck ] || { echo "EV23 no checkpoint $ck"; exit 1; }
  [ -s $own ] || { $PY xw20.py export $ck $own.part 2>&1 | tail -1 && mv $own.part $own; }
  echo "$(date -u +%T) EV23_EXPORTED $own $(stat -c %s $own)" ;;
eval)
  running && { echo "REFUSED: the trainer is running"; exit 1; }
  [ -s $own ] && [ -s $peer ] || { echo "EV23 missing input"; exit 1; }
  [ -s $avg ] || { $PY xw20.py mean $avg.part $own $peer 2>&1 | tail -1 && mv $avg.part $avg; }
  [ -s $avg ] || { echo "EV23 mean failed"; exit 1; }
  echo "$(date -u +%T) EV23 mean ready; queues start"
  # q <name> <mem-frac> <shard i/n or -> specs...   scores the two-worker mean; qs: the same for the multi-step average
  CK=$avg; OD=$O
  q() { n=$1; f=$2; sh=$3; shift 3; [ "$sh" = - ] && sh="" || sh="--shard $sh"
        $PY runs17/fulleval7b.py --ckpt $CK --out $OD/$n --mem-frac $f $sh --specs "$@" > $OD/$n.log 2>&1 < /dev/null &
        sleep 3; }
  M4=128
  # Caps: the model takes ~23 GB with a batch loaded; the GPU saturates, so more processes do not shorten the wall time.
  if [ $ME = N ]; then
    q hs 0.10 - hellaswag:0:64
    q mmlu 0.12 - mmlu:5:32
    q gsm 0.12 - gsm8k_cot:8:128
    q math_alg 0.115 - minerva_math_algebra:4:$M4
    q math_pre 0.115 - minerva_math_prealgebra:4:$M4
    q math_nc 0.115 - minerva_math_num_theory:4:$M4 minerva_math_counting_and_prob:4:$M4
    q math_ia 0.115 - minerva_math_intermediate_algebra:4:$M4
    q math_gp 0.115 - minerva_math_geometry:4:$M4 minerva_math_precalc:4:$M4
  else
    q core 0.10 - arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:64
    q pro 0.12 - leaderboard_mmlu_pro:5:32
    q he 0.12 - humaneval:0:64 humaneval_plus:0:64
    q mbpp 0.15 - mbpp:3:64 mbpp_plus:3:64
    # the average of this step's mean with the means of the earlier steps in SOUP (built beforehand: avg_<step>.f16.pt)
    if [ -n "$SOUP" ]; then
      ins="$avg"; ok=1; for s in $SOUP; do [ -s $X/avg_$s.f16.pt ] && ins="$ins $X/avg_$s.f16.pt" || ok=0; done
      SF=$X/soup_$(echo $SOUP | tr ' ' '_')_$S.f16.pt
      if [ $ok = 1 ]; then
        [ -s $SF ] || { nice -n 5 $PY xw20.py mean $SF.part $ins 2>&1 | tail -1 && mv $SF.part $SF; }
        if [ -s $SF ]; then
          echo "$(date -u +%T) EV23 multi-step average ready: $SF"; CK=$SF; OD=$O/soup; mkdir -p $OD
          q hs 0.10 - hellaswag:0:64
          q core 0.10 - arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:64
          q mmlu 0.12 - mmlu:5:32
          q gsm 0.12 - gsm8k_cot:8:128
        else echo "EV23 multi-step average failed: skipped"; fi
      else echo "EV23 multi-step average skipped: an input mean is missing"; fi
    fi
  fi
  wait
  for l in $O/*.log $O/soup/*.log; do [ -e $l ] || continue; grep -q '^FULLEVAL_ALL_DONE' $l && echo "ok $(basename $l)" || echo "FAILED $(basename $l): $(grep -aE 'Error|error|Traceback' $l | tail -1 | cut -c1-200)"; done
  echo "$(date -u +%T) EV23_DONE" ;;
sum)
  python3 - $O <<'PY'
import json, glob, sys, os, collections
for tag, pat in (('EV23_RES', '/*/*.json'), ('EV23_SOUP', '/soup/*/*.json')):
    acc = collections.defaultdict(lambda: collections.defaultdict(float)); W = collections.Counter(); parts = collections.Counter(); secs = collections.Counter()
    for f in sorted(glob.glob(sys.argv[1] + pat)):
        if f.endswith('summary.json'): continue
        d = json.load(open(f))
        for t, m in d['results'].items():
            if t.startswith('mmlu_'): continue
            w = m.get('sample_len', 1) or 1; W[t] += w; parts[t] += 1; secs[t] = max(secs[t], d.get('seconds') or 0)
            for k, v in m.items():
                if 'stderr' not in k and k != 'sample_len' and isinstance(v, float): acc[t][k.replace(',none', '')] += w * v
    for t in acc:
        print(tag, t, 'n', W[t], 'parts', parts[t], secs[t], 's', json.dumps({k: round(100 * v / W[t], 2) for k, v in acc[t].items()}))
PY
  ;;
kill)
  for p in $(ps -eo pid,args | grep "runs17/fulleval7b.py" | grep -v grep | awk '{print $1}'); do kill $p; done; sleep 5
  ps -eo pid,args | grep "runs17/fulleval7b.py" | grep -v grep | wc -l ;;
esac
