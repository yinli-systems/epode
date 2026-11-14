#!/bin/bash
# Eval pod (2026-11-14): scores every two-worker mean that avg8_watch6.sh on pod M publishes, so the training GPUs only train.
# Per 1000-step checkpoint s: /workspace/kf_eval28/avg8q/avg_<s>.f16.pt (or w1_<s> when N's weights were missing), read
# only after its .md5 marker exists, copied to local disk and md5-checked. Names are probed, the folder is never listed
# (relay18.py rule for /workspace). Scored in parallel on this GPU:
#   avg8   the eight tasks of avg8_watch5.sh with the same specs (0-shot, batch 16), every item
#   mmlu   mmlu 5-shot (lm-eval, 14,042 q)        pro   leaderboard_mmlu_pro 5-shot (12,032 q)
#   gen    gsm8k_cot 8-shot, humaneval 0-shot (fast generation)
# Results: /opt/t18/avg8q/res_<name>/<queue>/summary.json and one line per checkpoint in /opt/t18/avg8q/summary.jsonl
# (local; avg8 picks acc_norm except winogrande / boolq acc, as avg8_watch5.sh). The local copy of a model is kept on
# 5000-step milestones only. From step 28,000 (2026-11-14 14:50) hf17/modeling_epode.py is the fused Triton port
# (repo ac18b38: fused prefill + Triton decoder; per-item parity in reports/fused_moe_7b.md); gen queue memory 0.16 -> 0.30. GPU work holds /opt/t18/gpu.lock (shared with base7b.sh). usage: [KF_Q=src] [KF_L=local copies] [KF_O=results] [KF_ONCE=1] evalpod_avg8.sh [first=27000] [last=71000]
FIRST=${1:-27000}; LAST=${2:-71000}; Q=${KF_Q:-/workspace/kf_eval28/avg8q}; L=${KF_L:-/opt/t18/xw23}; O=${KF_O:-/opt/t18/avg8q}; R=/opt/keyframe-v12-20261106
mkdir -p $L $O; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
G=$($PY -c "
import torch
x = torch.randn(64, 256, device='cuda', dtype=torch.bfloat16); w = torch.randn(4, 256, 128, device='cuda', dtype=torch.bfloat16)
offs = torch.tensor([10, 30, 30, 64], device='cuda', dtype=torch.int32)
try:
    y = torch._grouped_mm(x, w, offs=offs); ref = torch.cat([x[:10] @ w[0], x[10:30] @ w[1], x[30:64] @ w[3]])
    print(1 if (y.float() - ref.float()).abs().max().item() < 0.5 else 0)
except Exception as e: print(0)" 2>/dev/null | tail -1)
export EPODE_MOE_GROUPED=${G:-0}
say() { echo "$(date -u +%T) EVALQ $*"; }
say "grouped GEMM $EPODE_MOE_GROUPED; waiting for steps $FIRST..$LAST in $Q"
while true; do
  for s in $(seq $FIRST 1000 $LAST); do
    for n in avg_$s w1_$s; do
      [ -e $O/res_$n/DONE ] && continue 2
      [ -e $Q/$n.f16.pt.md5 ] || continue
      m=$(cat $Q/$n.f16.pt.md5); f=$L/$n.f16.pt; o=$O/res_$n; mkdir -p $o
      if [ "$(md5sum $f 2>/dev/null | cut -c1-32)" != "$m" ]; then
        say "step $s: copying $n"; cp $Q/$n.f16.pt $f.part && mv $f.part $f
        [ "$(md5sum $f | cut -c1-32)" = "$m" ] || { say "step $s: MD5 MISMATCH for $n (will retry)"; rm -f $f; sleep 600; continue 2; }
      fi
      say "step $s: scoring $n"; t0=$(date +%s)
      q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; $PY runs17/fulleval7b.py --ckpt $f --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 5; }
      (   # /opt/t18/gpu.lock: one GPU job at a time (base7b.sh baselines take the same lock)
      flock 9
        q avg8 0.22 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
        q mmlu 0.20 mmlu:5:32
        q pro 0.20 leaderboard_mmlu_pro:5:32
        EPODE_FAST_GEN=1 q gen 0.30 gsm8k_cot:8:64 humaneval:0:64
        wait
      ) 9> /opt/t18/gpu.lock
      bad=$(for k in avg8 mmlu pro gen; do [ -s $o/$k/summary.json ] || echo $k; done | tr '\n' ' ')
      if [ -n "$bad" ]; then
        x=$(( $(cat $o/failed 2>/dev/null || echo 0) + 1 )); echo $x > $o/failed
        say "step $s: FAILED queues: $bad(try $x) $(for k in $bad; do grep -aE 'Error|Traceback' $o/$k.log | tail -1 | cut -c1-160; done)"
        [ $x -lt 3 ] && continue 2
      fi
      python3 - $o $s $n $m <<'PY' >> $O/summary.jsonl
import json, os, sys
o, s, n, m = sys.argv[1:5]; r = {}
for k in ('avg8', 'mmlu', 'pro', 'gen'):
    p = f'{o}/{k}/summary.json'
    if os.path.exists(p): [r.update(v) for v in json.load(open(p)).values()]
pick = lambda t: r[t].get('acc_norm,none', r[t].get('acc,none')) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
row = dict(step=int(s), model='mean of both workers' if n.startswith('avg_') else 'worker 1 only', items='all', md5=m[:12])
row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
for t, key, name in (('mmlu', 'acc,none', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'acc,none', 'mmlu_pro_5shot'),
                     ('gsm8k_cot', 'exact_match,strict-match', 'gsm8k_8shot_cot'), ('humaneval', 'pass@1,create_test', 'humaneval')):
    if t in r and key in r[t]: row[name] = round(100 * r[t][key], 2)
print(json.dumps(row))
PY
      touch $o/DONE; say "step $s: done in $(( ($(date +%s) - t0) / 60 )) min: $(tail -1 $O/summary.jsonl | cut -c1-300)"
      [ $((s % 5000)) -eq 0 ] || rm -f $f
      [ -n "$KF_ONCE" ] && exit 0                                   # positive-control run: one checkpoint
      continue 2
    done
  done
  sleep 120
done
