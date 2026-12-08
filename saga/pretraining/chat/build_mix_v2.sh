#!/bin/bash
# SFT mix v2 for Canto 3.3B (2026-11-22):
#   1. final quality gate (v2_to_msgs.py): rewrite / IF / honesty -> messages (rule-clean, reward floor p10)
#   2. maths + code from v1, verified (verify_gen.py: answer == reference / tests pass), sampled: gsm 2k, MATH 2.5k,
#      Numina 3.5k, KodCode 7k (v1 replies are long-form CoT: fine for maths / code)
#   3. decontamination of every file against all scored sets + chat evals incl. IFEval (decon_chat.py, 13-gram, decoded text)
#   4. packing (pack_sft.py, seq 4096): chat / IF / honesty x2 epochs, maths / code x1, + 15% pretraining replay
# usage: build_mix_v2.sh [MIX=v2_canto]
MX=${1:-v2_canto}; export MX; C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; V=$C/vllm/bin/python; G=$C/data/gen/v2; D=$C/data/mix/$MX
mkdir -p $D; L=$C/logs/build_mix_$MX.log; say() { echo "$(date -u +%T) MIXV2 $*" | tee -a $L; }
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CHAT17_WORKERS=48
cd $R
for f in rw_full if_full hon; do python3 v2_to_msgs.py $G/$f.jsonl $D/$f.msgs.jsonl --drop-pct 10 | tee -a $L; done
python3 - <<'PY' | tee -a $L
import json, random, collections
rng = random.Random(7); by = collections.defaultdict(list)
for l in open('/opt/chat17/data/gen/v1/mathcode_verified.jsonl'):
    r = json.loads(l)
    if r.get('drop') or not r.get('messages'): continue
    s = r['src']; k = 'gsm' if s.startswith('gsm') else 'math' if s.startswith('math_train') else 'numina' if s.startswith('numina') else 'code' if s.startswith('kodcode') else None
    if k: by[k].append(r)
CAP = {'gsm': 2000, 'math': 2500, 'numina': 3500, 'code': 7000}
out = []
for k, rs in by.items():
    rng.shuffle(rs); out += rs[:CAP[k]]
rng.shuffle(out)
with open('/opt/chat17/data/mix/MXDIR/mathcode.msgs.jsonl'.replace('MXDIR', __import__('os').environ.get('MX', 'v2_canto')), 'w') as f:
    for r in out: f.write(json.dumps({'id': r['id'], 'src': r['src'], 'lang': r.get('lang'), 'messages': [m for m in r['messages'] if m['role'] in ('user', 'assistant')]}, ensure_ascii=False) + '\n')
print('MATHCODE verified available', {k: len(v) for k, v in by.items()}, '-> used', len(out))
PY
for f in rw_full if_full hon mathcode; do
  $V decon_chat.py check $D/$f.msgs.jsonl $D/$f.clean.jsonl | tee -a $L
done
SPEC="$D/rw_full.clean.jsonl=2,$D/if_full.clean.jsonl=2,$D/hon.clean.jsonl=2,$D/mathcode.clean.jsonl=1"
$V pack_sft.py --kind canto3b --spec "$SPEC" --out $D/pack --replay $C/data/replay/canto3b.u32 --replay-share 0.15 --seq 4096 | tee -a $L
say BUILD_MIX_V2_DONE
