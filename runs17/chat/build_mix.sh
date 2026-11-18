#!/bin/bash
# SFT mix v1 for both models: verified teacher data (by pool) + curated Tulu-3 subsets, every file decontaminated
# (decon_chat.py) -> pretraining replay per tokenizer (build_replay.py, 15% of tokens) -> packed rows (pack_sft.py).
# usage: build_mix.sh GEN_NAME MIX_NAME
G=$1; MX=$2; C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; PY=$C/venv/bin/python; D=$C/data/mix/$MX; mkdir -p $D
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
$PY - $C/data/gen/$G/verified.jsonl $D <<'PY'
import json, sys, collections
pool = lambda s: ('emp' if s in ('esconv', 'cpsycound', 'persona_en', 'persona_zh') else 'rw' if s.startswith('persona_rw') else
                  'math' if s.startswith(('gsm8k', 'math_train', 'numina')) else 'code' if s.startswith('kodcode') else
                  'ident' if s == 'identity' else 'chat_zh' if s in ('magpie_qwen2_zh',) or s.startswith('coig') else 'chat')
out = {}; n = collections.Counter()
for l in open(sys.argv[1]):
    r = json.loads(l); p = pool(r['src'])
    if p == 'chat' and r.get('lang') == 'zh': p = 'chat_zh'
    out.setdefault(p, open(f'{sys.argv[2]}/t_{p}.jsonl', 'w')).write(l); n[p] += 1
print('SPLIT', dict(n))
PY
$PY $R/curated.py $D/c_tulu.jsonl
for f in $D/t_*.jsonl $D/c_tulu.jsonl; do $PY $R/decon_chat.py check $f ${f%.jsonl}.clean.jsonl; done
for K in verse1b canto3b; do [ -s $C/data/replay/$K.u32 ] || $PY $R/build_replay.py $K $C/data/replay/$K.u32 --tokens 60000000; done
# epochs: emotional support, identity and video-rewrite data twice (small, central to the chat style), the rest once
SPEC="$D/t_chat.clean.jsonl=1,$D/t_chat_zh.clean.jsonl=1,$D/t_emp.clean.jsonl=2,$D/t_rw.clean.jsonl=2,$D/t_ident.clean.jsonl=2,$D/t_math.clean.jsonl=1,$D/t_code.clean.jsonl=1,$D/c_tulu.clean.jsonl=1"
for K in verse1b canto3b; do $PY $R/pack_sft.py --kind $K --spec "$SPEC" --out $D/pack_$K --replay $C/data/replay/$K.u32 --replay-share 0.15 | grep -E "PACKED|SRC"; done
for K in verse1b canto3b; do [ -s $D/pack_$K/meta.json ] || { echo "BUILD_MIX_FAIL pack_$K missing"; exit 1; }; done
for f in $D/t_*.clean.jsonl; do [ -s $f ] || { echo "BUILD_MIX_FAIL empty $f"; exit 1; }; done
echo BUILD_MIX_DONE $MX
