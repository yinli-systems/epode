#!/bin/bash
# Teacher generation over the prompt pools (one vLLM engine for all pools), then verification of maths / code.
# usage: run_teacher.sh NAME CAPS [extra gen_teacher args]   CAPS e.g. "wc_en=24000,wc_zh=14000,..." (pool=max rows)
N=$1; CAPS=$2; shift 2
C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; D=$C/data/gen/$N; mkdir -p $D
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_USE_V1=1
$C/venv/bin/python - "$CAPS" $D/input.jsonl <<'PY'
import json, sys
caps = dict((k, int(v)) for k, v in (x.split('=') for x in sys.argv[1].split(',')))
with open(sys.argv[2], 'w') as f:
    for p, n in caps.items():
        for i, l in enumerate(open(f'/opt/chat17/data/prompts/{p}.jsonl')):
            if i >= n: break
            f.write(l)
print('TEACHER_INPUT', sum(1 for _ in open(sys.argv[2])), json.dumps(caps), flush=True)
PY
$C/vllm/bin/python $R/gen_teacher.py --model $C/models/Qwen3-Next-80B-A3B-Instruct --inp $D/input.jsonl --out $D/raw.jsonl "$@" 2>&1 | grep -aE "GEN|Error|error|Traceback" 
$C/venv/bin/python $R/verify_gen.py $D/raw.jsonl $D/verified.jsonl
echo TEACHER_DONE $N
