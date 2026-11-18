#!/bin/bash
# Teacher generation, resumable: vLLM server (Qwen3-Next-80B-A3B-Instruct-FP8 on the H200) + gen_teacher_srv.py client that
# appends each finished conversation to raw.jsonl; then maths / code verification (verify_gen.py).
# Rerunning the same command after a stop continues where it was (input.jsonl is only built once).
# usage: run_teacher_srv.sh NAME CAPS [extra gen_teacher_srv args]
N=$1; CAPS=$2; shift 2
C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; D=$C/data/gen/$N; mkdir -p $D
M=${TEACHER:-$C/models/Qwen3-Next-80B-A3B-Instruct-FP8}; PORT=8100
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [ ! -s $D/input.jsonl ]; then
$C/venv/bin/python - "$CAPS" $D/input.jsonl <<'PY'
import json, sys
caps = dict((k, int(v)) for k, v in (x.split('=') for x in sys.argv[1].split(',')))
with open(sys.argv[2] + '.tmp', 'w') as f:
    for p, n in caps.items():
        for i, l in enumerate(open(f'/opt/chat17/data/prompts/{p}.jsonl')):
            if i >= n: break
            f.write(l)
import os; os.replace(sys.argv[2] + '.tmp', sys.argv[2])
print('TEACHER_INPUT', sum(1 for _ in open(sys.argv[2])), json.dumps(caps), flush=True)
PY
fi
grep -q "$D/raw.jsonl" $C/persist.list 2>/dev/null || { echo "file $D/input.jsonl" >> $C/persist.list; echo "append $D/raw.jsonl" >> $C/persist.list; }
for SQ in ${SEQS:-1024} 512 256; do
  curl -sf localhost:$PORT/health > /dev/null && break
  nohup setsid $C/vllm/bin/vllm serve $M --served-model-name teacher --port $PORT --gpu-memory-utilization ${UTIL:-0.90} \
     --max-model-len 12288 --max-num-seqs $SQ --max-num-batched-tokens 16384 --enable-prefix-caching --seed 1234 \
     --uvicorn-log-level warning > $C/logs/teacher_server_${N}_$SQ.log 2>&1 < /dev/null &
  echo $! > $C/logs/teacher_server.pid; echo "TEACHER_SERVER_START max_num_seqs $SQ"
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health > /dev/null && break; kill -0 $(cat $C/logs/teacher_server.pid) 2>/dev/null || break; sleep 10; done
  curl -sf localhost:$PORT/health > /dev/null && { CONC=$SQ; break; }
  echo "TEACHER_SERVER_FAIL max_num_seqs $SQ"; grep -aE "Error|error" $C/logs/teacher_server_${N}_$SQ.log | tail -5 | cut -c1-300
  pkill -f "vllm serve $M"; sleep 15
done
curl -sf localhost:$PORT/health > /dev/null || { echo TEACHER_SERVER_FAIL; exit 1; }
echo "TEACHER_SERVER_UP $(date -u +%H:%M:%S)"
$C/vllm/bin/python $R/gen_teacher_srv.py --inp $D/input.jsonl --out $D/raw.jsonl --conc ${CONC:-1024} "$@"
written=$(wc -l < $D/raw.jsonl); total=$(wc -l < $D/input.jsonl)
[ "$written" -ge "$total" ] || { echo "TEACHER_INCOMPLETE $written / $total"; exit 1; }
[ -n "$KEEP_SERVER" ] || { pkill -f "vllm serve $M"; sleep 20; }
$C/venv/bin/python $R/verify_gen.py $D/raw.jsonl $D/verified.jsonl.tmp && mv $D/verified.jsonl.tmp $D/verified.jsonl
echo "file $D/verified.jsonl" >> $C/persist.list
echo TEACHER_DONE $N
