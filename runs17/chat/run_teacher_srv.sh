#!/bin/bash
# Teacher generation, resumable: vLLM server (Qwen3-Next-80B-A3B-Instruct-FP8 on the H200) + gen_teacher_srv.py client that
# appends each finished conversation to raw.jsonl; then maths / code verification (verify_gen.py).
# Rerunning the same command after a stop continues where it was (input.jsonl is only built once).
# usage: run_teacher_srv.sh NAME CAPS [extra gen_teacher_srv args]
N=$1; CAPS=$2; shift 2
C=/opt/chat17; R=/opt/keyframe-v12-20261106/runs17/chat; D=$C/data/gen/$N; mkdir -p $D
M=${TEACHER:-$C/models/Qwen3-30B-A3B-Instruct-2507-FP8}; PORT=8100; TN=$(basename $M)
export HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false XDG_CACHE_HOME=/opt/cache
export PATH=$C/vllm/bin:/usr/local/cuda/bin:$PATH   # ninja + nvcc: flashinfer JIT-compiles the GDN prefill kernel on the H200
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
start_server() {
for SQ in ${SEQS:-512} 256; do
  curl -sf localhost:$PORT/health > /dev/null && break
  nohup setsid $C/vllm/bin/vllm serve $M --served-model-name teacher --port $PORT --gpu-memory-utilization ${UTIL:-0.90} \
     --max-model-len 12288 --max-num-seqs $SQ --max-num-batched-tokens 16384 --enable-prefix-caching --seed 1234 --gdn-prefill-backend ${GDN:-triton} \
     --uvicorn-log-level warning > $C/logs/teacher_server_${N}_$SQ.log 2>&1 < /dev/null &
  echo $! > $C/logs/teacher_server.pid; echo "TEACHER_SERVER_START max_num_seqs $SQ $(date -u +%H:%M:%S)"
  for i in $(seq 1 180); do curl -sf localhost:$PORT/health > /dev/null && break; kill -0 $(cat $C/logs/teacher_server.pid) 2>/dev/null || break; sleep 10; done
  # a short real request: the engine must survive its first prefill + decode (the GDN prefill path failed without flashinfer)
  curl -sf localhost:$PORT/health > /dev/null && curl -sf localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"teacher","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":16}' > /dev/null \
     && { CONC=$SQ; return 0; }
  echo "TEACHER_SERVER_FAIL max_num_seqs $SQ"; grep -aE "Error|error" $C/logs/teacher_server_${N}_$SQ.log | tail -5 | cut -c1-300
  pkill -f "vllm serve $M"; sleep 15
done
curl -sf localhost:$PORT/health > /dev/null
}
for attempt in 1 2 3 4 5; do
  start_server || { echo TEACHER_SERVER_FAIL; exit 1; }
  echo "TEACHER_SERVER_UP $(date -u +%H:%M:%S) conc ${CONC:-1024} attempt $attempt"
  ( # stall watchdog: generated-token counter flat for 4 min while requests run -> kill the server (client stops, loop resumes)
    last=-1; flat=0
    while sleep 60; do
      m=$(curl -s -m 20 localhost:$PORT/metrics) || m=""
      g=$(echo "$m" | awk '/^vllm:generation_tokens_total/{print $2}'); r=$(echo "$m" | awk '/^vllm:num_requests_running/{print $2}')
      if [ -n "$g" ] && [ "$g" = "$last" ] && [ "${r%.*}" -gt 0 ] 2>/dev/null; then flat=$((flat+1)); else flat=0; fi
      last=$g
      [ $flat -ge 4 ] && { echo "TEACHER_STALL $(date -u +%H:%M:%S) gen_tokens $g running $r: killing the server"; pkill -f "vllm serve $M"; flat=0; }
    done ) & WD=$!
  $C/vllm/bin/python $R/gen_teacher_srv.py --inp $D/input.jsonl --out $D/raw.jsonl --conc ${CONC:-512} --teacher-name $TN "$@"; rc=$?
  kill $WD 2>/dev/null
  [ $rc -eq 0 ] && break
  echo "TEACHER_CLIENT_RC $rc attempt $attempt: restarting the server"; pkill -f "vllm serve $M"; sleep 30
done
written=$(wc -l < $D/raw.jsonl); total=$(wc -l < $D/input.jsonl)
[ "$written" -ge "$total" ] || { echo "TEACHER_INCOMPLETE $written / $total"; exit 1; }
$C/venv/bin/python $R/verify_gen.py $D/raw.jsonl $D/verified_main.jsonl.tmp && mv $D/verified_main.jsonl.tmp $D/verified_main.jsonl || { echo TEACHER_VERIFY_FAIL; exit 1; }
# retry pass: maths / code rows that failed verification get one more attempt (new seeds, 3,072-token cap)
$C/venv/bin/python - $D/raw.jsonl $D/verified_main.jsonl $D/retry_in.jsonl <<'PY'
import json, sys
ok = {json.loads(l)['_key'] for l in open(sys.argv[2])}
n = 0
with open(sys.argv[3], 'w') as f:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r.get('task') in ('gsm', 'math', 'code') and r['_key'] not in ok and r.get('messages'):
            q = {k: v for k, v in r.items() if k not in ('teacher', 'drop', 'late_drop', '_key', 'future_users')}
            q['messages'] = [m for m in r['messages'] if m['role'] == 'user'][:1]; q['id'] = r['_key'] + '_r1'
            f.write(json.dumps(q, ensure_ascii=False) + '\n'); n += 1
print('RETRY_INPUT', n, flush=True)
PY
grep -qxF "append $D/raw_retry.jsonl" $C/persist.list || echo "append $D/raw_retry.jsonl" >> $C/persist.list
if [ -s $D/retry_in.jsonl ]; then
  start_server && $C/vllm/bin/python $R/gen_teacher_srv.py --inp $D/retry_in.jsonl --out $D/raw_retry.jsonl --conc ${CONC:-512} --teacher-name $TN --salt _r1 --max-tokens 3072
  $C/venv/bin/python $R/verify_gen.py $D/raw_retry.jsonl $D/verified_retry.jsonl || { echo TEACHER_VERIFY_FAIL retry; exit 1; }
fi
[ -n "$KEEP_SERVER" ] || { pkill -f "vllm serve $M"; sleep 20; }
[ -s $D/verified_main.jsonl ] || { echo TEACHER_VERIFY_FAIL empty; exit 1; }
cat $D/verified_main.jsonl $D/verified_retry.jsonl 2>/dev/null > $D/verified.jsonl.tmp && mv $D/verified.jsonl.tmp $D/verified.jsonl
echo "VERIFIED_ALL $(wc -l < $D/verified.jsonl) rows (main $(wc -l < $D/verified_main.jsonl), retry $(wc -l < $D/verified_retry.jsonl 2>/dev/null || echo 0))"
echo "file $D/verified.jsonl" >> $C/persist.list
echo TEACHER_DONE $N
