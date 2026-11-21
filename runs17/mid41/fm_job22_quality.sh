#!/bin/bash
# Eval pod (2026-11-15), review round: one engine x precision per call, through lockrun_v3.sh.
#   ours: hf/serve_epode.py (chunk 8192, mixed default on), EPODE_FP8=1 for fp8 (W8A16)
#   vllm: Saga in vLLM 0.20 through tools/vllm_epode (plugin dir /opt/t18/fm/vplug2), --quantization fp8 for fp8 (W8A8)
# phase main: positive control, served quality (lm-eval local-completions, gsm8k_cot 8-shot and humaneval 0-shot, the
#   offline reference protocol: built-in tasks, BOS first, default generation settings, seed 1234; identical token ids
#   for both engines through the client tokenizer /opt/t18/fm/tok_epode_bos), then the serving matrix 5 times + goodput.
# phase grid: positive control, boundary grid (fm_serve_grid.sh), control again (ours).
# phase quality (copy fm_job22_quality.sh, 2026-11-21): positive control and served quality only, no serving matrix.
# usage: fm_job22_quality.sh <ours|vllm> <bf16|fp8> quality
ENG=$1; PREC=$2; PH=$3; TAG=${ENG}_${PREC}_r4
P=/opt/t18/fm/port11; O=/opt/t18/fm/serve; W=/opt/t18/fm/vsaga; MD=/opt/t18/fm/saga_hf; CK=${CK:-/opt/t18/xw23/soup6_21500_26000.f16.pt}
PY=${PY:-/opt/omni-tide-20261102/.venv/bin/python}
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) FM22 $TAG $PH $*"; }
mkdir -p $O/$TAG
if [ $ENG = ours ]; then
  cd /opt/keyframe-v12-20261106
  export PYTHONPATH=/opt/t18/mathlibs:$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace EPODE_MOE_GROUPED=1 \
         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  [ -s /opt/t18/fm/r4/tgrouped.env ] && . /opt/t18/fm/r4/tgrouped.env
  [ $PREC = fp8 ] && export EPODE_FP8=1
  PORT=8200; NAME=epode-saga-7b
  $PY $P/serve_epode.py --port-dir $P --ckpt $CK --port $PORT --max-seqs 64 --max-len 4352 --chunk 8192 > $O/$TAG/server_$PH.log 2>&1 &
  SP=$!
  for i in $(seq 1 180); do grep -q SERVER_READY $O/$TAG/server_$PH.log && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
  up=$(grep -q SERVER_READY $O/$TAG/server_$PH.log && echo 1 || echo 0)
  say "up=$up $(grep -a SERVER_READY $O/$TAG/server_$PH.log | cut -c1-120)"
  ctl() { timeout 900 $PY $P/serve_check.py $P $CK $PORT > $O/$TAG/check_$1_$PH.log 2>&1
          say "control $1 rc=$? $(grep -a -E '^SERVE_CHECK ' $O/$TAG/check_$1_$PH.log | cut -c1-200)"; }
else
  export PYTHONPATH=/opt/t18/fm/vplug2
  PORT=8100; NAME=$TAG; Q=; [ $PREC = fp8 ] && Q="--quantization fp8"
  setsid /opt/vllm-venv/bin/vllm serve $MD --served-model-name $NAME --dtype bfloat16 --max-model-len 4096 --max-num-seqs 64 \
      --gpu-memory-utilization 0.85 --no-enable-prefix-caching --seed 0 --host 127.0.0.1 --port $PORT $Q > $O/$TAG/server_$PH.log 2>&1 &
  SP=$!
  for i in $(seq 1 180); do curl -sf 127.0.0.1:$PORT/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
  up=$(curl -sf 127.0.0.1:$PORT/health > /dev/null && echo 1 || echo 0)
  say "up=$up $(grep -a -E 'Attention backend|MoE backend|quantiz|ERROR' $O/$TAG/server_$PH.log | tail -3 | cut -c1-160 | tr '\n' ' ')"
  ctl() { python3 - $W $PORT $NAME $PREC > $O/$TAG/check_$1_$PH.log 2>&1 <<'PYEOF'
import json, sys, urllib.request
W, port, name, prec = sys.argv[1:5]
d = json.load(open(W + '/prompts.json')); v = json.load(open(W + ('/vllm_out.json' if prec == 'bf16' else '/vllm_out_fp8.json')))
same = 0
for i in range(8):     # served greedy (one request at a time) vs the offline batched run of the same engine
    req = urllib.request.Request('http://127.0.0.1:%s/v1/completions' % port, data=json.dumps({'model': name, 'prompt': d['prompts'][i],
          'max_tokens': d['new'][i], 'temperature': 0, 'ignore_eos': True, 'return_token_ids': True}).encode(), headers={'Content-Type': 'application/json'})
    g = json.load(urllib.request.urlopen(req))['choices'][0].get('token_ids')
    same += g == v[i]['gen']
print('VLLM_SERVED_CONTROL identical to offline %d / 8' % same)
PYEOF
          say "control $1 $(tail -1 $O/$TAG/check_$1_$PH.log | cut -c1-200)"; }
fi
if [ $up = 1 ]; then
  ctl before
  if [ $PH = main ] || [ $PH = quality ]; then
    for spec in gsm8k_cot:8 humaneval:0; do t=${spec%:*}; k=${spec#*:}
      timeout 3600 /opt/vllm-venv/bin/python -m lm_eval --model local-completions --model_args \
        model=$NAME,base_url=http://127.0.0.1:$PORT/v1/completions,tokenizer=/opt/t18/fm/tok_epode_bos,tokenized_requests=True,add_bos_token=True,num_concurrent=32,max_retries=3,max_length=4096 \
        --tasks $t --num_fewshot $k --batch_size 1 --seed 1234 --confirm_run_unsafe_code --log_samples --output_path $O/$TAG/q_$t > $O/$TAG/q_$t.log 2>&1
      say "quality $t rc=$? $(python3 -c "
import glob, json
f = sorted(glob.glob('$O/$TAG/q_$t/**/results_*.json', recursive=True))[-1]
r = json.load(open(f))['results']['$t']
print(json.dumps({k: round(v, 4) for k, v in r.items() if isinstance(v, float)}))" 2>&1 | tail -1)"
    done
    if [ $PH = main ]; then
      REPEAT=5 GOODPUT="ttft:500 tpot:20" bash $P/fm_serve_bench.sh $TAG $PORT $NAME /opt/t18/fm/tok_epode > $O/$TAG/bench.log 2>&1
      say "matrix done: $(grep -c ' rc=0 ' $O/$TAG/bench.log) runs rc=0, $(grep -c ' rc=[1-9]' $O/$TAG/bench.log) failed"
    fi
  else
    bash $P/fm_serve_grid.sh $TAG $PORT $NAME /opt/t18/fm/tok_epode > $O/$TAG/grid.log 2>&1
    say "grid done: $(grep -c ' rc=0 ' $O/$TAG/grid.log) runs rc=0, $(grep -c ' rc=[1-9]' $O/$TAG/grid.log) failed"
  fi
  ctl after
fi
if [ $ENG = ours ]; then
  kill $SP; for i in $(seq 1 15); do kill -0 $SP 2>/dev/null || break; sleep 2; done; kill -9 $SP 2>/dev/null; sleep 2
  say "server stopped; alive: $(kill -0 $SP 2>/dev/null && echo yes || echo no)"
else
  desc() { for c in $(ps -o pid= --ppid $1 2>/dev/null); do echo $c; desc $c; done; }
  ALL="$SP $(desc $SP)"
  kill -TERM -- -$SP 2>/dev/null; kill -TERM $ALL 2>/dev/null
  for i in $(seq 1 30); do alive=$(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done); [ -z "$alive" ] && break; sleep 2; done
  kill -9 -- -$SP 2>/dev/null; kill -9 $ALL 2>/dev/null; sleep 3
  for i in $(seq 1 20); do pgrep -f VLLM::EngineCore > /dev/null || break; sleep 3; done
  say "vllm stopped; left of ours: $(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done | tr '\n' ' ') EngineCore: $(pgrep -f VLLM::EngineCore | tr '\n' ' ')"
fi
