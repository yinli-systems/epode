#!/bin/bash
# Eval pod (2026-11-14): Saga 7B (soup6) in vLLM 0.20 through the out-of-tree plugin tools/vllm_epode/epode_vllm.py
# (PYTHONPATH plugin dir, no change to /opt/vllm-venv). 1) parity with the HF port (parity_vllm.py: teacher-forced argmax,
# log-probs, greedy generations, with its self-control); 2) only if parity passes: vllm serve with the settings of
# fm_job7_vllm.sh (bf16, max 64 sequences, max-model-len 4096, gpu-memory-utilization 0.85, no prefix cache, CUDA graphs,
# chunked prefill) and the serving matrix of fm_serve_bench.sh, 3 repeats + goodput as fm_job13_repeat.sh.
# usage: fm_job14_vllm_saga.sh   (run through lockrun_v3.sh)
W=/opt/t18/fm/vsaga; MD=/opt/t18/fm/saga_hf; P=/opt/t18/fm/port7; O=/opt/t18/fm/serve; TAG=vllm_saga_rep
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=/opt/t18/fm/vplug
say() { echo "$(date -u +%T) FM14 $*"; }
EV=/opt/omni-tide-20261102/.venv/bin/python
cd $W
[ -s prompts.json ] || PYTHONPATH= $EV parity_vllm.py prompts $W 2>&1 | grep -a -E "PROMPTS|Error" | tail -3
setsid timeout 1200 /opt/vllm-venv/bin/python parity_vllm.py vllm $W $MD > $W/vllm_parity.log 2>&1 &
OP=$!; wait $OP; orc=$?; kill -9 -- -$OP 2>/dev/null           # own group: no EngineCore of the offline run outlives it
say "vllm offline rc=$orc $(grep -a -E 'VLLM_DONE|Error|error:' $W/vllm_parity.log | tail -3 | cut -c1-300 | tr '\n' ' ')"
for i in $(seq 1 20); do pgrep -f VLLM::EngineCore > /dev/null || break; sleep 3; done
[ -s $W/vllm_out.json ] && PYTHONPATH=/opt/t18/mathlibs:$P:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace $EV parity_vllm.py ref $W /opt/t18/xw23/soup6_21500_26000.f16.pt $P > $W/ref_parity.log 2>&1
say "ref rc=$? $(grep -a -E 'PARITY_|Error' $W/ref_parity.log | cut -c1-600 | tr '\n' ' ')"
ok=$(python3 -c "
import json; r = json.load(open('$W/parity.json'))['vllm_vs_hf']
print(int(r['argmax_agree'] >= 0.985 and r['argmax_agree_past_1024'] >= 0.985 and abs(r['nll_a'] - r['nll_b']) < 0.01))" 2>/dev/null)
say "parity gate ok=$ok"
[ "$ok" = 1 ] || exit 0
setsid /opt/vllm-venv/bin/vllm serve $MD --served-model-name $TAG --dtype bfloat16 --max-model-len 4096 --max-num-seqs 64 \
    --gpu-memory-utilization 0.85 --no-enable-prefix-caching --seed 0 --host 127.0.0.1 --port 8100 > $O/${TAG}_server.log 2>&1 &
SP=$!
for i in $(seq 1 180); do curl -sf 127.0.0.1:8100/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
say "vllm saga up=$(curl -sf 127.0.0.1:8100/health > /dev/null && echo 1 || echo 0) $(grep -a -E 'Attention backend|Using .* backend|ERROR' $O/${TAG}_server.log | tail -3 | cut -c1-160 | tr '\n' ' ')"
if curl -sf 127.0.0.1:8100/health > /dev/null; then
  # served greedy output = offline output (prompt 0, token ids in, 64 tokens)
  python3 -c "
import json, urllib.request
d = json.load(open('$W/prompts.json')); v = json.load(open('$W/vllm_out.json'))
req = urllib.request.Request('http://127.0.0.1:8100/v1/completions', data=json.dumps({'model': '$TAG', 'prompt': d['prompts'][0],
      'max_tokens': 64, 'temperature': 0, 'ignore_eos': True, 'return_token_ids': True}).encode(), headers={'Content-Type': 'application/json'})
r = json.load(urllib.request.urlopen(req)); g = r['choices'][0].get('token_ids')
print('SERVED_EQUALS_OFFLINE', g == v[0]['gen'], (g or [])[:8], v[0]['gen'][:8])" 2>&1 | tail -1 | sed "s/^/$(date -u +%T) FM14 /"
  REPEAT=3 GOODPUT="ttft:500 tpot:20" bash $P/fm_serve_bench.sh $TAG 8100 $TAG /opt/t18/fm/tok_epode
fi
desc() { for c in $(ps -o pid= --ppid $1 2>/dev/null); do echo $c; desc $c; done; }
ALL="$SP $(desc $SP)"
kill -TERM -- -$SP 2>/dev/null; kill -TERM $ALL 2>/dev/null
for i in $(seq 1 30); do alive=$(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done); [ -z "$alive" ] && break; sleep 2; done
kill -9 -- -$SP 2>/dev/null; kill -9 $ALL 2>/dev/null; sleep 3
for i in $(seq 1 20); do pgrep -f VLLM::EngineCore > /dev/null || break; sleep 3; done
say "vllm stopped; left of ours: $(for p in $ALL; do kill -0 $p 2>/dev/null && echo $p; done | tr '\n' ' ') EngineCore: $(pgrep -f VLLM::EngineCore | tr '\n' ' ') GPU apps: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
