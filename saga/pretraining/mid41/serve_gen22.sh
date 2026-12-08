#!/bin/bash
# Long generation tasks through our serving engine (hf/serve_epode.py: Triton decoder, continuous batching, 64 slots,
# chunked + mixed prefill) with lm-eval 0.4.13 local-completions as the client (2026-11-22, eval pod mr5zc5iw0zm8ql).
# Prompts go as token ids from /opt/ev/tok_nobos (our tokenizer, no BOS = the convention of every lm-eval row), greedy,
# lm-eval's own stop strings and max_gen_toks (256), so only the decoding engine differs from fulleval7b.py (HFLM generate,
# which needs ~1 h for MATH and ~5 h for BBH on this GPU).
# usage: serve_gen22.sh <name> <ckpt> <task:shots> ...   -> /opt/ev41/full/<name>/served/<task>/ , one line per task in
#        /opt/ev41/full/<name>/served.jsonl  ({"task", "metric", "value"})
N=$1; CK=$2; shift 2; O=/opt/ev41/full/$N/served; mkdir -p $O; R=/opt/keyframe-v12-20261106; PORT=8211
PY=/opt/ev/venv/bin/python
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%T) SERVE22 $N $*" >> /opt/ev41/run.log; }
cd $R
PYTHONPATH=/opt/t18/mathlibs:$R:/opt/ev1120/ev1120_bundle/kfv3:/opt/ev1120/ev1120_bundle/ace EPODE_MOE_GROUPED=1 \
  $PY /opt/ev/fused/serve_epode.py --port-dir /opt/ev/fused --ckpt $CK --port $PORT --max-seqs 64 --max-len 4352 --chunk 8192 > $O/server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -sf 127.0.0.1:$PORT/health > /dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
curl -sf 127.0.0.1:$PORT/health > /dev/null || { say "SERVER_DOWN (see $O/server.log)"; kill $SP 2>/dev/null; exit 1; }
say "server up (pid $SP)"
client() { t=${1%%:*}; s=${1##*:}; c=$2
  PYTHONPATH=/opt/t18/mathlibs:$R $PY -m lm_eval --model local-completions --model_args \
    model=epode,base_url=http://127.0.0.1:$PORT/v1/completions,tokenizer=/opt/ev/tok_nobos,tokenized_requests=True,add_bos_token=False,num_concurrent=$c,max_retries=3,max_length=4096 \
    --tasks $t --num_fewshot $s --include_path $R/evals17/tasks --batch_size 1 --output_path $O/$t --log_samples > $O/$t.log 2>&1 < /dev/null
  python3 - $O/$t $t >> /opt/ev41/full/$N/served.jsonl <<'PYR'
import glob, json, sys
d, t = sys.argv[1:3]
f = sorted(glob.glob(f'{d}/**/results_*.json', recursive=True))
if not f: print(json.dumps({'task': t, 'error': 'no results'})); sys.exit()
r = json.load(open(f[-1]))['results']
row = r.get(t) or next(iter(r.values()))
for k, v in row.items():
    if isinstance(v, (int, float)) and 'stderr' not in k and k not in ('alias', 'sample_len'):
        print(json.dumps({'task': t, 'metric': k, 'value': round(100 * v, 2)}))
PYR
  say "$t: $(grep "\"$t\"" /opt/ev41/full/$N/served.jsonl | tr "\n" " " | cut -c1-300)"; }
if [ "${CONTROL:-0}" = 1 ]; then client gsm8k_cot:8 64; fi            # positive control vs the model's HFLM GSM8K
n=$#; c=$(( 64 / (n > 0 ? n : 1) )); [ $c -lt 16 ] && c=16
for ts in "$@"; do client $ts $c & done; wait
kill $SP 2>/dev/null; wait $SP 2>/dev/null; say "SERVED_DONE"
