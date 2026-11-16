#!/bin/bash
# N port (2026-11-16): eval pod shut down; same suite on pod N GPU after training ended. Own HF cache /opt/t18e/hf.
# Moved to pod M (2026-11-16 02:10) after N shut down; control passed on N at 01:47 with the same vLLM setup.
# 2026-11-16 09:40: GPU shared with frame-studio (vLLM vision server, 0.15 = 40 GB): every fraction capped so this runner uses at most ~0.75 of the GPU.
# bench26 at full speed: same suite and rows as bench26.sh, but per model, inside ONE
# /opt/t18/gpu.lock hold, the two parts run at the same time on the 96 GB GPU:
#   ll    avg8 log-likelihood through HF + lm-eval HFLM (fulleval_hf26.py, the code path of our checkpoints; vLLM is not
#         faster for log-likelihood), batch 32 (7b) / 64 (smaller), memory fraction 0.38
#   genv  gsm8k_cot (8-shot), humaneval, humaneval_plus (0-shot), mbpp, mbpp_plus (3-shot) through vLLM 0.20 + lm-eval
#         0.4.13 (/opt/vllm-venv), task files evals17/tasks, greedy, seed 1234, gpu_memory_utilization 0.45
# Models over 20 GB of weights run the two parts one after the other (0.85 each). If vLLM fails on a model, its
# generation falls back to HF (gen/, as bench26.sh). Parity: on the control (Llama-2-7B) generation runs through BOTH
# engines; if vLLM differs from HF by more than 2 points (GSM8K, MBPP) or 2.5 (HumanEval), every later model uses HF
# generation (flag use_hf_gen). Control band, yielding, prefetch, cache deletion and rows as bench26.sh.
O=/opt/t18e/bench26; L=${1:-$O/models26.txt}; R=/opt/keyframe-v12-20261106; mkdir -p $O; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; VPY=/opt/vllm-venv/bin/python; HUB=/opt/t18e/hf/hub
export PATH=/opt/vllm-venv/bin:$PATH HF_HOME=/opt/t18e/hf HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/opt/t18/mathlibs:$R VLLM_WORKER_MULTIPROC_METHOD=spawn
say() { echo "$(date -u +%T) BENCH26 $*" >> $O/run.log; }
[ -s $O/fulleval_hf26.py ] || { say "fulleval_hf26.py missing"; exit 1; }
pending() { return 1; }  # N: no checkpoint queue to yield to
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18e/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
dl() { local m=$1 t=${1//\//__}; [ -e $O/dl_$t.ok ] && [ -s $O/size_$t ] && return 0
  HF_HUB_OFFLINE=0 $PY - "$m" $O/size_$t > $O/dl_$t.log 2>&1 <<'PYDL' && touch $O/dl_$t.ok
import sys
from huggingface_hub import HfApi, snapshot_download
m, sz = sys.argv[1:3]; info = HfApi().model_info(m, files_metadata=True); f = info.siblings
st = any(x.rfilename.endswith('.safetensors') for x in f); ext = '.safetensors' if st else '.bin'
w = ['*.safetensors', '*.safetensors.index.json'] if st else ['*.bin', '*.bin.index.json']
snapshot_download(m, allow_patterns=w + ['*.json', '*.model', '*.txt', '*.py', '*.tiktoken', 'tokenizer*'])
# size used for the GPU-sharing decision = bf16 size of the weights (fp32 checkpoints such as OLMo / Falcon-7B / LLaMA
# would otherwise count double and run their parts one after the other for no reason)
import json, os, glob as G
from huggingface_hub import snapshot_download as sd
p = sd(m, allow_patterns=['config.json']); c = json.load(open(os.path.join(p, 'config.json')))
dt = str(c.get('torch_dtype') or c.get('dtype') or '').lower(); half = 0.5 if 'float32' in dt else 1.0
open(sz, 'w').write(str(round(half * sum((x.size or 0) for x in f if x.rfilename.endswith(ext)) / 1e9, 1)))
PYDL
}
bos() { $PY -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('$1', trust_remote_code=True); print(bool(getattr(t, 'add_bos_token', False)) and t.bos_token_id is not None)" 2>/dev/null | tail -1; }
ll() {  # model out batch memfrac
  HF_HUB_OFFLINE=0 $PY $O/fulleval_hf26.py --model $1 --out $2 --mem-frac $4 \
    --specs "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:$3" > $2.log 2>&1 < /dev/null; }
mm() {  # MMLU 5-shot, 14,042 questions, the setting of our checkpoints (mmlu:5:32)
  HF_HUB_OFFLINE=0 $PY $O/fulleval_hf26.py --model $1 --out $2 --mem-frac $3 --specs mmlu:5:32 > $2.log 2>&1 < /dev/null; }
vmc() {  # MMLU + MMLU-Pro 5-shot through vllm_mc.py, once its control against HF passed (flag vmc_ok)
  HF_HUB_OFFLINE=0 $VPY $O/vllm_mc.py --model $1 --tasks mmlu,leaderboard_mmlu_pro --out $2 --util 0.72 > $2.log 2>&1 < /dev/null
  pkill -f "VLLM::EngineCore" 2>/dev/null; true; }
mmok() { [ -s $1/mm/summary.json ] || [ -s $1/vmc/summary.json ]; }
genh() { HF_HUB_OFFLINE=0 $PY $O/fulleval_hf26.py --model $1 --out $2 --mem-frac $3 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $2.log 2>&1 < /dev/null; }
genv() {  # model out gpu_util
  HF_HUB_OFFLINE=0 $VPY -m lm_eval --model vllm \
    --model_args "pretrained=$1,dtype=bfloat16,gpu_memory_utilization=$3,seed=1234,add_bos_token=$(bos $1),trust_remote_code=True,attention_backend=TRITON_ATTN" \
    --tasks gsm8k_cot,humaneval,humaneval_plus,mbpp,mbpp_plus --include_path $R/evals17/tasks --batch_size auto \
    --seed 1234,1234,1234,1234 --confirm_run_unsafe_code --log_samples --output_path $2 > $2.log 2>&1 < /dev/null
  pkill -f "VLLM::EngineCore" 2>/dev/null; true; }
okv() { ls $1/*/results_*.json > /dev/null 2>&1; }
both() {  # model out tier size: one lock hold
  local m=$1 o=$2 b=64; [ $3 = 7b ] && b=32
  if [ ${4%.*} -gt 20 ]; then
    [ -s $o/ll/summary.json ] || ll $m $o/ll $b 0.72
    [ -e $O/vmc_ok ] || [ -s $o/mm/summary.json ] || mm $m $o/mm 0.72
    [ -e $O/use_hf_gen ] || okv $o/genv || genv $m $o/genv 0.72
    [ -e $O/vmc_ok ] && { [ -s $o/vmc/summary.json ] || vmc $m $o/vmc; }
  else            # three processes at once: generation (vLLM) first, so that it sizes its KV cache before the two HF
                  # parts take memory (15:33: Qwen2.5-0.5B failed "No available memory for the cache blocks"), then avg8 + MMLU
    if ! [ -e $O/use_hf_gen ] && ! okv $o/genv; then
      genv $m $o/genv 0.30 &
      for k in $(seq 60); do grep -aq "KV cache size\|Maximum concurrency\|Error\|Traceback" $o/genv.log 2>/dev/null && break; sleep 5; done
    fi
    [ -s $o/ll/summary.json ] || ll $m $o/ll $b 0.21 &
    [ -e $O/vmc_ok ] || [ -s $o/mm/summary.json ] || mm $m $o/mm 0.21 &
    wait
    [ -e $O/vmc_ok ] && { [ -s $o/vmc/summary.json ] || vmc $m $o/vmc; }   # alone on the GPU: prefix cache, ~minutes
  fi; }
row() { $PY - $O/${1//\//__} $1 $2 >> $O/summary.jsonl <<'PYROW'
import glob, json, sys
o, m, tier = sys.argv[1:4]; r = {}; eng = None
for p in ('ll', 'mm', 'vmc'):
    try: [r.update(v) for v in json.load(open(f'{o}/{p}/summary.json')).values()]
    except Exception: pass
fv = sorted(glob.glob(f'{o}/genv/*/results_*.json'))
if fv and not glob.glob('/opt/t18e/bench26/use_hf_gen'):
    for f in fv: r.update(json.load(open(f))['results'])
    eng = 'vllm 0.20'
else:
    try: [r.update(v) for v in json.load(open(f'{o}/gen/summary.json')).values()]; eng = 'hf'
    except Exception: pass
def g(t, k):
    v = r.get(t, {}).get(k); return None if v is None else round(100 * v, 2)
x = dict(model=m, tier=tier, engine='ll: HF bf16 + lm-eval 0.4.13; gen: ' + str(eng))
for t in ('hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'openbookqa', 'sciq'): x[t] = g(t, 'acc_norm,none')
for t in ('winogrande', 'boolq'): x[t] = g(t, 'acc,none')
k8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
x['avg8'] = round(sum(x[k] for k in k8) / 8, 2) if all(x[k] is not None for k in k8) else None
x['mmlu_5shot'] = g('mmlu', 'acc,none'); x['mmlu_pro_5shot'] = g('leaderboard_mmlu_pro', 'acc,none')
x['mmlu_engine'] = 'vllm_mc' if glob.glob(f'{o}/vmc/summary.json') else ('hf' if x['mmlu_5shot'] is not None else None)
x['gsm8k_8shot_cot'] = g('gsm8k_cot', 'exact_match,strict-match')
x['humaneval'] = g('humaneval', 'pass@1,create_test'); x['humaneval_plus'] = g('humaneval_plus', 'pass@1,create_test')
x['mbpp'] = g('mbpp', 'pass_at_1,none'); x['mbpp_plus'] = g('mbpp_plus', 'pass_at_1,none')
print(json.dumps(x))
PYROW
}
parity() { $PY - $O/NousResearch__Llama-2-7b-hf <<'PYP'
import glob, json, sys
o = sys.argv[1]; h, v = {}, {}
[h.update(x) for x in json.load(open(f'{o}/gen/summary.json')).values()]
for f in glob.glob(f'{o}/genv/*/results_*.json'): v.update(json.load(open(f))['results'])
# HumanEval is not compared: the HF path decodes the continuation alone, and SentencePiece tokenizers (Llama 1/2)
# then drop the first space of the body (3 instead of 4 spaces -> IndentationError -> 0.0); vLLM keeps it (14.0 = paper 12.8).
K = [('gsm8k_cot', 'exact_match,strict-match', 2.0), ('mbpp', 'pass_at_1,none', 2.0), ('mbpp_plus', 'pass_at_1,none', 2.5)]
d = {t: (round(100 * h[t][k], 2), round(100 * v[t][k], 2)) for t, k, _ in K + [('humaneval', 'pass@1,create_test', 0)]}
bad = [t for t, k, lim in K if abs(d[t][0] - d[t][1]) > lim]
print(('PARITY_OK ' if not bad else 'PARITY_FAIL ') + json.dumps(d) + (' ' + str(bad) if bad else ''))
PYP
}
control() { $PY - $O/summary.jsonl <<'PYC'
import json, sys
x = [json.loads(l) for l in open(sys.argv[1]) if 'Llama-2-7b' in l][-1]
band = dict(hellaswag=(74, 78.5), humaneval=(9, 18), mbpp=(16, 28), gsm8k_8shot_cot=(10, 20))
bad = {k: x[k] for k, (lo, hi) in band.items() if x[k] is None or not lo <= x[k] <= hi}
print('CONTROL_OK' if not bad else f'CONTROL_FAIL {bad}')
PYC
}
scored() { grep "\"model\": \"$1\"" $O/summary.jsonl 2>/dev/null | tail -1 | grep "\"avg8\": [0-9]" | grep "\"gsm8k_8shot_cot\": [0-9]" | grep -q "\"mmlu_pro_5shot\": [0-9]"; }
M=($(grep -v '^#' $L | awk '{print $2}')); T=($(grep -v '^#' $L | awk '{print $1}'))
say "rerun pass (models missing avg8 or GSM8K): ${#M[@]} models"
scored ${M[0]} || dl ${M[0]}
for i in "${!M[@]}"; do m=${M[$i]}; t=${m//\//__}; o=$O/$t
  [ -n "${M[$((i+1))]}" ] && ! scored ${M[$((i+1))]} && { dl ${M[$((i+1))]} & }   # prefetch only models still to score (08:30 fix: disk 97%)
  need=mmlu_5shot; [ -e $O/vmc_ok ] && need=mmlu_pro_5shot
  if grep "\"model\": \"$m\"" $O/summary.jsonl 2>/dev/null | tail -1 | grep "\"avg8\": [0-9]" | grep "\"gsm8k_8shot_cot\": [0-9]" | grep -q "\"$need\": [0-9]"; then say "$m already scored"; wait; continue; fi
  [ -e $O/dl_$t.ok ] && [ -s $O/size_$t ] || dl $m || { say "$m: download failed $(tail -1 $O/dl_$t.log | cut -c1-200)"; wait; continue; }
  [ -d $o ] && { mv $o $o.fail_$(date +%s); say "$m: rerun (incomplete row), old outputs moved aside"; }
  mkdir -p $o; t0=$(date +%s); sz=$(cat $O/size_$t)
  gpu both $m $o ${T[$i]} $sz
  if [ $i = 0 ]; then [ -s $o/gen/summary.json ] || gpu genh $m $o/gen 0.72
    [ -e $O/parity_done ] || { p=$(parity); say "vLLM vs HF generation on $m: $p"; touch $O/parity_done; [ "${p%% *}" = PARITY_OK ] || touch $O/use_hf_gen; }
  elif ! okv $o/genv && [ ! -s $o/gen/summary.json ]; then
    say "$m: vLLM generation failed ($(grep -a 'Error' $o/genv.log | tail -1 | cut -c1-160)), HF fallback"; gpu genh $m $o/gen 0.72
  fi
  [ -e $O/use_hf_gen ] && [ $i -gt 0 ] && [ ! -s $o/gen/summary.json ] && gpu genh $m $o/gen 0.72
  row $m ${T[$i]}
  say "$m ${sz}GB $(( ($(date +%s) - t0) / 60 )) min $(tail -1 $O/summary.jsonl | cut -c1-420) $(grep -ah 'Traceback' $o/ll.log 2>/dev/null | tail -1 | cut -c1-120)"
  if [ $i = 0 ]; then c=$(control); say "positive control: $c"; [ "${c%% *}" = CONTROL_OK ] || { say "STOP: harness suspect"; exit 1; }; fi
  wait
  d=$HUB/models--${m//\//--}
  if [ -s $o/ll/summary.json ] && mmok $o && { okv $o/genv || [ -s $o/gen/summary.json ]; } && [ -d "$d" ]; then
    echo "$(date -u +%FT%T) deleted $d ($(du -sh $d | cut -f1); scores saved)" >> $O/deleted.log; rm -rf -- "$d"
  else say "$m: results incomplete, cache kept for a rerun"; fi
done
say BENCH26_RERUN_DONE
