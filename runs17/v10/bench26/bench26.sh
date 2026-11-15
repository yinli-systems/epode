#!/bin/bash
# Eval pod, 2026-11-15: public base models of the 1B and 7B classes (dense and MoE, 2023 to 2025) scored with exactly the
# suite of our checkpoints, through the same lm-eval 0.4.13 HFLM path (fulleval_hf.py, task files evals17/tasks, seeds 1234):
#   ll    avg8 = hellaswag, arc_challenge, arc_easy, piqa, winogrande, boolq, openbookqa, sciq, 0-shot, batch 16
#         (acc_norm except winogrande / boolq acc, as avg8 of our checkpoints)
#   gen   gsm8k_cot 8-shot (strict match), humaneval and humaneval_plus 0-shot, mbpp and mbpp_plus 3-shot, greedy pass@1
# Positive control first: Llama-2-7B (paper: HumanEval 12.8, MBPP 20.8, GSM8K 14.6; HellaSwag acc_norm ~76); outside the
# band the run stops (CONTROL_FAIL) and nothing is reported. BOS only when the model's tokenizer adds one by default.
# GPU: one /opt/t18/gpu.lock hold per part, yielding to any published decay checkpoint (36,000-39,000) not yet scored.
# Disk: the next model downloads while the current one scores; each model's HF cache is deleted after its row is written
#. Rows: /opt/t18/bench26/summary.jsonl, log /opt/t18/bench26/run.log. usage: bench26.sh models26.txt
O=/opt/t18/bench26; L=${1:-$O/models26.txt}; R=/opt/keyframe-v12-20261106; mkdir -p $O; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; HUB=/opt/hf17/hub
export HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/opt/t18/mathlibs:$R
say() { echo "$(date -u +%T) BENCH26 $*" >> $O/run.log; }
# fulleval_hf.py with trust_remote_code (InternLM2.5, MPT); everything else unchanged
sed -e 's/AutoTokenizer.from_pretrained(a.model)/AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)/' \
    -e 's/AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)/AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True)/' \
    /opt/t18/fulleval_hf.py > $O/fulleval_hf26.py
[ $(grep -c trust_remote_code=True $O/fulleval_hf26.py) = 2 ] || { say "could not patch fulleval_hf.py"; exit 1; }
pending() { local s; for s in 36000 37000 38000 39000; do
  [ -e /workspace/kf_eval28/avg8q/avg_$s.f16.pt.md5 ] && ! grep -q "\"step\": $s," /opt/t18/avg8q/summary.jsonl 2>/dev/null && return 0; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
dl() { local m=$1 t=${1//\//__}; [ -e $O/dl_$t.ok ] && return 0
  HF_HUB_OFFLINE=0 $PY - "$m" > $O/dl_$t.log 2>&1 <<'PYDL' && touch $O/dl_$t.ok
import sys
from huggingface_hub import HfApi, snapshot_download
m = sys.argv[1]; f = [s.rfilename for s in HfApi().model_info(m).siblings]
w = ['*.safetensors', '*.safetensors.index.json'] if any(x.endswith('.safetensors') for x in f) else ['*.bin', '*.bin.index.json']
snapshot_download(m, allow_patterns=w + ['*.json', '*.model', '*.txt', '*.py', '*.tiktoken', 'tokenizer*'])
PYDL
}
ev() { HF_HUB_OFFLINE=0 $PY $O/fulleval_hf26.py --model $1 --out $2 --mem-frac 0.85 --specs "${@:3}" > $2.log 2>&1 < /dev/null; }
row() { $PY - $O/${1//\//__} $1 $2 >> $O/summary.jsonl <<'PYROW'
import json, sys
o, m, tier = sys.argv[1:4]; r = {}
for p in ('ll', 'gen'):
    try: [r.update(v) for v in json.load(open(f'{o}/{p}/summary.json')).values()]
    except Exception: pass
def g(t, k):
    v = r.get(t, {}).get(k); return None if v is None else round(100 * v, 2)
x = dict(model=m, tier=tier, engine='HF bf16 + lm-eval 0.4.13 (fulleval_hf)')
for t in ('hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'openbookqa', 'sciq'): x[t] = g(t, 'acc_norm,none')
for t in ('winogrande', 'boolq'): x[t] = g(t, 'acc,none')
k8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
x['avg8'] = round(sum(x[k] for k in k8) / 8, 2) if all(x[k] is not None for k in k8) else None
x['gsm8k_8shot_cot'] = g('gsm8k_cot', 'exact_match,strict-match')
x['humaneval'] = g('humaneval', 'pass@1,create_test'); x['humaneval_plus'] = g('humaneval_plus', 'pass@1,create_test')
x['mbpp'] = g('mbpp', 'pass_at_1,none'); x['mbpp_plus'] = g('mbpp_plus', 'pass_at_1,none')
print(json.dumps(x))
PYROW
}
control() { $PY - $O/summary.jsonl <<'PYC'
import json, sys
x = [json.loads(l) for l in open(sys.argv[1]) if 'Llama-2-7b' in l][-1]
band = dict(hellaswag=(74, 78.5), humaneval=(9, 18), mbpp=(16, 28), gsm8k_8shot_cot=(10, 20))
bad = {k: x[k] for k, (lo, hi) in band.items() if x[k] is None or not lo <= x[k] <= hi}
print('CONTROL_OK' if not bad else f'CONTROL_FAIL {bad}')
PYC
}
M=($(grep -v '^#' $L | awk '{print $2}')); T=($(grep -v '^#' $L | awk '{print $1}'))
say "start: ${#M[@]} models"
dl ${M[0]}
for i in "${!M[@]}"; do m=${M[$i]}; t=${m//\//__}; o=$O/$t
  [ -n "${M[$((i+1))]}" ] && { dl ${M[$((i+1))]} & }                 # prefetch the next model (network only)
  if grep "\"model\": \"$m\"" $O/summary.jsonl 2>/dev/null | grep -q "\"avg8\": [0-9]"; then say "$m already scored"; wait; continue; fi
  [ -e $O/dl_$t.ok ] || dl $m || { say "$m: download failed $(tail -1 $O/dl_$t.log | cut -c1-200)"; wait; continue; }
  mkdir -p $o; t0=$(date +%s)
  [ -s $o/ll/summary.json ] || gpu ev $m $o/ll "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
  [ -s $o/gen/summary.json ] || gpu ev $m $o/gen gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32
  row $m ${T[$i]}
  say "$m $(( ($(date +%s) - t0) / 60 )) min $(tail -1 $O/summary.jsonl | cut -c1-400) $(grep -ah 'Error\|Traceback' $o/ll.log $o/gen.log 2>/dev/null | tail -1 | cut -c1-200)"
  if [ $i = 0 ]; then c=$(control); say "positive control: $c"; [ "${c%% *}" = CONTROL_OK ] || { say "STOP: harness suspect"; exit 1; }; fi
  wait
  d=$HUB/models--${m//\//--}
  if [ -s $o/ll/summary.json ] && [ -s $o/gen/summary.json ] && [ -d "$d" ]; then
    echo "$(date -u +%FT%T) deleted $d ($(du -sh $d | cut -f1); scores saved)" >> $O/deleted.log; rm -rf -- "$d"
  else say "$m: results incomplete, cache kept for a rerun"; fi
done
say BENCH26_DONE
