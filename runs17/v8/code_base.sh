#!/bin/bash
# Eval pod, 2026-11-15: HumanEval / HumanEval+ / MBPP / MBPP+ for the public 7B base models that have no
# published code numbers (OLMo-7B, Falcon-7B, MPT-7B), same harness and settings as our model: lm-eval 0.4.13 task
# defaults (HumanEval 0-shot, MBPP 3-shot [BEGIN]/[DONE] prompt, greedy, pass@1), here through vLLM for speed.
# Positive control first: Llama-2-7B, whose paper reports HumanEval 12.8 / MBPP 20.8 (3-shot); if our run is far from
# that, the harness is suspect and the other rows are not reported.
# One GPU lock hold per model (vLLM 0.85 of the GPU), yields to pending 1000-step checkpoints. Results
# /opt/t18/codebase/<tag>/, one row per model in /opt/t18/codebase/summary.jsonl, log /opt/t18/codebase/run.log
O=/opt/t18/codebase; R=/opt/keyframe-v12-20261106; mkdir -p $O; cd $O || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; VPY=/opt/vllm-venv/bin/python
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
say() { echo "$(date -u +%T) CODEBASE $*" >> $O/run.log; }
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
run1() { m=$1; t=${m//\//__}; o=$O/$t
  ls $o/*/results_*.json > /dev/null 2>&1 && return 0
  bos=$($PY -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('$m', trust_remote_code=True); print(bool(getattr(t, 'add_bos_token', False)) and t.bos_token_id is not None)" 2>/dev/null | tail -1)
  $VPY -m lm_eval --model vllm --model_args "pretrained=$m,dtype=bfloat16,gpu_memory_utilization=0.85,seed=1234,add_bos_token=${bos:-False},trust_remote_code=True" \
       --tasks humaneval,humaneval_plus,mbpp,mbpp_plus --batch_size auto --seed 1234,1234,1234,1234 --confirm_run_unsafe_code \
       --log_samples --output_path $o > $o.log 2>&1 < /dev/null; }
row() { python3 - $O/${1//\//__} $1 <<'PY' >> $O/summary.jsonl
import glob, json, sys
o, m = sys.argv[1:3]; r = {}
for f in sorted(glob.glob(o + '/*/results_*.json')): r.update(json.load(open(f))['results'])
g = lambda t, k: round(100 * r[t][k], 2) if t in r and k in r[t] else None
print(json.dumps(dict(model=m, engine='vllm 0.20 + lm-eval 0.4.13', humaneval=g('humaneval', 'pass@1,create_test'),
      humaneval_plus=g('humaneval_plus', 'pass@1,create_test'), mbpp=g('mbpp', 'pass_at_1,none'), mbpp_plus=g('mbpp_plus', 'pass_at_1,none'))))
PY
}
for m in NousResearch/Llama-2-7b-hf allenai/OLMo-7B-hf tiiuae/falcon-7b anas-awadalla/mpt-7b; do
  grep -q "\"model\": \"$m\"" $O/summary.jsonl 2>/dev/null && continue
  t0=$(date +%s); gpu run1 $m; rc=$?
  row $m; say "$m rc=$rc $(( ($(date +%s) - t0) / 60 )) min $(tail -1 $O/summary.jsonl) $(grep -a 'Error\|Traceback' $O/${m//\//__}.log | tail -1 | cut -c1-160)"
done
say CODEBASE_DONE
