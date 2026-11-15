#!/bin/bash
# Eval pod, 2026-11-15: COPA (0-shot, 100 validation questions, lm-eval 0.4.13 task "copa", acc) for our averages v_b
# and v_a (fulleval7b, as every other score of ours) and for the public 7B models on this pod through vLLM, so the radar
# can add a COPA axis. The published numbers (OLMo paper, table 3) are the reference; our own runs of the same public
# models check that our harness reproduces them. One GPU lock hold per model; yields to pending 1000-step checkpoints.
# Results /opt/t18/copa/, rows in /opt/t18/copa/summary.jsonl, log /opt/t18/copa/run.log
O=/opt/t18/copa; R=/opt/keyframe-v12-20261106; mkdir -p $O; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; VPY=/opt/vllm-venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
say() { echo "$(date -u +%T) COPA $*" >> $O/run.log; }
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
acc() { python3 -c "
import glob, json, sys
r = {}
for f in glob.glob('$1/**/*.json', recursive=True):
    try: d = json.load(open(f))
    except Exception: continue
    r.update(d.get('results', {}))
c = r.get('copa', {}); print(json.dumps(dict(model='$2', copa=round(100 * c['acc,none'], 2) if 'acc,none' in c else None, n=c.get('sample_len'))))"; }
for n in v_b v_a; do grep -q "\"model\": \"$n\"" $O/summary.jsonl 2>/dev/null && continue
  gpu $PY runs17/fulleval7b.py --ckpt /opt/t18/soup2728/$n.f16.pt --out $O/$n --mem-frac 0.5 --specs copa:0:16 > $O/$n.log 2>&1
  acc $O/$n $n >> $O/summary.jsonl; say "$n rc=$? $(tail -1 $O/summary.jsonl)"; done
for m in NousResearch/Llama-2-7b-hf huggyllama/llama-7b allenai/OLMo-7B-hf tiiuae/falcon-7b anas-awadalla/mpt-7b; do
  grep -q "\"model\": \"$m\"" $O/summary.jsonl 2>/dev/null && continue; t=${m//\//__}
  bos=$($PY -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('$m', trust_remote_code=True); print(bool(getattr(t, 'add_bos_token', False)) and t.bos_token_id is not None)" 2>/dev/null | tail -1)
  gpu $VPY -m lm_eval --model vllm --model_args "pretrained=$m,dtype=bfloat16,gpu_memory_utilization=0.85,seed=1234,add_bos_token=${bos:-False},trust_remote_code=True" \
      --tasks copa --num_fewshot 0 --batch_size auto --seed 1234,1234,1234,1234 --output_path $O/$t > $O/$t.log 2>&1 < /dev/null
  acc $O/$t $m >> $O/summary.jsonl; say "$m rc=$? $(tail -1 $O/summary.jsonl)"; done
say COPA_DONE
