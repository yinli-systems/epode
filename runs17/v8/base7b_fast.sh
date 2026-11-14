#!/bin/bash
# Eval pod, public baselines in priority order: the same-class MoE models and Llama-2-7B
# first, then the older 7B models. Per model, holding /opt/t18/gpu.lock and only when no checkpoint of ours waits:
#   1) log-likelihood tasks with HF (fulleval_hf.py in the eval venv, as before): avg8 every item, MMLU 5-shot, MMLU-Pro 5-shot
#   2) generation tasks with vLLM (lm-eval 0.4.13 in /opt/vllm-venv: same task files, same seeds): GSM8K 8-shot CoT,
#      HumanEval, GSM8K 5-shot, GSM-Symbolic main / P1 / P2 (1k / 1k / 500), GSM-Plus testmini (2,093)
#   3) speed (bench_speed.py, HF) when /opt/t18/speed has no result for the model
# A BOS token is prepended only for tokenizers that add one by default (Llama 1/2), as in fulleval_hf.py.
# Results /opt/t18/base7b/<tag>/{avg8,mmlu,pro}/ and <tag>/vllm/; one row per model in /opt/t18/base7b/summary_fast.jsonl.
# usage: base7b_fast.sh <models.txt>
LIST=$1; R=/opt/keyframe-v12-20261106; O=/opt/t18/base7b; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; VPY=/opt/vllm-venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GEN="gsm8k_cot,humaneval,gsm8k,gsm_symbolic_1k,gsm_symbolic_p1_1k,gsm_symbolic_p2_1k,gsm_plus_nct"
say() { echo "$(date -u +%T) FAST $*"; }
pending() { for s in $(seq 27000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while pending; do sleep 60; done; ( flock 9; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done; "$@" ) 9> /opt/t18/gpu.lock; }
hfpart() {
  q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; $PY /opt/t18/fulleval_hf.py --model $m --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 20; }
  q avg8 0.30 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
  q mmlu 0.30 mmlu:5:16
  q pro 0.30 leaderboard_mmlu_pro:5:16
  wait
}
vpart() {
  ls $o/vllm/*/results_*.json > /dev/null 2>&1 && return
  bos=$($PY -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('$m'); print(bool(getattr(t, 'add_bos_token', False)) and t.bos_token_id is not None)" 2>/dev/null | tail -1)
  $VPY -m lm_eval --model vllm --model_args "pretrained=$m,dtype=bfloat16,gpu_memory_utilization=0.85,seed=1234,add_bos_token=${bos:-False}" \
       --tasks $GEN --include_path $R/evals17/tasks --batch_size auto --seed 1234,1234,1234,1234 --confirm_run_unsafe_code \
       --log_samples --output_path $o/vllm > $o/vllm.log 2>&1 < /dev/null
}
spart() { [ -s /opt/t18/speed/$t.json ] || $PY /opt/t18/bench_speed.py --model $m --out /opt/t18/speed/$t.json > /opt/t18/speed/$t.log 2>&1; }
row() { python3 - $o $m /opt/t18/speed/$t.json <<'PY' >> $O/summary_fast.jsonl
import glob, json, os, sys
o, m, sp = sys.argv[1:4]; r = {}
for k in ('avg8', 'mmlu', 'pro'):
    p = f'{o}/{k}/summary.json'
    if os.path.exists(p): [r.update(v) for v in json.load(open(p)).values()]
for p in sorted(glob.glob(f'{o}/vllm/*/results_*.json'))[-1:]: r.update(json.load(open(p))['results'])
pick = lambda t: r[t].get('acc_norm,none', r[t].get('acc,none')) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
row = dict(model=m, engine='hf log-likelihood + vllm generation')
row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
for t, key, name in (('mmlu', 'acc,none', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'acc,none', 'mmlu_pro_5shot'),
                     ('gsm8k_cot', 'exact_match,strict-match', 'gsm8k_8shot_cot'), ('humaneval', 'pass@1,create_test', 'humaneval'),
                     ('gsm8k', 'exact_match,strict-match', 'gsm8k_5shot'), ('gsm_symbolic_1k', 'exact_match,strict-match', 'gsm_symbolic'),
                     ('gsm_symbolic_p1_1k', 'exact_match,strict-match', 'gsm_symbolic_p1'), ('gsm_symbolic_p2_1k', 'exact_match,strict-match', 'gsm_symbolic_p2'),
                     ('gsm_plus_nct', 'exact_match,strict-match', 'gsm_plus')):
    if t in r and key in r[t]: row[name] = round(100 * r[t][key], 2)
if 'gsm8k_5shot' in row:
    for n in ('gsm_symbolic', 'gsm_symbolic_p1', 'gsm_symbolic_p2', 'gsm_plus'):
        if n in row: row['drop_' + n] = round(row['gsm8k_5shot'] - row[n], 2)
if os.path.exists(sp): row['speed'] = {k: v for k, v in json.load(open(sp)).items() if k.endswith(('tok_s', '_gb'))}
print(json.dumps(row))
PY
}
say "start: $(grep -vc '^#' $LIST) models"
for m in $(grep -v '^#' $LIST | awk 'NF {print $1}'); do
  t=${m//\//__}; o=$O/$t; mkdir -p $o
  grep -q "\"model\": \"$m\"" $O/summary_fast.jsonl 2>/dev/null && continue
  t0=$(date +%s)
  gpu hfpart; say "$m log-likelihood part done ($(( ($(date +%s) - t0) / 60 )) min)"
  gpu vpart; say "$m vLLM generation part done rc=$? ($(( ($(date +%s) - t0) / 60 )) min) $(grep -a 'Error\|Traceback' $o/vllm.log | tail -1 | cut -c1-150)"
  gpu spart
  row; say "$m done: $(tail -1 $O/summary_fast.jsonl | cut -c1-400)"
done
say "BASE7B_FAST_DONE"
