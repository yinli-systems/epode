#!/bin/bash
# Eval pod, public baselines in priority order: the same-class MoE models and Llama-2-7B
# first, then the older 7B models. Per model, holding /opt/t18/gpu.lock and only when no checkpoint of ours waits:
#   v2 (13:35): everything through vLLM (lm-eval in /opt/vllm-venv, same task files, same seeds); HF log-likelihood took
#   ~2 h per dense 7B. Positive control: Falcon-7B avg8 from the HF run (base7b/tiiuae__falcon-7b/avg8) vs vLLM.
#   call 1 (task default shots): avg8 tasks (0-shot, every item), leaderboard_mmlu_pro (5-shot), GSM8K 8-shot CoT, HumanEval,
#          GSM8K 5-shot, GSM-Symbolic main / P1 / P2 (1k / 1k / 500), GSM-Plus testmini (2,093)
#   call 2: MMLU 5-shot
#   v4 (14:20): models.txt column 2 = full | quarter. quarter (older dense 7B): MMLU-Pro on leaderboard_mmlu_pro_q4
#   (every 4th question, same exemplars) and MMLU with --limit 0.25 (first quarter of every subject); MMLU-Pro and MMLU
#   run in their own calls (vllm_pro, vllm_mmlu); full MMLU-Pro costs about 3 GPU hours per dense 7B model.
#   v3 (14:05): call 3 = held-out math at 768 generated tokens (gsm8k_768, GSM-Symbolic main / P1 / P2, GSM-Plus); call 1
#   keeps the standard 256-token GSM8K 5-shot. At 256, 35% of P2 answers were cut before "####".
#   3) speed (bench_speed.py, HF) when /opt/t18/speed has no result for the model
# A BOS token is prepended only for tokenizers that add one by default (Llama 1/2), as in fulleval_hf.py.
# Results /opt/t18/base7b/<tag>/{avg8,mmlu,pro}/ and <tag>/vllm/; one row per model in /opt/t18/base7b/summary_fast.jsonl.
# usage: base7b_fast.sh <models.txt>
LIST=$1; R=/opt/keyframe-v12-20261106; O=/opt/t18/base7b; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; VPY=/opt/vllm-venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 \
       HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GEN="hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,gsm8k_cot,humaneval,gsm8k"
H768="gsm8k_768,gsm_symbolic_1k,gsm_symbolic_p1_1k,gsm_symbolic_p2_1k,gsm_plus_nct"
say() { echo "$(date -u +%T) VLLM $*"; }
pending() { for s in $(seq 27000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() {  # our checkpoints first: check before queueing AND again once the lock is held (a waiter that queued before a
         # checkpoint was published took the GPU from it at 15:07 on 2026-11-14); if one is pending, give the lock back
  while :; do
    while pending; do sleep 60; done
    ( flock 9; pending && exit 75; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done; "$@" ) 9> /opt/t18/gpu.lock
    rc=$?; [ $rc = 75 ] || return $rc; sleep 5
  done
}
hfpart() {
  q() { k=$1; fr=$2; shift 2; [ -s $o/$k/summary.json ] && return; $PY /opt/t18/fulleval_hf.py --model $m --out $o/$k --mem-frac $fr --specs "$@" > $o/$k.log 2>&1 < /dev/null & sleep 20; }
  q avg8 0.30 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:16"
  q mmlu 0.30 mmlu:5:16
  q pro 0.30 leaderboard_mmlu_pro:5:16
  wait
}
vpart() {
  bos=$($PY -c "from transformers import AutoTokenizer as A; t = A.from_pretrained('$m'); print(bool(getattr(t, 'add_bos_token', False)) and t.bos_token_id is not None)" 2>/dev/null | tail -1)
  MA="pretrained=$m,dtype=bfloat16,gpu_memory_utilization=0.85,seed=1234,add_bos_token=${bos:-False}"
  ls $o/vllm/*/results_*.json > /dev/null 2>&1 || $VPY -m lm_eval --model vllm --model_args "$MA" --tasks $GEN --include_path $R/evals17/tasks \
       --batch_size auto --seed 1234,1234,1234,1234 --confirm_run_unsafe_code --log_samples --output_path $o/vllm > $o/vllm.log 2>&1 < /dev/null
  if [ "$tier" = quarter ]; then PRO=leaderboard_mmlu_pro_q4; LIM="--limit 0.25"; else PRO=leaderboard_mmlu_pro; LIM=""; fi
  ls $o/vllm_pro/*/results_*.json > /dev/null 2>&1 || $VPY -m lm_eval --model vllm --model_args "$MA" --tasks $PRO --include_path $R/evals17/tasks \
       --batch_size auto --seed 1234,1234,1234,1234 --log_samples --output_path $o/vllm_pro > $o/vllm_pro.log 2>&1 < /dev/null
  ls $o/vllm_mmlu/*/results_*.json > /dev/null 2>&1 || $VPY -m lm_eval --model vllm --model_args "$MA" --tasks mmlu --num_fewshot 5 $LIM --include_path $R/evals17/tasks \
       --batch_size auto --seed 1234,1234,1234,1234 --log_samples --output_path $o/vllm_mmlu > $o/vllm_mmlu.log 2>&1 < /dev/null
  ls $o/vllm_h768/*/results_*.json > /dev/null 2>&1 || $VPY -m lm_eval --model vllm --model_args "$MA" --tasks $H768 --include_path $R/evals17/tasks \
       --batch_size auto --seed 1234,1234,1234,1234 --log_samples --output_path $o/vllm_h768 > $o/vllm_h768.log 2>&1 < /dev/null
}
spart() { [ -s /opt/t18/speed/$t.json ] || $PY /opt/t18/bench_speed.py --model $m --out /opt/t18/speed/$t.json > /opt/t18/speed/$t.log 2>&1; }
row() { python3 - $o $m /opt/t18/speed/$t.json $tier <<'PY' >> $O/summary_vllm.jsonl
import glob, json, os, sys
o, m, sp = sys.argv[1:4]; r = {}
for k in ('avg8', 'mmlu', 'pro'):
    p = f'{o}/{k}/summary.json'
    if os.path.exists(p): [r.update(v) for v in json.load(open(p)).values()]
hf = dict(r); r = {}                                   # HF results kept apart (Falcon avg8 = the vLLM control)
for d in ('vllm', 'vllm_pro', 'vllm_mmlu', 'vllm_h768'):           # later directories override (held-out math at 768 tokens)
    for p in sorted(glob.glob(f'{o}/{d}/*/results_*.json'))[-1:]: r.update(json.load(open(p))['results'])
pick = lambda t: r[t].get('acc_norm,none', r[t].get('acc,none')) if t not in ('winogrande', 'boolq') else r[t]['acc,none']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
row = dict(model=m, engine='vllm (lm-eval)', tier=sys.argv[4])
row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
for t, key, name in (('mmlu', 'acc,none', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'acc,none', 'mmlu_pro_5shot'), ('leaderboard_mmlu_pro_q4', 'acc,none', 'mmlu_pro_5shot_q4'),
                     ('gsm8k_cot', 'exact_match,strict-match', 'gsm8k_8shot_cot'), ('humaneval', 'pass@1,create_test', 'humaneval'),
                     ('gsm8k', 'exact_match,strict-match', 'gsm8k_5shot'), ('gsm8k_768', 'exact_match,strict-match', 'gsm8k_5shot_768'), ('gsm_symbolic_1k', 'exact_match,strict-match', 'gsm_symbolic'),
                     ('gsm_symbolic_p1_1k', 'exact_match,strict-match', 'gsm_symbolic_p1'), ('gsm_symbolic_p2_1k', 'exact_match,strict-match', 'gsm_symbolic_p2'),
                     ('gsm_plus_nct', 'exact_match,strict-match', 'gsm_plus')):
    if t in r and key in r[t]: row[name] = round(100 * r[t][key], 2)
base = row.get('gsm8k_5shot_768')                    # drops against GSM8K under the same 768-token setting
if base is not None:
    for n in ('gsm_symbolic', 'gsm_symbolic_p1', 'gsm_symbolic_p2', 'gsm_plus'):
        if n in row: row['drop_' + n] = round(base - row[n], 2)
if all(t in hf for t in A8): row['hf_avg8_control'] = round(100 * sum((hf[t].get('acc_norm,none', hf[t].get('acc,none')) if t not in ('winogrande', 'boolq') else hf[t]['acc,none']) for t in A8) / 8, 2)
if os.path.exists(sp): row['speed'] = {k: v for k, v in json.load(open(sp)).items() if k.endswith(('tok_s', '_gb'))}
print(json.dumps(row))
PY
}
say "start: $(grep -vc '^#' $LIST) models"
grep -v '^#' $LIST | awk 'NF {print $1, ($2 ? $2 : "full")}' > /tmp/models_tiers.$$
while read m tier; do
  t=${m//\//__}; o=$O/$t; mkdir -p $o
  grep -q "\"model\": \"$m\"" $O/summary_vllm.jsonl 2>/dev/null && continue
  t0=$(date +%s)
  gpu vpart; say "$m vLLM part done rc=$? ($(( ($(date +%s) - t0) / 60 )) min) $(grep -a 'Error\|Traceback' $o/vllm.log | tail -1 | cut -c1-150)"
  gpu spart
  row; say "$m done: $(tail -1 $O/summary_vllm.jsonl | cut -c1-400)"
done < /tmp/models_tiers.$$
say "BASE7B_VLLM_DONE"
