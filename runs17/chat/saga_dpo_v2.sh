#!/bin/bash
# Saga Chat DPO v2 on pod M, starts after saga_sft_v2.sh.
# Gate: only if SFT v2 is at least as good as v1 on IFEval prompt-strict (41.77) - otherwise stop and report.
#   sample  12,000 pool prompts: greedy + 4 samples (T 0.9) from SFT v2 (on-policy)
#   pairs   dpo_pairs.py: chosen = best passing policy reply, else the verified teacher reply; rejected = the greedy reply if it
#           fails / loops, else a looping or failing sample; reward model + style penalty for quality
#   train   APO-zero (beta 0.2) + chosen NLL 0.2 + unlikelihood 0.5 on the repeated span of looping rejected replies, lr 1e-5, 2 epochs
#   eval    as SFT v2 (IFEval, loop rate, avg8 / MMLU / MMLU-Pro, GSM8K, HE / HE+ / MBPP / MBPP+)
S=/opt/saga_chat; D=$S/data; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python; L=$S/logs/dpo_v2.log
say() { echo "$(date -u +%T) DPOV2 $*" | tee -a $L; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
ulimit -n 524288
until grep -q SFTV2_DONE $S/logs/sft_v2.log 2>/dev/null; do sleep 30; done
IF=$(grep '"name": "sft2_lr1e-4"' $S/eval/rows.jsonl | tail -1 | python3 -c "import json,sys; print(json.loads(sys.stdin.read()).get('prompt_level_strict_acc', 0))")
say "SFT v2 IFEval prompt-strict $IF"
python3 -c "import sys; sys.exit(0 if float('$IF') >= 41.77 else 1)" || { say "GATE: SFT v2 not better than v1 (41.77) - stop, report"; exit 1; }
n2=sft2_lr1e-4; ck2=$(ls -t $S/runs/$n2/step_*.pt | head -1)
# ---- on-policy samples ----
head -12000 $D/dpo/pool.clean.jsonl > $D/dpo/pool12k.jsonl; mkdir -p $D/dpo/samples2
( cd $RC; VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP dpo_sample.py $S/hfx/$n2 $D/dpo/pool12k.jsonl $D/dpo/samples2/sft2 \
    --n 4 --util 0.85 --chunk 6000 > $S/logs/dpo_sample2.log 2>&1 )
grep -q DPO_SAMPLE_DONE $S/logs/dpo_sample2.log || { say "sampling failed"; exit 1; }
say "sampled: $(cat $D/dpo/samples2/*.done | paste -sd+ | bc) prompts"
# ---- pairs ----
cd $RC
RM_NO_CUDNN=1 RM_PATH=$S/models/Skywork-Reward-V2-Llama-3.1-8B setsid nohup $PY rm_server.py serve --port 8300 > $S/logs/rm_server2.log 2>&1 < /dev/null &
until curl -sf -X POST 127.0.0.1:8300/score -d '{"convs": [[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]]}' > /dev/null; do sleep 10; done
$PY dpo_pairs.py "$D/dpo/samples2/sft2.*.jsonl" $D/dpo/pairs_v2.jsonl --teacher $D/mix/teacher_if.jsonl | grep -E "DPO_PAIRS" | tee -a $L
for p in $(pgrep -f "rm_server.py serve --port 8300"); do kill $p; done; sleep 15
cp $D/dpo/pairs_v2.jsonl /workspace/saga_dpo_1122/pairs_v2.jsonl
# ---- DPO ----
n=dpo2; rm -rf $S/runs/$n
$PY train_dpo.py --kind saga7b --init $ck2 --pairs $D/dpo/pairs_v2.jsonl --out $S/runs/$n --loss apo_zero --beta 0.2 --sft-w 0.2 --ul-w 0.5 \
  --lr 1e-5 --emb-lr 1e-6 --epochs 2 --micro 4 --rows-per-step 64 --warmup 10 --save-every 100000 > $S/logs/$n.log 2>&1
ck=$(ls -t $S/runs/$n/step_*.pt 2>/dev/null | head -1); [ -n "$ck" ] || { say "DPO failed: $(tail -3 $S/logs/$n.log)"; exit 1; }
say "$n done: $(grep '"step"' $S/logs/$n.log | tail -1 | cut -c1-200) -> $ck"
# ---- eval ----
o=$S/eval/$n; mkdir -p $o; rm -rf $S/hfx/$n; $PY export_small.py saga7b $ck $S/hfx/$n > $o/export.log 2>&1
( cd $R; $PY $R/fast_mc.py --ckpt $ck --out $o/mc.json --budget 65536 > $o/mc.log 2>&1 ) &
( cd $R; EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $ck --out $o/genA --mem-frac 0.10 \
    --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $o/genA.log 2>&1 < /dev/null ) &
VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP -m lm_eval --model vllm \
  --model_args "pretrained=$S/hfx/$n,dtype=bfloat16,gpu_memory_utilization=0.16,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN,enforce_eager=True" \
  --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $o/ifeval > $o/ifeval.log 2>&1
say "IFEval $n: $(grep prompt_level_strict $o/ifeval.log | tail -1)"
say "loops $n: $(python3 $S/loopcat.py "$o/ifeval/*/samples_ifeval*.jsonl" | head -1)"
wait
$PY - $o $n <<'PYR' | tee -a $S/eval/rows.jsonl >> /workspace/chat_v2_persist/saga_chat_rows.jsonl
import glob, json, os, sys
o, n = sys.argv[1:3]; row = {'name': n}
if os.path.exists(f'{o}/mc.json'):
    m = json.load(open(f'{o}/mc.json')); row.update(avg8=m.get('avg8'), mmlu=m['mmlu']['acc'], mmlu_pro=m['leaderboard_mmlu_pro']['acc'])
for t, k, nm in (('gsm8k_cot', 'exact_match,strict-match', 'gsm8k'), ('humaneval', 'pass@1,create_test', 'humaneval'),
                 ('humaneval_plus', 'pass@1,create_test', 'humaneval_plus'), ('mbpp', 'pass_at_1,none', 'mbpp'), ('mbpp_plus', 'pass_at_1,none', 'mbpp_plus')):
    p = f'{o}/genA/{t}.json'
    if os.path.exists(p): row[nm] = round(100 * json.load(open(p))['results'][t][k], 2)
f = sorted(glob.glob(f'{o}/ifeval/**/results_*.json', recursive=True))
if f:
    r = json.load(open(f[-1]))['results']['ifeval']
    row.update({k.split(',')[0]: round(100 * v, 2) for k, v in r.items() if k.endswith(',none') and 'stderr' not in k})
print(json.dumps(row))
PYR
say "row $(tail -1 $S/eval/rows.jsonl)"
say DPOV2_DONE
