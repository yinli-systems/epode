#!/bin/bash
# Saga Chat SFT v2 on pod M. Fix for greedy looping / weak constraint following found in v1:
# the chat data had few long or constraint-shaped replies. Adds ~15-20k teacher replies (Qwen3-30B) to IF prompts with 1-5
# verifiable constraints, each checked with lm-eval / IFEvalG and picked by reward model; drops the 45 RLVR repeat-prompt rows that
# echo the instruction. Trains from the final base x24q at lr 1e-4 (best v1 setting), then the v1 evaluation (+ loop rate).
S=/opt/saga_chat; D=$S/data; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev; BASE=/opt/t18ev/final27/ckpt/x24q.f16.pt
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python; L=$S/logs/sft_v2.log; W=/workspace/saga_dpo_1122
say() { echo "$(date -u +%T) SFTV2 $*" | tee -a $L; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
T=$D/dpo/teacher
# ---- wait for all five teacher shards (0,1 from the eval pod via /workspace; 2,3,4 local) ----
until [ -s $W/teacher/t.s0of5.jsonl ] && [ -s $W/teacher/t.s1of5.jsonl ] && grep -q TEACHER_M_DONE $S/logs/teacher_m.log; do sleep 30; done
cp $W/teacher/t.s0of5.jsonl $W/teacher/t.s1of5.jsonl $T/; say "teacher shards: $(wc -l $T/t.s*.jsonl | tail -1)"
# ---- reward model server, verified teacher SFT data ----
cd $RC
RM_NO_CUDNN=1 RM_PATH=$S/models/Skywork-Reward-V2-Llama-3.1-8B setsid nohup $PY rm_server.py serve --port 8300 > $S/logs/rm_server.log 2>&1 < /dev/null &
until curl -sf -X POST 127.0.0.1:8300/score -d '{"convs": [[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]]}' > /dev/null; do sleep 10; done
$PY teacher_sft.py "$T/t.s*of5.jsonl" $D/mix/teacher_if.jsonl | grep TEACHER_SFT | tee -a $L
$PY - <<'PYL' | tee -a $L
import json, re
pat = re.compile(r'request you need to repeat|do not say any(thing| words or characters) before', re.I)
src = '/opt/saga_chat/data/mix/v4_canto_rlvr.clean.jsonl'; out = src.replace('.clean.jsonl', '.noleak.jsonl'); n = d = 0
with open(out, 'w') as f:
    for l in open(src):
        r = json.loads(l); a = ' '.join(m['content'] for m in r['messages'] if m['role'] == 'assistant'); n += 1
        if pat.search(a): d += 1; continue
        f.write(l)
print('NOLEAK', n, 'dropped', d)
PYL
cp $D/mix/teacher_if.jsonl $W/teacher_if.jsonl
M=$D/mix
SPEC="$M/v2_canto_rw_full.clean.jsonl=2,$M/v2_canto_if_full.clean.jsonl=2,$M/v2_canto_hon.clean.jsonl=2,$M/v2_canto_mathcode.clean.jsonl=1,$M/v3_canto_if3_new.clean.jsonl=2,$M/v3_canto_if3_long.clean.jsonl=2,$M/v4_canto_rlvr.noleak.jsonl=2,$M/mcq.clean.jsonl=1,$M/teacher_if.jsonl=2"
rm -rf $D/pack_v2 $D/pack_v2_val
$PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v2 --replay $D/replay_saga.u32 --replay-share 0.15 --seq 4096 | grep -E "PACKED|SRC" | tee -a $L
ROWS=$($PY -c "import json; print(json.load(open('$D/pack_v2/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "pack v2: $ROWS rows -> $STEPS steps"
# RM server off before training (memory)
for p in $(pgrep -f "rm_server.py serve --port 8300"); do kill $p; done; sleep 10
n=sft2_lr1e-4; rm -rf $S/runs/$n
$PY train_chat.py --kind saga7b --init $BASE --data $D/pack_v2 --out $S/runs/$n --steps $STEPS --micro 4 --accum 16 --lr 1e-4 --warmup 20 \
  --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n.log 2>&1
ck=$(ls -t $S/runs/$n/step_*.pt | head -1); say "$n done: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-90) -> $ck"
# ---- evaluation (as v1; IFEval with enforce_eager because CUDA-graph profiling fails next to other jobs) ----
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
say SFTV2_DONE
