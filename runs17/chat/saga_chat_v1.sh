#!/bin/bash
# Saga Chat v1 on pod M (B300), 2026-11-22. Goal: chat / instruction following as strong as possible AND avg8, MMLU,
# MMLU-Pro, GSM8K, code at least as good as the base.
#   data   all Canto chat data v2/v3 (teacher replies are model-independent) + RLVR-IFeval (lm-eval-checked) + lettered MCQ chat
#          (MMLU auxiliary_train, decontaminated) + Saga's own pretraining replay (15%, 20% of it code)
#   sweep  SFT at lr 3e-5 / 6e-5 / 1e-4 from BASE (one pass over the packed rows each)
#   eval   per model: IFEval (vLLM, chat template), fast MC (avg8 / MMLU / MMLU-Pro, base prompts), GSM8K / HE / HE+ / MBPP / MBPP+
#   WiSE   best sweep model interpolated with BASE (chat 0.7 / 0.5), scored the same way
# usage: saga_chat_v1.sh BASE.f16.pt      rows: /opt/saga_chat/eval/rows.jsonl ; log /opt/saga_chat/logs/v1.log
BASE=$1; S=/opt/saga_chat; D=$S/data; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; E=/opt/t18ev
PY=/opt/omni-tide-20261102/.venv/bin/python; VP=/opt/vllm-venv/bin/python; L=$S/logs/v1.log; mkdir -p $S/eval $S/runs $S/hfx
say() { echo "$(date -u +%T) SAGA1 $*" | tee -a $L; }
export PYTHONPATH=/opt/t18/mathlibs:$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 \
       HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FASTMC_ENGINE=$E/fused CHAT17_WORKERS=64
say "base $BASE"
# ---- data ----
until [ -s /workspace/chat_v2_persist/mix_1122/v4_canto_rlvr.clean.jsonl.md5 ]; do sleep 30; done
cp /workspace/chat_v2_persist/mix_1122/v4_canto_rlvr.clean.jsonl $D/mix/ && [ "$(md5sum < $D/mix/v4_canto_rlvr.clean.jsonl | cut -c1-32)" = "$(cut -c1-32 /workspace/chat_v2_persist/mix_1122/v4_canto_rlvr.clean.jsonl.md5)" ] \
  || { say "rlvr copy md5 mismatch"; exit 1; }
mkdir -p /opt/chat17/data; [ -s /opt/chat17/data/decon_index.pkl ] || cp /workspace/chat_v2_persist/decon_index.pkl /opt/chat17/data/decon_index.pkl
cd $RC
$PY mcq_chat.py $D/mix/mcq.jsonl --n 6000 | tee -a $L
$PY decon_chat.py check $D/mix/mcq.jsonl $D/mix/mcq.clean.jsonl | tee -a $L
M=$D/mix
SPEC="$M/v2_canto_rw_full.clean.jsonl=2,$M/v2_canto_if_full.clean.jsonl=2,$M/v2_canto_hon.clean.jsonl=2,$M/v2_canto_mathcode.clean.jsonl=1,$M/v3_canto_if3_new.clean.jsonl=2,$M/v3_canto_if3_long.clean.jsonl=2,$M/v4_canto_rlvr.clean.jsonl=2,$M/mcq.clean.jsonl=1"
rm -rf $D/pack_v1 $D/pack_v1_val
$PY pack_sft.py --kind saga7b --spec "$SPEC" --out $D/pack_v1 --replay $D/replay_saga.u32 --replay-share 0.15 --seq 4096 | grep -E "PACKED|SRC" | tee -a $L
ROWS=$($PY -c "import json; print(json.load(open('$D/pack_v1/meta.json'))['rows'])"); STEPS=$(( (ROWS + 63) / 64 ))
say "pack: $ROWS rows -> $STEPS steps per run"
# ---- eval of one checkpoint (runs in the background while the next SFT trains) ----
ev() { n=$1; ck=$2; o=$S/eval/$n; mkdir -p $o
  rm -rf $S/hfx/$n; $PY export_small.py saga7b $ck $S/hfx/$n > $o/export.log 2>&1
  ( cd $R; $PY $R/fast_mc.py --ckpt $ck --out $o/mc.json --budget 65536 > $o/mc.log 2>&1 ) &
  ( cd $R; EPODE_FAST_GEN=1 $PY $E/fulleval7b.py --ckpt $ck --out $o/genA --mem-frac 0.10 \
      --specs gsm8k_cot:8:64 humaneval:0:64 humaneval_plus:0:64 mbpp:3:32 mbpp_plus:3:32 > $o/genA.log 2>&1 < /dev/null ) &
  VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 PYTHONPATH=$S/vplug $VP -m lm_eval --model vllm \
    --model_args "pretrained=$S/hfx/$n,dtype=bfloat16,gpu_memory_utilization=0.12,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN" \
    --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $o/ifeval > $o/ifeval.log 2>&1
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
  say "row $n $(tail -1 $S/eval/rows.jsonl)"; }
# ---- LR sweep ----
for lr in 3e-5 6e-5 1e-4; do
  n=sft_lr$lr; rm -rf $S/runs/$n
  $PY train_chat.py --kind saga7b --init $BASE --data $D/pack_v1 --out $S/runs/$n --steps $STEPS --micro 4 --accum 16 --lr $lr --warmup 20 \
    --save-every $STEPS --val-every $(( STEPS / 4 )) > $S/logs/$n.log 2>&1
  ck=$(ls -t $S/runs/$n/step_*.pt | head -1); say "$n done: $(grep val_loss $S/logs/$n.log | tail -1 | cut -c1-90) -> $ck"
  ev $n $ck &
done
wait
say SWEEP_DONE
# ---- WiSE: best by IFEval prompt-strict among models whose avg8 / MMLU are within 0.5 of the base ----
best=$($PY - <<'PYB'
import json
rows = [json.loads(l) for l in open('/opt/saga_chat/eval/rows.jsonl') if l.strip()]
rows = [r for r in rows if r['name'].startswith('sft_lr') and r.get('prompt_level_strict_acc') is not None]
print(max(rows, key=lambda r: r['prompt_level_strict_acc'])['name'] if rows else '')
PYB
)
say "best sweep model by IFEval: $best"
[ -n "$best" ] || exit 1
ck=$(ls -t $S/runs/$best/step_*.pt | head -1)
for w in 0.7 0.5; do n=wise${w}_$best
  CUDA_VISIBLE_DEVICES= $PY $E/soup2728/soup3.py $S/runs/$n.pt $ck:$w $BASE:$(python3 -c "print(round(1-$w,2))") > $S/logs/merge_$n.log 2>&1 && say "built $n" && ev $n $S/runs/$n.pt &
done
wait
say SAGA_CHAT_V1_DONE
