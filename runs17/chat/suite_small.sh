#!/bin/bash
# Full benchmark suite of one Verse 1B / Canto 3.3B checkpoint with base-model prompts (as the 7B suite and bench26):
#   log-likelihood (HF port + lm-eval HFLM, parallel processes): avg8 0-shot (acc_norm; WinoGrande / BoolQ acc),
#     MMLU 5-shot, MMLU-Pro 5-shot, C-Eval (valid) 5-shot, CMMLU 5-shot
#   generation (vLLM 0.20 + tools/vllm_epode plugin, lm-eval --model vllm, as bench26's gen queue; parity: parity_vllm_small.py):
#     GSM8K 8-shot CoT (strict), HumanEval / HumanEval+ 0-shot, MBPP / MBPP+ (task defaults), BBH 3-shot CoT, MATH (minerva) 4-shot
# usage: suite_small.sh NAME KIND CKPT.pt EXPORT_DIR [queues]   (queues default: avg8 mmlu pro zh gen)
N=$1; KIND=$2; CK=$3; X=$4; QS=${5:-"avg8 mmlu pro zh gen"}
R=/opt/keyframe-v12-20261106; C=/opt/chat17; O=$C/eval/$N; mkdir -p $O; cd $R || exit 1
PY=$C/venv/bin/python; VPY=$C/vllm/bin/python
export HF_HOME=$C/hf HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
LLP=$R:$R/runs17/chat:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
q() { k=$1; shift; [ -s $O/$k/summary.json ] && return; [[ " $QS " == *" $k "* ]] || return
      PYTHONPATH=$LLP $PY runs17/chat/fulleval_small.py --kind $KIND --ckpt $CK --out $O/$k --mem-frac ${MEMF:-0.08} --specs "$@" > $O/$k.log 2>&1 < /dev/null & sleep 2; }
t0=$(date +%s)
# generation first: vLLM's start-up memory profiling must not see other processes freeing GPU memory
if [[ " $QS " == *" gen "* ]] && [ ! -s $O/gen/DONE ]; then
  mkdir -p $O/gen
  ( PYTHONPATH=$C/vplug $VPY -m lm_eval --model vllm \
    --model_args "pretrained=$X,dtype=bfloat16,gpu_memory_utilization=${VUTIL:-0.25},seed=1234,add_bos_token=True,max_model_len=4096,attention_backend=TRITON_ATTN" \
    --tasks gsm8k_cot,humaneval,humaneval_plus,mbpp,mbpp_plus,bbh_cot_fewshot,minerva_math --include_path $R/evals17/tasks --batch_size auto \
    --confirm_run_unsafe_code --seed 1234 --log_samples --output_path $O/gen/out > $O/gen.log 2>&1 < /dev/null \
    && $PY - $O/gen <<'PY' && touch $O/gen/DONE ) &
import glob, json, os, sys
o = sys.argv[1]; f = sorted(glob.glob(f'{o}/out/**/results_*.json', recursive=True))[-1]
r = json.load(open(f))['results']
json.dump({'gen': {t: {k: v for k, v in m.items() if isinstance(v, (int, float))} for t, m in r.items()}}, open(f'{o}/summary.json', 'w'), indent=1)
PY
  until grep -aqE "Maximum concurrency|init engine|Traceback" $O/gen.log 2>/dev/null; do sleep 5; done; sleep 30
fi
qs() { k=$1; n=$2; f=$3; shift 3; for i in $(seq 0 $((n - 1))); do d=${k}_s$i; [ -s $O/$d/summary.json ] && continue; [[ " $QS " == *" $k "* ]] || return
       PYTHONPATH=$LLP $PY runs17/chat/fulleval_small.py --kind $KIND --ckpt $CK --out $O/$d --mem-frac $f --shard $i/$n --specs "$@" > $O/$d.log 2>&1 < /dev/null & sleep 2; done; }
MEMF=${MEMF:-0.08} q avg8 "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq:0:64"
qs mmlu 3 0.07 mmlu:5:32
qs pro 4 0.08 leaderboard_mmlu_pro:5:16
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_DATASETS_TRUST_REMOTE_CODE=1 MEMF=0.05 q zh ceval-valid:5:32 cmmlu:5:32
wait
$PY $R/runs17/chat/summarize_small.py $N $O >> $C/eval/summary.jsonl
echo "SUITE_DONE $N $(( ($(date +%s) - t0) / 60 )) min: $(tail -1 $C/eval/summary.jsonl)"
