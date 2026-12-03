#!/bin/bash
# smoke_test.sh (EVAL pod; 2026-12-03 01:35Z): before the first real checkpoint (step 1000, ~03:45Z), run the whole evaluation chain on a
# RANDOMLY initialised full_C model: build + save a fake export (bf16, same key layout the HF port loads), then flag_eval.py for every task
# group on its own A40 with a small --limit. Checks loading, memory, every task (incl. code execution) and timing. Scores are meaningless.
set -u; D=/opt/flag_eval; O=$D/results/smoke; mkdir -p $O $D/ckpt
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false EPODE_MOE_GROUPED=0 \
  EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0   # 12-03: these Triton kernels need power-of-2 sizes (d=3072 is not)
PY=/opt/omni-tide-20261102/.venv/bin/python
[ -f $D/ckpt/smoke.pt ] || CUDA_VISIBLE_DEVICES=0 $PY - <<'PY' > $O/build.log 2>&1
import json, sys, torch, time
sys.path.insert(0, "/opt/flag_eval/model"); from modeling_epode import EpodeConfig, EpodeForCausalLM
cfg = json.load(open("/opt/flag_eval/full_C.json")); t = time.time(); torch.manual_seed(0)
torch.set_default_dtype(torch.bfloat16)
with torch.device("cuda"):
    m = EpodeForCausalLM(EpodeConfig(vocab_size=cfg["vocab"], moe_top_k=cfg["top_k"], **{k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")}))
sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
n = sum(v.numel() for k, v in sd.items() if not k.endswith("ffn.bias"))
torch.save(dict(model=sd, step=0, smoke=True), "/opt/flag_eval/ckpt/smoke.pt"); print("SMOKE_BUILT params %.2fB in %.0f s" % (n / 1e9, time.time() - t))
PY
tail -1 $O/build.log
run(){ local gpu=$1 tag=$2 tasks=$3 nfs=$4 bs=$5 lim=$6; CUDA_VISIBLE_DEVICES=$gpu FE_LIMIT=$lim $PY $D/flag_eval.py $D/ckpt/smoke.pt $D/full_C.json $O/$tag.json $tasks $nfs $bs > $O/$tag.log 2>&1; echo "$(date -u +%T) $tag rc=$? $(grep -E 'LOADED|FLAGEVAL_DONE' $O/$tag.log | tr '\n' ' ' | cut -c1-160)" >> $O/progress.log; }
t0=$(date +%s)
( run 0 avg8 hellaswag,arc_easy,arc_challenge,piqa,winogrande,boolq,openbookqa,sciq 0 32 20 ) &
( run 1 mmlu5 mmlu 5 8 2 ) &
( run 2 gsm8k_cot8 gsm8k_cot 8 32 8 ) &
( run 3 humaneval0 humaneval 0 32 8; FE_INCLUDE=$D/lm_tasks run 3 mbpp_lf3 mbpp_lf 3 32 8 ) &
( run 4 cmmlu0 cmmlu 0 16 2 ) &
wait; echo "$(date -u +%T) SMOKE_DONE in $(( $(date +%s) - t0 )) s" >> $O/progress.log
