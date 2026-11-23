#!/bin/bash
# Canto chat v0.1, end to end after data v2 (2026-11-22, eval pod RTX PRO 6000):
#   1. wait for FULL_V2_DONE, stop teacher + reward servers (GPU free)
#   2. in parallel: build_mix_v2.sh (CPU) | base Canto suite on this GPU (control row for the retention gate)
#   3. SFT (train_chat.py, KF_ATTN=flex: no FA4 on sm_120): lr 1e-4 (smoke-tested), warmup 30, linear decay to 0,
#      router lr x0.1 (built in), every packed row once = data epochs as packed (chat/IF/honesty x2, maths/code x1, +15% replay)
#   4. export (HF dir) + suite (avg8 / MMLU / MMLU-Pro / GSM8K / HE / HE+ / MBPP / MBPP+) + IFEval (chat template) + chat samples
# Gate (reported, not auto-fixed): avg8 and MMLU may drop <= 0.5 vs the base control row; GSM8K / code must not drop.
C=/opt/chat17; R=/opt/keyframe-v12-20261106; RC=$R/runs17/chat; L=$C/logs/stage_canto_v2.log; MX=v2_canto
say() { echo "$(date -u +%T) CANTO2 $*" | tee -a $L; }
# (data v2 done at 15:12; servers stopped; orphan EngineCore killed by hand)
cp /opt/ev/fused/modeling_epode.py $R/hf/modeling_epode.py   # hf_port patches hf/modeling_epode.py and needs the 3-site version (Mac repo HEAD)
say "restart (v2b) after export failure: hf/modeling_epode.py replaced by the repo HEAD version"
export HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# build_mix_v2.sh already running since 15:13 (started by v2)
MIXP=
mkdir -p $C/hfx
rm -rf $C/hfx/canto3b_base; PYTHONPATH=$R:$RC $C/venv/bin/python $RC/export_small.py canto3b $C/weights/canto3b_soup_1000_2000.pt $C/hfx/canto3b_base > $C/logs/export_base.log 2>&1
MEMF=0.10 VUTIL=0.30 bash $RC/suite_small.sh canto_base_pod canto3b $C/weights/canto3b_soup_1000_2000.pt $C/hfx/canto3b_base "avg8 mmlu pro gen" > $C/logs/suite_base.log 2>&1
say "base control suite: $(tail -2 $C/logs/suite_base.log | tr '\n' ' ' | cut -c1-600)"
until grep -q BUILD_MIX_V2_DONE $C/logs/build_mix_$MX.log 2>/dev/null || ! pgrep -f build_mix_v2.sh > /dev/null; do sleep 30; done
grep -q BUILD_MIX_V2_DONE $C/logs/build_mix_$MX.log || { say "MIX FAILED"; exit 1; }
say "mix: $(grep -E 'V2MSGS|MATHCODE|DECON|PACKED|CLEAN|removed' $C/logs/build_mix_$MX.log | tr '\n' ' ' | cut -c1-1200)"
ROWS=$(python3 -c "import json; print(json.load(open('$C/data/mix/$MX/pack/meta.json'))['rows'])")
MICRO=2; ACC=32; STEPS=$(( (ROWS + MICRO * ACC - 1) / (MICRO * ACC) ))
say "SFT: $ROWS packed rows -> $STEPS steps (micro $MICRO x accum $ACC x 4096 tokens)"
export PYTHONPATH=$R:$RC:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace KF_ATTN=flex
$C/venv/bin/python $RC/train_chat.py --kind canto3b --init $C/weights/canto3b_soup_1000_2000.pt --data $C/data/mix/$MX/pack \
  --out $C/runs/canto_v2 --steps $STEPS --micro $MICRO --accum $ACC --lr 1e-4 --warmup 30 --save-every $(( STEPS / 4 )) \
  --val-every $(( STEPS / 8 > 0 ? STEPS / 8 : 1 )) > $C/logs/sft_canto_v2.log 2>&1
say "SFT rc=$? $(grep -E 'val_loss' $C/logs/sft_canto_v2.log | tail -4 | tr '\n' ' ' | cut -c1-500)"
FINAL=$(ls -t $C/runs/canto_v2/step_*.pt | head -1)
cp $FINAL /workspace/chat_v2_persist/canto_v2_final.pt.part && mv /workspace/chat_v2_persist/canto_v2_final.pt.part /workspace/chat_v2_persist/canto_v2_final.pt
rm -rf $C/hfx/canto_v2; PYTHONPATH=$R:$RC $C/venv/bin/python $RC/export_small.py canto3b $FINAL $C/hfx/canto_v2 > $C/logs/export_v2.log 2>&1
say "exported $FINAL"
MEMF=0.10 VUTIL=0.30 bash $RC/suite_small.sh canto_v2 canto3b $FINAL $C/hfx/canto_v2 "avg8 mmlu pro gen" > $C/logs/suite_v2.log 2>&1
say "chat model suite: $(tail -2 $C/logs/suite_v2.log | tr '\n' ' ' | cut -c1-600)"
PYTHONPATH=$C/vplug $C/vllm/bin/python -m lm_eval --model vllm --model_args "pretrained=$C/hfx/canto_v2,dtype=bfloat16,gpu_memory_utilization=0.5,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN" \
  --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --log_samples --output_path $C/eval/canto_v2_ifeval > $C/logs/ifeval_v2.log 2>&1
say "IFEval: $(grep -E '\| *(prompt_level|inst_level)' $C/logs/ifeval_v2.log | tr -s ' ' | tr '\n' ' ' | cut -c1-400)"
say STAGE_CANTO_V2_DONE
