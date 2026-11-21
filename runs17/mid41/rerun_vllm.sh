#!/bin/bash
# rerun of the serving chain parts that failed at 17:32-17:40 (vLLM venv had huggingface-hub 2.4.0; parity reference used
# a Python without transformers): fp8 parity, vLLM bf16 and fp8 on the same checkpoint and workloads as ours
F=/opt/t18/fm; export VLLM_USE_FLASHINFER_MOE_FP16=0 VLLM_USE_FLASHINFER_MOE_FP8=0 CK=/opt/ev41/ckpt/x15m.f16.pt PY=/opt/ev/venv/bin/python EV=/opt/ev/venv/bin/python
# vLLM: FlashInfer CUTLASS MoE needs JIT with CUDA >= 12.9 for sm_120 (this pod has 12.8): use its Triton MoE
say() { echo "$(date -u +%T) RERUN $*"; }
for j in "parity2 fm_job21_fp8parity.sh" "m_vllm_bf16_2 fm_job22_engine.sh vllm bf16 main" "m_vllm_fp8_2 fm_job22_engine.sh vllm fp8 main"; do
  set -- $j; name=$1; shift
  bash $F/lockrun_v3.sh $F/rv/$name.log $F/port11/"$@"
  say "$name done: $(grep -a -E "FM2[12] .*(rc=|up=|parity|matrix|quality|control)" $F/rv/$name.log | tail -6 | cut -c1-300 | tr "\n" " ")"
done
say RERUN_DONE
