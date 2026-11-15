#!/bin/bash
# Eval pod (2026-11-15): the review round, every job through lockrun_v3.sh on its own (our checkpoint evals go first between
# jobs). Order: matched-precision parity, main (quality + matrix x5) for ours bf16 / ours fp8 / vLLM bf16 / vLLM fp8, the
# boundary grid for the same four, offline kernel ablations, server ablations. Never edit this file while it runs.
cd /opt/t18/fm; P=/opt/t18/fm/port11; L=/opt/t18/fm/rv
mkdir -p $L
run() { log=$1; shift; bash lockrun_v3.sh $L/$log.log "$@"; echo "$(date -u +%T) CHAIN $log finished"; }
run parity   $P/fm_job21_fp8parity.sh
run m_ours_bf16 $P/fm_job22_engine.sh ours bf16 main
run m_ours_fp8  $P/fm_job22_engine.sh ours fp8 main
run m_vllm_bf16 $P/fm_job22_engine.sh vllm bf16 main
run m_vllm_fp8  $P/fm_job22_engine.sh vllm fp8 main
run g_ours_bf16 $P/fm_job22_engine.sh ours bf16 grid
run g_ours_fp8  $P/fm_job22_engine.sh ours fp8 grid
run g_vllm_bf16 $P/fm_job22_engine.sh vllm bf16 grid
run g_vllm_fp8  $P/fm_job22_engine.sh vllm fp8 grid
run off_a $P/fm_job24_ablate_offline.sh "a0_default|" "a1_fp8|EPODE_FP8=1" "a2_no_fused_step|EPODE_FUSED_STEP=0" "a3_no_fast_gen|EPODE_FAST_GEN=0" "a4_no_moe_fused|EPODE_MOE_FUSED=0"
run off_b $P/fm_job24_ablate_offline.sh "a5_no_streams|EPODE_DECODE_STREAMS=0" "a6_no_fused_prefill|EPODE_FUSED_PREFILL=0" "a7_no_fused_attn|EPODE_FUSED_ATTN=0" "a8_no_tgrouped|EPODE_MOE_TGROUPED=0" "a0_default_rep2|"
run srv_a $P/fm_job23_ablate.sh "full|EPODE_FP8=1|--chunk 8192" "no_mixed|EPODE_FP8=1|--chunk 8192 --mixed 0" "no_fp8|EPODE_FP8=0|--chunk 8192"
run srv_b $P/fm_job23_ablate.sh "no_chunk|EPODE_FP8=1|--chunk 0" "no_streams|EPODE_FP8=1 EPODE_DECODE_STREAMS=0|--chunk 8192"
run srv_c $P/fm_job23_ablate.sh "no_tgrouped|EPODE_FP8=1 EPODE_MOE_TGROUPED=0|--chunk 8192" "no_fused_prefill|EPODE_FP8=1 EPODE_FUSED_PREFILL=0|--chunk 8192 --mixed 0"
echo "$(date -u +%T) CHAIN all done"
