#!/bin/bash
# ckpt_series2.sh (peer-eval pod; 2026-12-05 20:58 Dubai): the EMO checkpoint series slowed to ~13 requests/s with the GPU shared
#, so each extra EMO checkpoint gets only the three groups that answer our questions: avg8, MMLU,
# GSM8K (130B vs 1T trajectory, pre- vs post-anneal). Replaces ckpt_series.sh's 7-group list; finished groups are skipped.
cd /opt/peer_eval && source env.sh
L=logs/ckpt_series.log
for m in allenai__StdMoE_1b14b_130B allenai__StdMoE_1b14b_1T_Preanneal allenai__StdMoE_1b14b_1T allenai__Emo_1b14b_130B allenai__StdMoE_1b14b_1T_EmoAnnealed; do
  for g in avg8 mmlu5 gsm8k_cot8; do
    [ -s results/$m/$g.json ] && continue
    env HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_BS=32 \
      UEVAL_LOG=results/$m/ueval_items.jsonl bash gated_run.sh 52 $m logs/run_hf_$m.log /opt/omni-tide-20261102/.venv/bin/python run_model_hf.py peer_$m models/$m results/$m $g
  done
  echo "$(date -u +%T) series done $m" >> $L
done
echo "$(date -u +%T) CKPT_SERIES_DONE" >> $L
