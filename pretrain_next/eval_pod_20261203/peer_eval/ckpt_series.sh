#!/bin/bash
# ckpt_series.sh: models that publish several
# pretraining checkpoints. Base-model stages only (SFT / DPO / RL are not comparable with a base model).
#   MiniCPM5-15B-A2.5B-Midtrain  -> vLLM nightly, full suite (Base is already done)
#   AllenAI EMO 1b14b (1B active / 14B): Emo_130B, StdMoE_130B, StdMoE_1T_Preanneal, StdMoE_1T, StdMoE_1T_EmoAnnealed (Emo_1T is
#     already running) -> HF transformers 4.57 (~60 requests/s), core groups + UEval: a real 130B -> 1T trajectory and the effect of the
#     anneal for a ~1B-active MoE, i.e. the same questions as the flagship's.
#   Instella-MoE Pretrain / Midtrain: skipped.
# Downloads first (public repos, caches on /opt), then everything through the shared start gate. Log logs/ckpt_series.log
cd /opt/peer_eval && source env.sh
L=logs/ckpt_series.log
for r in openbmb/MiniCPM5-15B-A2.5B-Midtrain allenai/StdMoE_1b14b_130B allenai/StdMoE_1b14b_1T_Preanneal allenai/StdMoE_1b14b_1T allenai/Emo_1b14b_130B allenai/StdMoE_1b14b_1T_EmoAnnealed; do
  d=models/${r/\//__}; echo "$(date -u +%T) download $r" >> $L
  venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$r', local_dir='$d', max_workers=8, allow_patterns=['*.json','*.safetensors','*.py','*.model','*.txt','*.tiktoken','tokenizer*'])" >> $L 2>&1
  echo "$(date -u +%T) downloaded $r rc=$? $(du -sh $d | cut -f1)" >> $L
done
m=openbmb__MiniCPM5-15B-A2.5B-Midtrain
( env FASTLL=1 GPU_UTIL=0.20 bash gated_run.sh 60 $m logs/run_vn_$m.log bash run_one_vn.sh peer_$m models/$m results/$m all ) > /dev/null 2>&1 &
G="avg8 mmlu5 mmlu_cloze5 gsm8k_cot8 humaneval0 mbpp_lf3 ueval0"
for m in allenai__StdMoE_1b14b_130B allenai__StdMoE_1b14b_1T_Preanneal allenai__StdMoE_1b14b_1T allenai__Emo_1b14b_130B allenai__StdMoE_1b14b_1T_EmoAnnealed; do
  for g in $G; do
    env HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_BS=32 \
      UEVAL_LOG=results/$m/ueval_items.jsonl bash gated_run.sh 52 $m logs/run_hf_$m.log /opt/omni-tide-20261102/.venv/bin/python run_model_hf.py peer_$m models/$m results/$m $g
  done
  echo "$(date -u +%T) series done $m" >> $L
done
echo "$(date -u +%T) CKPT_SERIES_DONE" >> $L
