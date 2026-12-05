#!/bin/bash
# run_hf_queue.sh (peer-eval B300 pod; 2026-12-05 19:40 Dubai): the ~15B MoE base models vLLM 0.34 cannot run, one at a time through
# run_model_hf.py (Hugging Face transformers 5.26, venv_hf): all 23 groups incl. UEval v1.2 (per-item log in OUT/ueval_items.jsonl).
# HF_HUB_OFFLINE=0 only so transformers can fetch its small hub kernels (MiniCPM5 rotary); datasets stay offline. Log logs/run_hf_queue.log
cd /opt/peer_eval && source env.sh
export PATH=/opt/peer_eval/venv_hf/bin:$PATH HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_MAXBS=32
L=logs/run_hf_queue.log
for m in openbmb__MiniCPM5-15B-A2.5B-Base amd__Instella-MoE-16B-A3B-Base allenai__Emo_1b14b_1T inclusionAI__Ling-mini-base-2.0 jetmoe__jetmoe-8b xverse__XVERSE-MoE-A4.2B; do
  O=results/$m; mkdir -p $O; t0=$(date +%s); echo "$(date -u +%T) start $m" >> $L
  UEVAL_LOG=$O/ueval_items.jsonl venv_hf/bin/python run_model_hf.py peer_$m models/$m $O all >> logs/run_hf_$m.log 2>&1
  echo "$(date -u +%T) end $m rc=$? $(( $(date +%s)-t0 ))s groups $(ls $O/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 failed $(grep -c GROUP_FAILED logs/run_hf_$m.log)" >> $L
done
echo "$(date -u +%T) HF_QUEUE_DONE" >> $L
