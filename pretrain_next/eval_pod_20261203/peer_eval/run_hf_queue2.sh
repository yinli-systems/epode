#!/bin/bash
# run_hf_queue2.sh LANE: the models vLLM cannot run
# correctly, through run_model_hf.py (lm-eval HFLM) with the transformers version each model's code works with (checked by vn_probe):
#   lane a: Ling-mini-2.0, EMO-14B  -> transformers 4.57 (/opt/omni-tide-20261102/.venv; vLLM's Ling-mini path gives wrong log-probs)
#   lane b: Instella-MoE-16B, JetMoE-8B -> transformers 5.26 (venv_hf); then XVERSE (4.57) if its HF probe passed
# Two lanes run side by side; each holds a run_share marker (share 18) so the vLLM scheduler leaves room. Log logs/run_hf_queue2.log
cd /opt/peer_eval && source env.sh
export HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_MAXBS=32
L=logs/run_hf_queue2.log; OMNI=/opt/omni-tide-20261102/.venv/bin/python; VHF=/opt/peer_eval/venv_hf/bin/python
run(){ local m=$1 py=$2 off=$3 O=results/$1 t0=$(date +%s); mkdir -p $O; echo 18 > run_share/$m; echo "$(date -u +%T) start $m ($py)" >> $L
  HF_HUB_OFFLINE=$off UEVAL_LOG=$O/ueval_items.jsonl $py run_model_hf.py peer_$m models/$m $O all >> logs/run_hf_$m.log 2>&1
  echo "$(date -u +%T) end $m rc=$? $(( $(date +%s)-t0 ))s groups $(ls $O/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 failed $(grep -c GROUP_FAILED logs/run_hf_$m.log)" >> $L
  rm -f run_share/$m; }
if [ "$1" = a ]; then
  run inclusionAI__Ling-mini-base-2.0 $OMNI 1; run allenai__Emo_1b14b_1T $OMNI 1
else
  run amd__Instella-MoE-16B-A3B-Base $VHF 0; run jetmoe__jetmoe-8b $VHF 0
  grep -q "XVERSE-MoE-A4.2B tf4.57 rc=0 PROBE" logs/vn_probe3.log && run xverse__XVERSE-MoE-A4.2B $OMNI 1 || echo "$(date -u +%T) skip XVERSE (HF probe did not pass)" >> $L
fi
echo "$(date -u +%T) LANE_$1_DONE" >> $L
