#!/bin/bash
# fix_instella_minicpm5.sh: (1) Instella's HF run picked a tiny automatic
# batch while the GPU was full (avg8 at 2.5 requests/s, ~7.5 h): stop lane b and that run (exact PIDs, logged) and restart Instella ->
# JetMoE with a fixed batch of 32 (HF_BS). (2) MiniCPM5 ended 19/23 on vLLM nightly (code groups failed on the 4-stop-string cap): run
# again with VLLM_MAX_STOP_STRINGS=16 (run_one_vn.sh) to fill the 4 missing groups.
L=/opt/peer_eval/KILL_LOG.txt; cd /opt/peer_eval
c=$(tr '\0' ' ' < /proc/1305575/cmdline 2>/dev/null); [ "$c" = "bash run_hf_queue3.sh b " ] && kill 1305575 && echo "$(date -u +%FT%TZ) stopped HF lane b 1305575 (restart with fixed batch)" >> $L
c=$(tr '\0' ' ' < /proc/1305606/cmdline 2>/dev/null); case "$c" in *run_model_hf.py\ peer_amd__Instella*) kill 1305606 && echo "$(date -u +%FT%TZ) stopped Instella HF run 1305606 (auto batch too small: 2.5 req/s)" >> $L;; esac
sleep 10; rm -f run_share/amd__Instella-MoE-16B-A3B-Base
( source env.sh; export HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_BS=32 HF_HUB_OFFLINE=0
  for m in amd__Instella-MoE-16B-A3B-Base jetmoe__jetmoe-8b; do O=results/$m; t0=$(date +%s); echo 18 > run_share/$m
    echo "$(date -u +%T) start $m (venv_hf, HF_BS=32)" >> logs/run_hf_queue3.log
    UEVAL_LOG=$O/ueval_items.jsonl venv_hf/bin/python run_model_hf.py peer_$m models/$m $O all >> logs/run_hf_$m.log 2>&1
    echo "$(date -u +%T) end $m rc=$? $(( $(date +%s)-t0 ))s groups $(ls $O/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 failed $(grep -c GROUP_FAILED logs/run_hf_$m.log)" >> logs/run_hf_queue3.log
    rm -f run_share/$m; done; echo "$(date -u +%T) LANE_b2_DONE" >> logs/run_hf_queue3.log ) > /dev/null 2>&1 &
m=openbmb__MiniCPM5-15B-A2.5B-Base; echo 18 > run_share/$m; echo "$(date -u +%T) launch $m on vLLM nightly again (fill 4 groups; stop-string cap 16)" >> logs/run_all.log
( FASTLL=1 GPU_UTIL=0.18 bash run_one_vn.sh peer_$m models/$m results/$m all >> logs/run_vn_$m.log 2>&1
  echo "$(date -u +%T) end $m (vLLM nightly) rc=$? groups $(ls results/$m/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 bpb $([ -s results/$m/bpb.json ] && echo yes || echo no)" >> logs/run_all.log
  rm -f run_share/$m ) > /dev/null 2>&1 &
echo ok
