#!/bin/bash
# switch_minicpm5_vn.sh (peer-eval pod; 2026-12-05 19:40 Dubai): move MiniCPM5-15B-A2.5B from the slow HF-transformers queue to vLLM
# nightly (venv_vn, vLLM 0.35.0rc1 supports MiniCPM5MoEForCausalLM). Stops the HF queue script and its MiniCPM5 process (exact PIDs, cmdline
# checked, logged); groups already finished under HF (ueval0, avg8, mmlu5) are kept and skipped. A run_share marker makes the vLLM
# scheduler count this GPU share. The other five HF-queue models restart afterwards.
L=/opt/peer_eval/KILL_LOG.txt; cd /opt/peer_eval
c1=$(tr '\0' ' ' < /proc/1090778/cmdline 2>/dev/null); c2=$(tr '\0' ' ' < /proc/1090786/cmdline 2>/dev/null)
[ "$c1" = "bash run_hf_queue.sh " ] && kill 1090778 && echo "$(date -u +%FT%TZ) stopped HF queue script 1090778 (MiniCPM5 moves to vLLM nightly)" >> $L
case "$c2" in "venv_hf/bin/python run_model_hf.py peer_openbmb__MiniCPM5"*) kill 1090786 && echo "$(date -u +%FT%TZ) stopped HF MiniCPM5 run 1090786 (in GSM8K; ueval0/avg8/mmlu5 kept)" >> $L;; *) echo "1090786 not the HF MiniCPM5 run: $c2";; esac
sleep 10
m=openbmb__MiniCPM5-15B-A2.5B-Base; echo 18 > run_share/$m
sed -e 's#/opt/peer_eval/venv/bin/python#/opt/peer_eval/venv_vn/bin/python#g' run_one.sh > run_one_vn.sh
echo "$(date -u +%T) launch $m on vLLM nightly (share 0.18, outside the scheduler, marker in run_share)" >> logs/run_all.log
( FASTLL=1 GPU_UTIL=0.18 bash run_one_vn.sh peer_$m models/$m results/$m all >> logs/run_vn_$m.log 2>&1
  echo "$(date -u +%T) end $m (vLLM nightly) rc=$? groups $(ls results/$m/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 bpb $([ -s results/$m/bpb.json ] && echo yes || echo no)" >> logs/run_all.log
  rm -f run_share/$m ) &
echo launched
