#!/bin/bash
# pause_peers.sh.
# Stops the peer-eval queue: the fit-first scheduler, every run_one.sh shell, and their run_model.py / bpb_vllm.py processes and vLLM
# EngineCores. Exact PIDs only, each cmdline checked and logged. Finished group files stay; run_all_fast.sh resumes later from them.
L=/opt/peer_eval/KILL_LOG.txt; list=""
for p in $(pgrep -x bash); do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  [ "$c" = "bash run_all_fast.sh " ] && [ -n "$(pgrep -P $p)" ] && [ "$(ps -o ppid= -p $p | tr -d ' ')" != 1 ] && list="$list $p:scheduler"
  case "$c" in "bash /opt/peer_eval/run_one.sh "*) list="$list $p:run_one";; esac
done
for p in $(pgrep -f "^/opt/peer_eval/venv/bin/python /opt/peer_eval/(run_model|bpb_vllm).py"); do list="$list $p:python"
  for e in $(pgrep -P $p); do [ "$(tr '\0' ' ' < /proc/$e/cmdline)" = "VLLM::EngineCore " ] && list="$list $e:enginecore"; done; done
echo "to stop:$list"
for kind in scheduler run_one python enginecore; do
  for x in $list; do p=${x%%:*}; k=${x##*:}; [ $k = $kind ] || continue
    c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-150); [ -n "$c" ] || continue
    kill $p && echo "$(date -u +%FT%TZ) paused peer queue: killed $k PID $p ($c)" >> $L; done
  sleep 2; done
sleep 8; nvidia-smi --query-gpu=memory.used --format=csv,noheader; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
