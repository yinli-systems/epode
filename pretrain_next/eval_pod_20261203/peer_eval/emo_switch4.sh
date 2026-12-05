#!/bin/bash
# emo_switch4.sh (peer-eval pod; 2026-12-05 ~22:01 Dubai): the vLLM scheduler launched kanana (share 0.18) in the 4 s between the EMO
# HF exits and the EMO vLLM gated starts, so two of the four EMO checkpoints would wait ~30 min. kanana was still loading (43 s, no work
# lost); stop it (run_one.sh first so it does not go on to BPB, then its python). The scheduler relaunches it (try 2) when budget frees.
cd /opt/peer_eval
r=1641690; c=$(tr "\0" " " < /proc/$r/cmdline 2>/dev/null)
case "$c" in *"run_one.sh peer_kakaocorp__kanana"*) ;; *) echo "SKIP $r: $c"; exit 1;; esac
kids=$(cat /proc/$r/task/*/children 2>/dev/null)
kill $r && echo "$(date -u +%FT%TZ) kill $r (kanana run_one.sh, still loading; frees GPU for EMO vLLM, scheduler retries later): $c" | cut -c1-300 >> KILL_LOG.txt
for k in $kids; do ck=$(tr "\0" " " < /proc/$k/cmdline 2>/dev/null); case "$ck" in *"run_model.py peer_kakaocorp__kanana"*)
  kill $k && echo "$(date -u +%FT%TZ) kill $k (kanana run_model.py, still loading): $ck" | cut -c1-300 >> KILL_LOG.txt && echo "killed $k";; *) echo "child $k left: $ck";; esac; done
echo "killed $r"
