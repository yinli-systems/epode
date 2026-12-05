#!/bin/bash
# emo_switch2.sh (peer-eval pod; 2026-12-05 ~21:25 Dubai). emo_switch1 killed JetMoE's HumanEval (133 s/item) but its drop_slow.sh
# lane started JetMoE's next 14 groups (incl. generation: EpodeCode-hv, BBH-CoT, same slow path) 40 s later, taking the memory back.
# Stop that lane (JetMoE log-likelihood groups are requeued after EMO) and the EMO HF lane subshell (its later 14 groups would run on the
# slow HF path; EMO moves to vLLM if the probe passes). The running EMO HF python is NOT touched here. Exact PIDs, logged.
cd /opt/peer_eval
chk(){ pid=$1; pat=$2; c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null); case "$c" in *"$pat"*) kill $pid && echo "$(date -u +%FT%TZ) kill $pid ($3): $c" | cut -c1-400 >> KILL_LOG.txt && echo "killed $pid";; *) echo "SKIP $pid cmdline mismatch: $c";; esac; }
chk 1486663 "staging_1315/drop_slow.sh" "JetMoE HF lane (next groups incl. slow generation); log-likelihood groups requeued after EMO"
chk 1609931 "run_model_hf.py peer_jetmoe__jetmoe-8b" "JetMoE HF phase-2 python, started <2 min before"
chk 1486664 "staging_1315/drop_slow.sh" "EMO HF lane subshell (later groups on slow HF path); EMO moves to vLLM if probe passes"
sleep 10; rm -f run_share/jetmoe__jetmoe-8b
