#!/bin/bash
# emo_switch1.sh (peer-eval pod; 2026-12-05 ~21:20 Dubai). "emo就测试一下退火前退火后和130b吧。现在在跑的不管，
# 除非停下来优化一下之后损失的不多。我需要你做到极致的速度". Frees the GPU memory needed to test vLLM nightly's Transformers backend on EMO:
#  - 1580736: waiter that would start ckpt_series2.sh (5 EMO checkpoints on the slow HF path) -> replaced by an EMO-only vLLM series.
#  - 1498526: JetMoE HF python now on HumanEval at 133 s/item; 2 min of work lost.
#  - 1585057: gated MiniCPM5-Midtrain start, still waiting for 85 GB (not started, holds the start lock); requeued after EMO.
# Exact PIDs, command line checked first, every kill logged in KILL_LOG.txt.
cd /opt/peer_eval
chk(){ pid=$1; pat=$2; c=$(tr "\0" " " < /proc/$pid/cmdline 2>/dev/null); case "$c" in *"$pat"*) kill $pid && echo "$(date -u +%FT%TZ) kill $pid ($3): $c" >> KILL_LOG.txt && echo "killed $pid";; *) echo "SKIP $pid cmdline mismatch: $c";; esac; }
chk 1580736 "bash ckpt_series2.sh" "EMO HF series waiter; replaced by EMO vLLM series"
chk 1498526 "run_model_hf.py peer_jetmoe__jetmoe-8b" "JetMoE HF HumanEval 133 s/item, too slow"
chk 1585057 "gated_run.sh 85 openbmb__MiniCPM5-15B-A2.5B-Midtrain" "gated Midtrain start not begun; requeue after EMO"
# vLLM Transformers backend needs AutoModel in auto_map (custom model). Backup once, atomic replace.
for m in allenai__Emo_1b14b_1T allenai__StdMoE_1b14b_130B allenai__StdMoE_1b14b_1T_Preanneal allenai__StdMoE_1b14b_1T; do
  f=models/$m/config.json; [ -e $f.orig_automap ] || cp -p $f $f.orig_automap
  python3 - "$f" <<'PY'
import json, sys, os
p = sys.argv[1]; c = json.load(open(p)); c.setdefault("auto_map", {})["AutoModel"] = "modeling_emo.EmoModel"
json.dump(c, open(p + ".tmp", "w"), indent=2); os.replace(p + ".tmp", p); print("auto_map", p, c["auto_map"])
PY
done
