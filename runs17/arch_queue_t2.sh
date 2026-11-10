#!/bin/bash
# Tier-2 architecture proxies on pod N: 0.87B total / 0.21B active (cfg_proxy65_t2.json), 11444 steps x 262K = 3B tokens
# of the 65K 7B stable mix, LR 3e-3, seed 17; held-out BPB decides. ~2.5 h per run.
# usage: arch_queue_t2.sh "t2_base" "t2_gdn KF_ARCH=gdn" "t2_mhc KF_ARCH=mhc" ...     (name first, then env assignments)
R=/opt/keyframe-v12-20261106; cd $R
COMMON="KF_REELS=/opt/data17/sub65 KF_TOK=tok17/bpe65536_r1.json KF_STEPS=11444 KF_LR=3e-3"
for spec in "$@"; do
  NAME=${spec%% *}; ENVS=${spec#"$NAME"}
  CFG=runs17/cfg_proxy65_t2.json; echo "$ENVS" | grep -q KF_CFG= || ENVS="$ENVS KF_CFG=$CFG"
  [ -s runs17/proxy_$NAME.eval.json ] && { echo "$(date -u +%T) skip $NAME (done)"; continue; }
  echo "$(date -u +%T) START $NAME $ENVS"
  bash runs17/proxy.sh $NAME $COMMON $ENVS > runs17/proxy_$NAME.out 2>&1
  echo "$(date -u +%T) END $NAME $(tail -1 runs17/proxy_$NAME.out | cut -c1-120) | $(grep '"loss"' runs17/proxy_$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o '"step": [0-9]*, "loss": [0-9.]*') tok_s $(grep '"loss"' runs17/proxy_$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o '"tok_s": [0-9]*' | cut -d' ' -f2)"
  /opt/omni-tide-20261102/.venv/bin/python runs17/arch17_report.py $(ls runs17/proxy_t2_*.eval.json 2>/dev/null | sed 's#runs17/proxy_##; s#.eval.json##') 2>/dev/null | tail -8
done
echo "$(date -u +%T) QUEUE_T2_DONE"
