#!/bin/bash
# arch：用 evalsci 的 valsuite（suite_v1，max-len 4096）给代理的终点检查点打分（只读 evalsci 的代码和套件，输出写 arch/valsuite_scores/）。
# 在一次 GPU 锁里跑：任务轮流分到 GPU 0 / 1，每张卡同时 2 个。已有结果的跳过。拿到锁时 GPU 上有别人的进程就放锁、3 分钟后再试。
# usage: setsid nohup bash score_proxies_valsuite.sh RUN1 RUN2 ... > logs/valsuite_<tag>.out 2>&1 < /dev/null &
#   RUN 形如 W1_lr30（用 runs/W1_lr30 里最新的 step_*.pt 和它 log 里的 cfg）
A=/opt/pretrain_next/arch; V=/opt/pretrain_next/evalsci/valsuite; OUT=$A/valsuite_scores; mkdir -p $OUT $A/logs
PY=/opt/omni-tide-20261102/.venv/bin/python; R=/opt/keyframe-v12-20261106
TODO=(); for r in "$@"; do [ -s $OUT/$r.json ] || TODO+=("$r"); done
[ ${#TODO[@]} -eq 0 ] && { echo "nothing to do"; exit 0; }
while true; do
  flock /opt/pretrain_next/.gpu_lock bash -c '
    A='$A'; V='$V'; OUT='$OUT'; PY='$PY'; R='$R'
    nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "$(date -u +%FT%TZ) foreign GPU process, releasing"; exit 3; }
    echo "$(date -u +%FT%TZ) got-lock [arch valsuite scoring] $*"
    export PYTHONPATH=$R:$R/hf17:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace OMP_NUM_THREADS=4
    i=0; PIDS=""
    for r in "$@"; do
      ck=$(ls $A/runs/$r/step_*.pt | sort | tail -1)
      cfg=$(head -c 200000 $A/runs/$r/log.jsonl | grep -m1 "\"event\": \"start\"" | $PY -c "import json,sys;print(json.loads(sys.stdin.read())[\"args\"][\"cfg\"])")
      g=$((i%2)); c=$((64 + i*8))
      ( CUDA_VISIBLE_DEVICES=$g timeout 1500 taskset -c $c-$((c+7)) $PY $V/score_valsuite.py --suite $V/suite_v1 --out $OUT/$r.json --epode-ckpt $ck --epode-cfg $cfg \
          --max-len 4096 --chat-kind saga7b > $A/logs/valsuite_$r.log 2>&1; echo "$(date -u +%FT%TZ) $r rc=$? ck=$ck" ) &
      PIDS="$PIDS $!"; i=$((i+1))
      if [ $((i%4)) -eq 0 ]; then wait $PIDS; PIDS=""; fi
    done
    wait $PIDS
    echo "$(date -u +%FT%TZ) release [arch valsuite scoring]"' _ "${TODO[@]}"
  [ $? -eq 3 ] && { sleep 180; continue; }
  break
done
