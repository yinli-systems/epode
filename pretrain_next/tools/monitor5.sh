#!/bin/bash
# monitor5.sh: one line every 5 minutes for the Monitor tool.
# Training (flagship pod, direct ssh): step, s/step over the window, loss_ema, new ALERT / val / ckpt-push lines.
# Eval (eval pod, proxy): the active runs' latest progress line, units done, any failed unit (rc != 0), our GPUs.
# Prints "!!" lines for anything that needs action: training stalled/slow, watchdog ALERT burst, failed eval unit, eval stuck.
cd "$(dirname "$0")/.."
FL="ssh -o ConnectTimeout=20 -o BatchMode=yes -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 root@${POD_IP}"
prev_step=""; prev_t=""; prev_alert=""; prev_val=""; prev_push=""; prev_prog=""; same_prog=0
while true; do
  now=$(date +%s); dubai=$(TZ=Asia/Dubai date +%H:%M)
  T=$($FL 'W=/opt/flag_setup/watchdog.log; tail -1 $W; echo "ALERTS $(grep -c ALERT $W)"; grep "\"val\"" /opt/pretrain_next/flagship_1t_run/log.jsonl | tail -1 | python3 -c "import sys,json;d=json.loads(sys.stdin.read());b=d[\"bpb\"];v=[x for x in b.values() if isinstance(x,(int,float))];print(\"VAL\",d[\"step\"],round(sum(v)/len(v),4),b.get(\"dclm\"),b.get(\"zh\"),b.get(\"code\"),b.get(\"math_web\"))"; echo "PUSH $(tail -1 /opt/flag_setup/ckpt_eval_watch.log)"' 2>/dev/null)
  step=$(echo "$T" | grep -o 'OK step [0-9]*' | awk '{print $3}'); [ -z "$step" ] && step=$(echo "$T" | head -1 | grep -o 'step [0-9]*' | awk '{print $2}')
  loss=$(echo "$T" | grep -o 'loss_ema [0-9.]*' | awk '{print $2}')
  alerts=$(echo "$T" | grep -o '^ALERTS [0-9]*' | awk '{print $2}'); val=$(echo "$T" | grep '^VAL'); push=$(echo "$T" | grep '^PUSH')
  msg="[$dubai 迪拜] 训练"
  if [ -z "$T" ]; then msg="$msg !! 旗舰 pod 连不上"
  else
    sps="-"; if [ -n "$prev_step" ] && [ -n "$step" ] && [ "$step" -gt "$prev_step" ]; then sps=$(awk -v a=$((now-prev_t)) -v b=$((step-prev_step)) 'BEGIN{printf "%.1f", a/b}'); fi
    msg="$msg step $step loss $loss ${sps}s/步"
    [ -n "$prev_step" ] && [ "$step" = "$prev_step" ] && msg="$msg !! 5 分钟没前进"
    [ "$sps" != "-" ] && awk -v s=$sps 'BEGIN{exit !(s > 23.5)}' && msg="$msg !! 变慢"
    echo "$T" | head -1 | grep -q ALERT && msg="$msg !! 看门狗: $(echo "$T" | head -1 | cut -c1-80)"
    [ -n "$prev_alert" ] && [ "$alerts" != "$prev_alert" ] && msg="$msg (新 ALERT $((alerts-prev_alert)) 条)"
    [ -n "$prev_val" ] && [ "$val" != "$prev_val" ] && msg="$msg | 新验证 BPB: $val"
    [ -n "$prev_push" ] && [ "$push" != "$prev_push" ] && msg="$msg | ckpt 推送: ${push#PUSH }"
  fi
  E=$(ssh -o ConnectTimeout=20 -o BatchMode=yes -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 root@${POD_IP} 'cd /opt/flag_eval/results; for d in $(ls -td step_*/progress.log step_*/extra/progress.log 2>/dev/null | head -3); do r=${d%/progress.log}; nu=$(wc -l < $r/units.tsv 2>/dev/null); nd=$(ls $r/units/*.json 2>/dev/null | wc -l); fails=$(grep -c "rc=[1-9]" $d); echo "RUN $r $nd/$nu fail=$fails last: $(tail -1 $d | cut -c1-90)"; done; echo "GPU $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr "\n" ";" | tr -d " ")"' 2>/dev/null)
  if [ -z "$E" ]; then msg="$msg || 评测 pod 连不上"
  else
    prog=$(echo "$E" | grep '^RUN' | head -2 | tr '\n' ' ')
    msg="$msg || 评测 $( { echo "$E" | grep '^RUN' | head -1; echo "$E" | grep '^RUN' | tail -n +2 | grep -v 'EVAL_DONE\|EXTRA_DONE\|stop/rep'; } | sed 's/^RUN //; s/fail=0 //; s/results\///' | cut -c1-120 | tr '\n' ' ')"
    echo "$E" | grep '^RUN' | grep -q 'fail=[1-9]' && msg="$msg !! 有分片失败"
    if [ "$prog" = "$prev_prog" ] && ! echo "$prog" | grep -q 'EVAL_DONE\|EXTRA_DONE'; then same_prog=$((same_prog+1)); else same_prog=0; fi
    [ $same_prog -ge 18 ] && msg="$msg !! 评测 90 分钟无进展" && same_prog=0
    prev_prog=$prog
    msg="$msg | $(echo "$E" | grep '^GPU')"
  fi
  echo "$msg"
  [ -n "$step" ] && { prev_step=$step; prev_t=$now; }; [ -n "$alerts" ] && prev_alert=$alerts; [ -n "$val" ] && prev_val=$val; [ -n "$push" ] && prev_push=$push
  [ "${ONCE:-0}" = 1 ] && exit 0; sleep 300
done
