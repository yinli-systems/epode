#!/bin/bash
# 新 pod（x0e863sm2w0ern，2×B300）重启后的访问方式：RunPod ssh 代理，需要 PTY。
# 用法：tools/p_new2.sh '命令'      （命令在远端 bash 里跑；输出夹在 __BEGIN__/__END__ 之间）
# 注意：代理会回显命令和 banner，本脚本只打印标记之间的输出。长任务请 nohup 到后台。
CMD="$1"
printf 'echo __BEGIN__; %s; echo __END__; exit\n' "$CMD" | \
  ssh -tt -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 \
      ${POD_ID}@ssh.runpod.io -i $HOME/.ssh/id_ed25519 2>/dev/null | \
  tr -d '\r' | sed -e 's/\x1b\[[?0-9;]*[a-zA-Z]//g' | awk '/__END__$/{f=0} f{print} /__BEGIN__$/{f=1}'
