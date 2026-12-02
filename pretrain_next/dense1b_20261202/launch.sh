#!/bin/bash
# launch.sh 脚本名：setsid 后台启动 $D/脚本名，输出到 $D/脚本名.out
D=/opt/pretrain_next/dense1b_20261202
setsid nohup bash $D/$1 > $D/$1.out 2>&1 < /dev/null &
echo launched $!
