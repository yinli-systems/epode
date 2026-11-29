#!/bin/bash
# 只读盘点：列出一个 reels 目录下每个数据域的符号链接目标、是否存在、*.u16 文件数和 token 数（字节/2）。
# 用法（在 pod 上）：bash inventory_reels_readonly.sh REELS_DIR [REELS_DIR ...]   输出 TSV：reels_dir domain target exists files tokens
for R in "$@"; do
  [ -d "$R" ] || { echo -e "$R\t-\t-\tMISSING_DIR\t0\t0"; continue; }
  for d in "$R"/*; do
    name=$(basename "$d"); tgt=$(readlink -f "$d" 2>/dev/null)
    if [ -d "$d" ]; then
      # follow symlinked part files too (mid41 domains are dirs of file symlinks)
      read n b < <(find -L "$d" -maxdepth 1 -name '*.u16' -type f -printf '%s\n' 2>/dev/null | awk '{n++; b+=$1} END{print n+0, b+0}')
      broken=$(find "$d" -maxdepth 1 -xtype l 2>/dev/null | wc -l)
      echo -e "$R\t$name\t$tgt\tok(broken_links=$broken)\t$n\t$((b/2))"
    else
      echo -e "$R\t$name\t$(readlink "$d")\tBROKEN\t0\t0"
    fi
  done
done
