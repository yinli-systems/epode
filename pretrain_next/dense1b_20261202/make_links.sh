#!/bin/bash
# 1B 运行用的冻结数据视图：reels_s1 里配比用到的每个 chunk 的 part 文件做硬链接（不占空间）。
# 之后 reels_s1 的原地压缩/换目录（os.replace / mv）不会改变 1B 已经在读的文件。
D=/opt/pretrain_next/dense1b_20261202; L=$D/reels; mkdir -p $L
for c in $(tr , "\n" < $D/mix_dense1b.txt | cut -d= -f1); do
  mkdir -p $L/$c; ln -f /opt/fd1t/reels_s1/$c/part-*.u16 $L/$c/ && cp /opt/fd1t/reels_s1/$c/CHUNK.json $L/$c/
done
du -sh --apparent-size $L | tail -1; ls $L | wc -l; df -h /opt | tail -1
