#!/bin/bash
# run_full_build.sh NW FMT_GEN_TOKENS_TOTAL CR_GEN_TOKENS_TOTAL OUT - launch NW builder workers (nice 19), CPU only, low I/O.
NW=$1; FT=$2; CT=$3; OUT=$4
cd /opt/fd1t/code/fmt_slices; mkdir -p $OUT /opt/fd1t/synth/_logs
export HF_HOME=/opt/hf_home TMPDIR=/opt/fd1t/synth/_work/tmp XDG_CACHE_HOME=/opt/fd1t/synth/_work/xdg
for ((i=0;i<NW;i++)); do
  setsid nohup taskset -c ${FMT_CPUS:-236-239} nice -n 19 /opt/fd1t/venv/bin/python build_fmt_slices.py --worker $i --nworkers $NW \
     --fmt-gen-tokens $(python3 -c "print($FT/$NW)") --cr-gen-tokens $(python3 -c "print($CT/$NW)") --out $OUT \
     > /opt/fd1t/synth/_logs/build_w$i.log 2>&1 < /dev/null &
  echo $! >> /opt/fd1t/synth/_logs/build.pids
done
