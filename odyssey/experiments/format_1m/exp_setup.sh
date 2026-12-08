#!/bin/bash
# exp_setup.sh (experiment pod, 1x B300; 2026-12-04 20:20 Dubai: fastest deep diagnosis of 1M-token batches vs format data).
# Brings the pod to "ready to run arms" from the shared /workspace volume, READ ONLY (no writes to /workspace):
#   1 training stack (same tars as RESTORE_AFTER_RESTART_zh.md: venv_te, stack_pretrain_next, stack_aux, caches_compile; root_home is NOT
#     restored: it carries /root/.ssh and credentials) + the single-B300 lossless kit (extreme_1gpu_20261203)
#   2 eval stack (the _eval_b300_xfer_20261204 kit used on vm9: eval venv + flag_eval code/data)
#   3 flagship step-7000 pair shards -> /opt/exp/pair_step7000 -> convert_pair_to_single.py (bit-exact reload check) -> /opt/exp/single_step7000
# Each /workspace read is preceded by the health probe (abort if > 5 s). Caches forced to /opt. Log /opt/exp/setup.log.
set -u
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv \
  VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TRITON_CACHE_DIR=/opt/cache/triton TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/ds
E=/opt/exp; S=/opt/restore_stage; L=$E/setup.log; mkdir -p $E $S $HF_HOME $XDG_CACHE_HOME $TMPDIR /opt/cache/pip /opt/cache/uv /opt/cache/venv
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
probe(){ local t0 ms; t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
  [ $ms -gt 5000 ] && { say "probe slow $ms ms, ABORT"; exit 1; }; echo $ms; }
W=/workspace/newpod_backup_20261201
for n in venv_te stack_pretrain_next stack_aux caches_compile; do
  ms=$(probe); t0=$(date +%s)
  nice -n 19 cp $W/tar/$n.tar.zst $W/tar/$n.tar.zst.md5 $S/ && (cd $S && md5sum -c --quiet $n.tar.zst.md5) && \
    nice -n 19 zstd -dc $S/$n.tar.zst | tar -xpf - -C / && rm -f $S/$n.tar.zst && say "RESTORED $n $(( $(date +%s)-t0 )) s (probe $ms ms)" || say "FAILED $n"
done
ms=$(probe); K=/workspace/00_SINGLE_B300_LOSSLESS_SETUP_20261204
cp $K/SINGLE_B300_LOSSLESS_setup_20261204.tar.zst $K/launch_lossless_4M.sh $S/ && zstd -dc $S/SINGLE_B300_LOSSLESS_setup_20261204.tar.zst | tar -xpf - -C /opt/ && \
  say "KIT extracted: $(ls /opt | tr '\n' ' ')" || say "FAILED kit"
X=/workspace/_eval_b300_xfer_20261204
for n in eval_venv eval_data_code; do
  ms=$(probe); t0=$(date +%s)
  nice -n 19 cp $X/$n.tar.zst $S/ && say "$n first paths: $(zstd -dc $S/$n.tar.zst | tar -t 2>/dev/null | head -3 | tr '\n' ' ')" && \
    nice -n 19 zstd -dc $S/$n.tar.zst | tar -xpf - -C / && rm -f $S/$n.tar.zst && say "RESTORED $n $(( $(date +%s)-t0 )) s" || say "FAILED $n"
done
C=/workspace/flagship_1t_ckpt/flagship_1t_run; mkdir -p $E/pair_step7000
for r in 0 1; do
  ms=$(probe); t0=$(date +%s); f=step_0007000.pt.rank$r.pt
  nice -n 19 cp $C/$f $E/pair_step7000/$f.part && mv $E/pair_step7000/$f.part $E/pair_step7000/$f && \
    say "copied $f $(stat -c %s $E/pair_step7000/$f) bytes $(( $(date +%s)-t0 )) s (probe $ms ms)" || say "FAILED copy $f"
done
mkdir -p $E/single_step7000; t0=$(date +%s)
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 /opt/te-venv/bin/python $E/convert_pair_to_single.py $E/pair_step7000/step_0007000.pt.rank0.pt \
  $E/pair_step7000/step_0007000.pt.rank1.pt $E/single_step7000/step_0007000.pt >> $E/convert.log 2>&1
say "convert rc=$? $(( $(date +%s)-t0 )) s: $(tail -2 $E/convert.log | tr '\n' ' ' | cut -c1-300)"
CUDA_VISIBLE_DEVICES= /opt/te-venv/bin/python $E/inspect_shard.py $E/pair_step7000/step_0007000.pt.rank0.pt $E/shard7000_rank0.json >> $E/convert.log 2>&1
. /opt/pretrain_next/deps/dg_env.sh 2>/dev/null
/opt/te-venv/bin/python -c "import torch, transformer_engine, deep_gemm, quack, flash_attn; print('STACK_OK', torch.__version__, torch.cuda.device_count())" >> $L 2>&1
say SETUP_DONE
