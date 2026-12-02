#!/bin/bash
# restore_stack_flag.sh.
# RESTORE_AFTER_RESTART_zh.md §4 on the flagship pod: copy each stack tar from /workspace (ONE stream at a time, health probe before each),
# md5 the tar, unpack to /. root_home is NOT restored (its /root/.ssh would replace this pod's authorized_keys). Then the per-file stack md5.
export UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/virtualenv \
  XDG_CACHE_HOME=/opt/cache/xdg TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/datasets TRITON_CACHE_DIR=/opt/cache/triton
W=/workspace/newpod_backup_20261201; S=/opt/restore_stage; D=/opt/flag_setup; mkdir -p $S $D; L=$D/restore.log
say(){ echo "$(date -u +%T) $*" >> $L; }
probe(){ local t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null || return 1; [ $(( ($(date +%s%N) - t0) / 1000000 )) -lt 5000 ]; }
command -v zstd > /dev/null || { say "zstd missing"; exit 1; }
for n in venv_te stack_pretrain_next stack_aux caches_compile venv_fd1t venv_omnitide; do
  [ -f $D/RESTORED_$n ] && continue
  probe || { say "WS_PROBE_SLOW before $n - stop (do not touch /workspace further)"; exit 2; }
  t0=$(date +%s); nice -n 19 ionice -c3 cp $W/tar/$n.tar.zst $W/tar/$n.tar.zst.md5 $S/ || { say "CP_FAIL $n"; continue; }
  (cd $S && md5sum -c --quiet $n.tar.zst.md5) || { say "TAR_MD5_FAIL $n"; continue; }
  nice -n 10 zstd -dc $S/$n.tar.zst | tar -xpf - -C / && touch $D/RESTORED_$n && say "RESTORED $n ($(du -m $S/$n.tar.zst | cut -f1) MB, $(( $(date +%s) - t0 )) s)"
done
probe && { cp $W/md5/stack.md5 $W/md5/caches.md5 $D/ ; cd / && md5sum -c --quiet $D/stack.md5 > $D/stack_md5_check.txt 2>&1; say "stack md5: $(grep -c FAILED $D/stack_md5_check.txt) FAILED ($(grep FAILED $D/stack_md5_check.txt | grep -cE '\.(py|sh|json|env):') code files)"; }
say "restore_stack done"
