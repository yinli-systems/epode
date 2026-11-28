#!/bin/bash
# Copy the important Saga state from pod M to the new pod. Same paths on the new pod.
# The link is ~8.5 MB/s per TCP stream, so files are split into NB bins balanced by size and sent by NB parallel rsyncs.
# /workspace is the same network volume on both pods and is not copied.
NB=${NB:-24}; X=/opt/saga_loop/xfer; mkdir -p $X; LG=/opt/saga_loop/logs/xfer_newpod.log
DST=root@<POD_IP>; SSH="ssh -i /root/.ssh/xfer_newpod -p <PORT> -c aes128-gcm@openssh.com -o ServerAliveInterval=30"
say() { echo "$(date -u +%T) $*" >> $LG; }
say "start: building the file list"
{
  # code, logs, data, records (no downloads / old runs / second x24q copy)
  find /opt/saga_loop \( -path /opt/saga_loop/dl -o -path /opt/saga_loop/runs -o -path /opt/saga_loop/xfer -o -path /opt/saga_loop/ckpt/x24q_tokfix.f16.pt \) -prune -o \( -type f -o -type l \) -print
  # the three models in use: teacher, eval judge, RLAIF judge
  for m in qwen38_flash_next_nvfp4 qwen38_27b_fp8 qwen36_35b_a3b_nvfp4; do find /opt/saga_loop/dl/$m \( -type f -o -type l \) -print; done
  # chat project: code, data, eval results, logs; checkpoints of the kept models only
  find /opt/saga_chat \( -path /opt/saga_chat/hfx -o -path /opt/saga_chat/runs -o -path /opt/saga_chat/models \) -prune -o \( -type f -o -type l \) -print
  for r in chat2_x24q chat5_x24q coder2_x24q coder4d_x24q dpo2 dpo3m_x24q sft5_x24q tf_x24q_F3; do find /opt/saga_chat/runs/$r \( -type f -o -type l \) -print; done
  # training stack / eval harness / venvs / tokenizer + HF port (keyframe without the 40G pretraining run kept by keep7b)
  find /opt/keyframe-v12-20261106 -path /opt/keyframe-v12-20261106/runs7b/stable3 -prune -o \( -type f -o -type l \) -print
  for d in /opt/omni-tide-20261102 /opt/t18ev /opt/t18 /opt/t18b /opt/chat17 /opt/evals17 /opt/hf17 /opt/fastmc_cache /opt/vllm-venv /opt/vllm-q38-venv /opt/vllm-q38b-venv /opt/te-venv; do
    find $d \( -type f -o -type l \) -print; done
  echo /opt/VIDEO_MODEL_PROJECT_CONTEXT.txt; echo /opt/剪辑小模型
} 2>/dev/null | sed 's#^/##' > $X/all.txt
# sizes (symlinks count 0) and greedy bin packing, largest first
python3 - $X $NB <<'PY'
import os, sys
X, NB = sys.argv[1], int(sys.argv[2])
rows = []
for l in open(f'{X}/all.txt', encoding='utf-8', errors='surrogateescape'):
    p = l.rstrip('\n')
    try: s = 0 if os.path.islink('/' + p) else os.path.getsize('/' + p)
    except OSError: continue
    rows.append((s, p))
rows.sort(reverse=True); load = [0] * NB; bins = [[] for _ in range(NB)]
for s, p in rows:
    k = min(range(NB), key=load.__getitem__); load[k] += s; bins[k].append(p)
for k in range(NB):
    with open(f'{X}/bin_{k:02d}.txt', 'w', encoding='utf-8', errors='surrogateescape') as f: f.write('\n'.join(bins[k]) + '\n')
print('FILES', len(rows), 'GB', round(sum(load) / 1e9, 1), 'max bin GB', round(max(load) / 1e9, 1), 'largest file GB', round(rows[0][0] / 1e9, 1))
PY
say "list: $(python3 -c "print(sum(1 for _ in open('$X/all.txt')))") paths; $(ls $X/bin_*.txt | wc -l) bins"
for f in $X/bin_*.txt; do
  ( rsync -a --files-from=$f -e "$SSH" / $DST:/ > $f.log 2>&1; echo "rc=$?" >> $f.log ) &
done
wait
say "pass 1 done: $(grep -l 'rc=0' $X/bin_*.txt.log | wc -l)/$NB bins rc=0"
# pass 2: anything that failed or changed (quick check size + mtime), single round per bin
for f in $X/bin_*.txt; do ( rsync -a --files-from=$f -e "$SSH" / $DST:/ > $f.log2 2>&1; echo "rc=$?" >> $f.log2 ) & done; wait
say "pass 2 done: $(grep -l 'rc=0' $X/bin_*.txt.log2 | wc -l)/$NB bins rc=0"
say XFER_DONE
