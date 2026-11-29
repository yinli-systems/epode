#!/bin/bash
# Back up pod M's important Saga data to /workspace before the pod is shut down.
# Pattern of /opt/epode_data2/backup/backup_to_workspace.sh on the Epode pod: parallel rsync, then verify each item by file count + bytes.
# Order: things with no other copy first (dense2b, /dev/shm runs, pp, code), then grid, then main checkpoints.
# Never copies credential files. Does not delete or modify any source.
set -u
DST=/workspace/podm_backup_20261129; mkdir -p $DST; L=$DST/_backup_logs; mkdir -p $L
LIST=/opt/podm_backup/items.txt; : > $LIST
add(){ [ -e "$1" ] && echo "$1|$DST/$2" >> $LIST || echo "MISSING_SRC $1" >> $L/missing.txt; }
# --- tier 1: single copies
add /dev/shm/pp                                   shm/pp
add /opt/saga_loop/code                           saga_loop/code
add /opt/saga_chat/eval                           saga_chat/eval
add /opt/chat17/chat_eval                         chat17/chat_eval
add /opt/saga_chat/logs                           saga_chat/logs
add /opt/saga_chat/vplug                          saga_chat/vplug
add /opt/saga_loop/logs                           saga_loop/logs
add /opt/saga_loop/eval                           saga_loop/eval
add /opt/saga_loop/records_20261128               saga_loop/records_20261128
add /opt/saga_loop/README_saga_podM.md            saga_loop/README_saga_podM.md
add /opt/saga_loop/hf_page_index.html             saga_loop/hf_page_index.html
add /opt/saga_loop/hf_page_README.md              saga_loop/hf_page_README.md
add /opt/keyframe-v12-20261106/fast_mc.py         keyframe_v12/fast_mc.py
add /opt/keyframe-v12-20261106/kf2b_dense_cfg.json keyframe_v12/kf2b_dense_cfg.json
add /opt/keyframe-v12-20261106/kf7b65_e24_cfg.json keyframe_v12/kf7b65_e24_cfg.json
add /opt/keyframe-v12-20261106/kf7b65_e32_cfg.json keyframe_v12/kf7b65_e32_cfg.json
add /opt/t18ev/fulleval7b.py                      t18ev/fulleval7b.py
for f in /root/*.py /root/*.sh /root/*.bundle; do [ -f "$f" ] && add "$f" root_scripts/$(basename "$f"); done
for f in /opt/saga_chat/runs/dense2b/*; do add "$f" saga_chat/runs/dense2b/$(basename "$f"); done
for f in /opt/saga_chat/runs/dense2b/kd/*; do :; done
for r in chat5a_x24q chat5e24_x24q chat5e32_x24q sft5e24_x24q sft5e32_x24q; do add /dev/shm/runs/$r shm/runs/$r; done
add /opt/saga_chat/data                           saga_chat/data
add /opt/saga_loop/data                           saga_loop/data
add /opt/saga_loop/distill                        saga_loop/distill
# --- tier 2: soup grid (RAM only)
for f in /dev/shm/grid/*; do add "$f" shm/grid/$(basename "$f"); done
# --- tier 3: main checkpoints (also on the new pod, sha256-checked there on 11-28)
add /opt/saga_loop/ckpt/x24q_tokfix_end.f16.pt    ckpt/x24q_tokfix_end.f16.pt
add /opt/saga_loop/ckpt/x24q_tokfix.f16.pt        ckpt/x24q_tokfix.f16.pt
add /opt/t18ev/final27/ckpt/x24q.f16.pt           ckpt/x24q.f16.pt
for r in chat5_x24q chat2_x24q dpo3m_x24q tf_x24q_F3 coder2_x24q coder4d_x24q sft5_x24q; do add /opt/saga_chat/runs/$r saga_chat/runs/$r; done
for r in coder4_x24q pp_s1 pp_s2 pp_s3; do add /opt/saga_chat/runs/shm_backup/$r saga_chat/runs/shm_backup/$r; done
echo "ITEMS $(wc -l < $LIST)  $(date -u +%FT%TZ)"
copy(){ s=${1%%|*}; t=${1#*|}; mkdir -p "$(dirname "$t")"
  if [ -d "$s" ]; then rsync -rl --inplace --no-owner --no-group --no-perms "$s/" "$t/"; else rsync -l --inplace --no-owner --no-group --no-perms "$s" "$t"; fi
  a=$(find "$s" -type f | wc -l)/$(du -sb --apparent-size "$s" | cut -f1); b=$(find "$t" -type f | wc -l)/$(du -sb --apparent-size "$t" | cut -f1)
  [ "$a" = "$b" ] && echo "OK $s $a $(date -u +%T)" || echo "MISMATCH $s src=$a dst=$b"; }
export -f copy
xargs -a $LIST -d '\n' -P 6 -I{} bash -c 'copy "$@"' _ {} > $L/result.txt 2>$L/errors.txt
echo "OK $(grep -c ^OK $L/result.txt) MISMATCH $(grep -c ^MISMATCH $L/result.txt)  $(date -u +%FT%TZ)"
cp $LIST $L/items.txt
grep -q ^MISMATCH $L/result.txt && echo BACKUP_HAS_MISMATCH || echo BACKUP_DONE
