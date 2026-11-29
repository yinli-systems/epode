cd /path/to/Epode-Saga7B/pretrain_next/data500b/inventory
while read p d; do echo "=== $p"; python3 scripts/agg_ws.py "$p" "$d" 24; done <<'L'
kf_eval28/ 1
kf_eval41/ 1
keyframe_v12_20261106/reels14mid/ 1
keyframe_v12_20261106/data17/ 2
keyframe_v12_20261106/xfer15 1
keyframe_v12_20261106/outer_test 1
omni_backup/ 3
epitope-pilot-preserved-20261019/ 2
saga_loop/backup_1126/ 2
chat_data_1123/ 2
mm50b/ 2
ev41_xfer/ 2
chat17_xfer/ 2
consistency-transfer-20261124/ 2
epode_posttrain_upgrade_20261126/ 2
L
