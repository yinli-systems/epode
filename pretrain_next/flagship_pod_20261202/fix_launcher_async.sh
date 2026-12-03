# fix_launcher_async.sh (2026-12-02 21:00Z): launch 1 exited in 6 s - train_owner_generic.py (md5 0685aa0f) line 142 raises SystemExit
# in pair mode when KF_ASYNC_CHECKPOINT=1, and launch_extreme_v3_prod.1T.sh exports KF_ASYNC_CHECKPOINT=1 next to KF_PAIR_ASYNC_SAVE=1
# (the pair-mode async save the trainer actually uses, line 474). Checkpoint I/O mode only; numerics unchanged. -> KF_ASYNC_CHECKPOINT=0.
F=/opt/fd1t/code/fix_blockers/launch_1t/launch_extreme_v3_prod.1T.sh
grep -q "KF_ASYNC_CHECKPOINT=1" $F && { cp $F $F.bak_pre_asyncfix_20261202; sed -i 's/KF_ASYNC_CHECKPOINT=1/KF_ASYNC_CHECKPOINT=0/' $F; }
grep -o "KF_ASYNC_CHECKPOINT=[01]" $F; grep -o "KF_PAIR_ASYNC_SAVE=1" $F; md5sum $F | cut -c1-12
